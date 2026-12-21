"""Training rows, weights, fit, score and the per-citation block breakdown of the combined learner (plan 2026-12-15
idea 1, sections 5 and 6, Task 4).

Rows (training_frame): the scored validation rows (split == "val", not cold at k = 3) of the learning streams. A
planted row of the fitted kind and of a kept level is a "ring" row; a retraction-positive natural row is a "real"
row; every other natural row is a "neg" row. Dropped, never labelled 0: planted rows of other levels or kinds; natural
rows whose citing or cited work is a member of a cartel that is not fitted (a held-out level's signature would
otherwise be learned as normal, ruling R15); rows touching a work of mask_work_ids (choice 3); "real" or "ring" rows
when that kind is not a target. Weights: negatives 1 each; each target kind gets share x N_neg in total (shares 0.5
and 0.5 for two targets, 1.0 for one), so the three kinds hold 50% / 25% / 25% of the total weight.

Learner: XGBoost with tier2_xgb.DEFAULT_PARAMS, scale_pos_weight 1 (the weights carry the balance), 300 rounds, seed
0, nthread 1 by default; feature names are the chosen set exactly, and a name outside FEATURES (an id, a date) is
refused. Nothing is tuned.

Leak argument: rows come only from tables whose rows carry split "val" (a planted row with another split means a
test stream was passed, which raises); labels are read only for the event ids of those rows; the planted truth gives
only the row kinds. Event ids are keys, never features (test_ids_do_not_matter).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from citecurv.eval.learner.features import CHEAP, FEATURES, OURS_CURV, OURS_CURVDYN, OURS_RATE, OURS_TGN

LEVELS = ("blatant", "moderate", "subtle")
TARGETS = ("ring", "real")
BLOCKS = {"tgn": OURS_TGN, "curvature": OURS_CURV, "curvdyn": OURS_CURVDYN, "rate": OURS_RATE, "cheap": CHEAP}
FRAME_COLUMNS = ("event_id", "r", "kind", "y", "w")


def _check_features(features) -> list:
    feats = list(features)
    bad = [f for f in feats if f not in FEATURES]
    if bad:
        raise ValueError(f"{bad} is not a feature of the learner (an id, a date or a label must never be one)")
    if len(set(feats)) != len(feats):
        raise ValueError("a feature is named twice")
    return feats


def training_frame(tables: dict, truth: dict, event_labels, *, cartels: dict, levels, targets=TARGETS,
                   kind="age_matched", mask_work_ids=frozenset(), shares=None) -> pd.DataFrame:
    """Rows of FRAME_COLUMNS + FEATURES (module docstring). tables: {r: build_table frame of learning stream r}
    (validation-cut or whole); truth: {r: the stream's planted truth (event_id, group, cartel_id)}; cartels: {r: the
    stream's cartels frame (work_id, cartel_id, group)}, the membership the held-out context rule reads; event_labels:
    (event_id, label) of the natural stream; levels: the ring levels fitted; targets: a subset of ("ring", "real");
    kind: the planted kind fitted; mask_work_ids: works whose rows are dropped; shares: {target: share} (default
    0.5 / 0.5, or 1.0 for one target).
    Raises ValueError when a table holds no "val" row, when a planted row has a split other than "val" (a test
    stream was passed), when a planted row is retraction-positive, or when a kind of targets (or "neg") has no row."""
    targets = tuple(targets)
    if not targets or not set(targets) <= set(TARGETS):
        raise ValueError(f"targets must be a non-empty subset of {TARGETS}")
    levels = tuple(levels)
    if not set(levels) <= set(LEVELS):
        raise ValueError(f"levels must be a subset of {LEVELS}")
    if shares is None:
        shares = {"ring": 0.5, "real": 0.5} if len(targets) == 2 else {targets[0]: 1.0}
    kept_groups = {f"{kind}/{lv}" for lv in levels}
    lab = event_labels.set_index(event_labels["event_id"].to_numpy(dtype=np.int64))["label"]
    mask = {str(w) for w in mask_work_ids}
    parts = []
    for r in sorted(tables):
        tab = tables[r]
        tr = truth[r]
        split = tab["split"].to_numpy()
        if not (split == "val").any():
            raise ValueError(f"stream {r}: the table holds no val row")
        ids = tab["event_id"].to_numpy(dtype=np.int64)
        planted_ids = tr["event_id"].to_numpy(dtype=np.int64)
        is_planted = np.isin(ids, planted_ids)
        if (split[is_planted] != "val").any():
            raise ValueError(f"stream {r}: a planted row has a split other than 'val' (a test stream was passed)")
        y_ret = lab.reindex(ids).fillna(0).to_numpy(dtype=np.int64)
        if (y_ret[is_planted] == 1).any():
            raise ValueError(f"stream {r}: a planted row is retraction-positive")
        group = pd.Series(tr["group"].to_numpy(dtype=object), index=planted_ids).reindex(ids).to_numpy(dtype=object)
        keep = (split == "val") & ~tab["cold_start"].to_numpy(dtype=bool)
        src, dst = tab["src_id"].astype(str).to_numpy(), tab["dst_id"].astype(str).to_numpy()
        c = cartels[r]
        held = set(c.loc[~c["group"].astype(str).isin(kept_groups), "work_id"].astype(str))
        touches_held = np.isin(src, list(held)) | np.isin(dst, list(held)) if held else np.zeros(len(ids), bool)
        touches_mask = np.isin(src, list(mask)) | np.isin(dst, list(mask)) if mask else np.zeros(len(ids), bool)
        row_kind = np.where(is_planted, np.where(np.isin(group, list(kept_groups)), "ring", "drop"),
                            np.where(y_ret == 1, "real", "neg")).astype(object)
        row_kind[~is_planted & touches_held] = "drop"
        row_kind[touches_mask] = "drop"
        for k in TARGETS:
            if k not in targets:
                row_kind[row_kind == k] = "drop"
        keep &= row_kind != "drop"
        part = tab.loc[keep, ["event_id", *FEATURES]].copy()
        part.insert(1, "r", int(r))
        part.insert(2, "kind", row_kind[keep])
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    n_neg = int((out["kind"] == "neg").sum())
    if n_neg == 0:
        raise ValueError("the training frame has no row of kind 'neg'")
    w = np.ones(len(out))
    for k in targets:
        n_k = int((out["kind"] == k).sum())
        if n_k == 0:
            raise ValueError(f"the training frame has no row of kind {k!r}")
        w[(out["kind"] == k).to_numpy()] = float(shares[k]) * n_neg / n_k
    out.insert(3, "y", (out["kind"] != "neg").astype(np.int64).to_numpy())
    out.insert(4, "w", w)
    return out.reset_index(drop=True)


def fit(frame: pd.DataFrame, features, *, seed: int = 0, nthread: int = 1, params=None, num_boost_round: int = 300):
    """xgboost.Booster fitted on frame (training_frame's output) with weights w and target y; feature names =
    features exactly (module docstring)."""
    import xgboost as xgb

    from citecurv.eval.baselines.tier2_xgb import DEFAULT_PARAMS

    feats = _check_features(features)
    cfg = {**DEFAULT_PARAMS, "seed": int(seed), "nthread": int(nthread), "scale_pos_weight": 1.0}
    cfg.update(params or {})
    d = xgb.DMatrix(frame[feats].to_numpy(np.float32), label=frame["y"].to_numpy(np.float32),
                    weight=frame["w"].to_numpy(np.float32), feature_names=feats, missing=np.nan)
    return xgb.train(cfg, d, num_boost_round=int(num_boost_round))


def _rows(booster, table, features, part):
    feats = _check_features(features)
    if list(booster.feature_names or []) != feats:
        raise ValueError(f"the booster's feature names {booster.feature_names} differ from {feats}")
    keep = ~table["cold_start"].to_numpy(dtype=bool)
    if part not in (None, "all"):
        keep &= table["split"].to_numpy() == part
    return table.loc[keep], feats


def _dmatrix(rows, feats):
    import xgboost as xgb

    return xgb.DMatrix(rows[feats].to_numpy(np.float32), feature_names=feats, missing=np.nan)


def score(booster, table: pd.DataFrame, features, *, part="test") -> pd.DataFrame:
    """(event_id, score): the predicted probability on the rows of `part` ("train", "val", "test"; None or "all" for
    every split) that are not cold, in table order. Raises ValueError when features differ from the booster's."""
    rows, feats = _rows(booster, table, features, part)
    p = booster.predict(_dmatrix(rows, feats)) if len(rows) else np.zeros(0)
    return pd.DataFrame({"event_id": rows["event_id"].to_numpy(dtype=np.int64), "score": np.asarray(p, np.float64)})


def block_contributions(booster, table: pd.DataFrame, features, *, part="test") -> pd.DataFrame:
    """Per scored row: the raw log-odds (margin), XGBoost's bias term and the sum of its per-feature contributions
    (pred_contribs) inside each block of BLOCKS (0.0 for a block with no feature in `features`). bias + the five
    blocks = margin. Rows as score()."""
    rows, feats = _rows(booster, table, features, part)
    out = pd.DataFrame({"event_id": rows["event_id"].to_numpy(dtype=np.int64)})
    if not len(rows):
        for c in ("margin", "bias", *(f"c_{b}" for b in BLOCKS)):
            out[c] = np.zeros(0)
        return out
    d = _dmatrix(rows, feats)
    contrib = booster.predict(d, pred_contribs=True)
    out["margin"] = np.asarray(booster.predict(d, output_margin=True), np.float64)
    out["bias"] = contrib[:, -1].astype(np.float64)
    for b, members in BLOCKS.items():
        cols = [i for i, f in enumerate(feats) if f in members]
        out[f"c_{b}"] = contrib[:, cols].sum(axis=1).astype(np.float64) if cols else 0.0
    return out
