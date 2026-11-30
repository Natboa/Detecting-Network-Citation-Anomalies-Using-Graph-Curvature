"""S4.4 baseline driver, label-blind capped subgraph, PyGOD (plan docs/superpowers/plans/2026-11-29-s44-s45-
baselines-and-cartels.md, Task 8; Design notes "Capped subgraph edges", "NaN and signs, per method family",
"PyGOD scale", "Child processes and kernel memory"; ledger rows G19, G20, G23, G26).

Pieces, in the order the notebook (Task 10) calls them:

- tier_scores: the tier-1 rules (tier1_stats) and their rank average, and XGBoost (tier2_xgb). Rules are signed on
  the scored validation rows with the retraction labels (report_s45.validation_sign, the same rows and rule the
  report applies, so a frame passes through the report unchanged) and filled with the train rows' median; the rank
  average takes each part with its rule's sign against the train rows' features as the ECDF reference (never the
  scored rows), NaN parts neutral (0.5), and is signed on validation as a whole. A feature that is NaN on every train
  row has no reference and no training signal: it is dropped and listed (self_citation on the real works table, which
  has no authorships). XGBoost fits on train rows with the retraction labels and scores test rows; the booster is
  returned (and saved with its feature columns when booster_path is given); a given booster is reused, because
  pre-cutoff features are identical on an injected stream (D3 reuses D1's).
- snapshot_time: the snapshot of the static detectors (G19): the cutoff on the real track, the last test day on an
  injection track ("inj<r>").
- capped_subset: the shared capped subgraph of G20 / G23 / G26 (next section); save_capped / load_capped carry it
  between Colab steps (files with sha256 values, Task 10).
- capped_label_blind: the shape gate (Review Focus 5).
- pygod_memory_bound, pygod_scores: PyGOD on an explicit edge list (the capped subset's quota edges, or the full
  snapshot's edges from pygod_tier.snapshot_edges); `python -m citecurv.eval.baselines.run_s44 <job.json>` runs
  one detector job as a child (eval.child.run_child) with a heartbeat (phase and a training-step counter).
- evaluate_on_rows, capped_scores, reweighted_metrics, capped_record: every method on the subset's rows, in the
  record layout the `capped` table of eval.ablation.tables reads.

Capped subset (Design notes "Capped subgraph edges").
- Rows: per group g, q_g = min(floor(pos_cap / n_groups), n_scored_g) positives drawn at random from the group's
  scored rows, the shortfall floor(pos_cap / n_groups) - q_g recorded; P = sum q_g; N = min(neg_ratio * P,
  available) negatives drawn at random from the other scored rows; all of them shuffled together. The scored rows are
  the scored non-cold test rows (cold flags from the events alone, k = 3); the caller leaves out rows that are
  neither class (retraction-labelled natural rows on an injection track).
- Reserve (G23, G26): eligible labelled papers are papers of `labelled_train` that are an endpoint of a train event
  and of no val or test event (planted rows included); R = min(reserve, eligible), and below MIN_RESERVE (25, so the
  train mask keeps at least 20 positives) the reserve is not drawn and CurvGAD is "not run". R unlabelled training-
  period papers (same rule, outside `labelled_train`) are drawn beside them. Each class is split 80 / 20 (seeded)
  into the train and val masks; the test mask holds every other node, and on an injection track also every labelled
  reserve paper (CurvGAD's internal metric only; they are not scored rows).
- Edges: snapshot edges only (events with t <= t_snap, both directions merged, self-loops removed). Each endpoint and
  reserve paper keeps its nbr_quota incident snapshot edges of lowest seeded hash, where the hash is
  blake2b(seed, lower id, higher id) of the undirected pair: the rule reads the node's own snapshot neighbourhood and
  the seed, never which events were sampled or their class. The edge set is the union of these quota edges; a sampled
  event's own edge enters only when it is a snapshot edge drawn as a quota edge, so on the real track every test-
  period citing paper is isolated, as in the full-size PyGOD input. The hash is symmetric, so a pair two selected
  nodes both hold is drawn once. edge_index stores both directions (the PyGOD layout of snapshot_edges).
- Node bound: 2 (P + N)(1 + q) + (R_lab + R_unlab)(1 + q) >= the node count, checked before any draw; above
  max_nodes the call raises (never truncates: truncation would favour whatever is drawn first).
- Weights for AP and P@k re-weighted to the natural base rate: n_scored / n_sampled per (group, class).

Shape gate (capped_label_blind). Per sampled row and feature (max endpoint degree, endpoint degree sum, local
clustering = the larger of the two endpoints' local clustering coefficients), in the subgraph and in the full
snapshot at t_snap: |AUROC_sub - 0.5| <= |AUROC_full - 0.5| + 0.02 + 2 SE, two-sided, where SE is the delete-one-
cluster jackknife SE of the difference |AUROC_sub - 0.5| - |AUROC_full - 0.5| (clusters: citing paper on the real
track, cartel on an injection track; gate_clusters). The gate also FAILs when an edge of the subset is not a snapshot
edge. On FAIL the track's capped records carry status "shape gate failed" (capped_record) and the case goes to Maor.

Leak argument: the subset's rows are drawn from the labels by design (they are the evaluation rows), but no structure
is: quota edges come from the snapshot (t <= t_snap) by a rule that reads only a node's own snapshot neighbourhood
and the seed, so the edge set carries no label and, on the real track, no test-period edge. The shape gate measures
what the selection of rows still leaves (e.g. many selected members of one cartel picking each other's edges) against
the full snapshot on the same rows. Detectors receive node ids, the edge list and node features only, never
event_class, event_group or weights. Tier-1 references and fills come from train rows; signs from validation rows;
XGBoost reads train labels only; PyGOD fits unsupervised.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from citecurv.eval.baselines import pygod_tier as pg
from citecurv.eval.baselines import tier1_stats as t1
from citecurv.eval.baselines import tier2_xgb as t2

CAP_KEYS = ("max_nodes", "pos_cap", "neg_ratio", "nbr_quota", "reserve", "seed")
MIN_RESERVE = 25          # labelled reserve papers below which CurvGAD is "not run" (80 % of 25 = 20 train positives)
VAL_SHARE = 0.2           # reserve split per class: 80 % train mask, 20 % val mask (G26)
GATE_FEATURES = ("max_endpoint_degree", "endpoint_degree_sum", "local_clustering")
GATE_MARGIN = 0.02
GATE_SE_FACTOR = 2.0
EVENT_COLUMNS = ["event_id", "src_id", "dst_id", "t"]
_TRACK = re.compile(r"inj\d+")


# ----------------------------------------------------------------------------- settings


def cap_settings(cfg=None) -> dict:
    """baselines.cap of the config (configs/default.yaml when cfg is None) as ints; raises on a missing key."""
    if cfg is None:
        from citecurv.config import load_config

        cfg = load_config()
    cap = dict(((cfg.get("baselines") or {}).get("cap")) or {})
    missing = [k for k in CAP_KEYS if k not in cap]
    if missing:
        raise ValueError(f"baselines.cap lacks {missing}")
    return {k: int(cap[k]) for k in CAP_KEYS}


def _tier_settings(settings) -> dict:
    if settings is None:
        from citecurv.config import load_config

        settings = load_config().get("baselines") or {}
    t1s = settings.get("tier1") or {}
    t2s = settings.get("tier2_xgb") or {}
    return {"window_days": int(t1s.get("window_days", 365)), "min_venue_citers": int(t1s.get("min_venue_citers", 3)),
            "max_ref_candidates": int(t1s.get("max_ref_candidates", 20)),
            "num_boost_round": int(t2s.get("num_boost_round", 300)), "max_depth": int(t2s.get("max_depth", 4)),
            "eta": float(t2s.get("eta", 0.1)), "nthread": int(t2s.get("nthread", 1))}


def _split_part(split, ids) -> np.ndarray:
    """split (DataFrame event_id, split or Series event_id -> split) as an array aligned with ids; raises on a gap."""
    if isinstance(split, pd.DataFrame):
        s = pd.Series(split["split"].to_numpy(), index=split["event_id"].to_numpy(dtype=np.int64))
    else:
        s = split
    part = s.reindex(ids)
    if part.isna().any():
        raise ValueError(f"{int(part.isna().sum())} events have no split")
    return part.to_numpy(dtype=object)


def _split_frame(split, events, cold_k=3) -> pd.DataFrame:
    """event_id, split, cold_start aligned with events (cold_start from split when it has the column, else from the
    events alone: fewer than cold_k strictly earlier citations of the cited work)."""
    from citecurv.data.cited import prior_citation_counts

    ids = events["event_id"].to_numpy(dtype=np.int64)
    part = _split_part(split, ids)
    if isinstance(split, pd.DataFrame) and "cold_start" in split.columns:
        c = pd.Series(split["cold_start"].to_numpy(), index=split["event_id"].to_numpy(dtype=np.int64)).reindex(ids)
        if c.isna().any():
            raise ValueError(f"{int(c.isna().sum())} events have no cold_start flag")
        cold = c.to_numpy(dtype=bool)
    else:
        cold = prior_citation_counts(events) < int(cold_k)
    return pd.DataFrame({"event_id": ids, "split": part, "cold_start": cold})


# ----------------------------------------------------------------------------- tier 1 and XGBoost


def _load_booster(booster):
    import xgboost as xgb

    if isinstance(booster, (str, Path)):
        path = Path(booster)
        bst = xgb.Booster()
        bst.load_model(str(path))
        side = path.with_name(path.name + ".features.json")
        cols = json.loads(side.read_text(encoding="utf-8")) if side.exists() else None
        return bst, cols
    return booster, None


def tier_scores(events, works, embeddings, split, event_labels, *, seed=0, booster=None, booster_path=None,
                authorships=None, tier1=None, features_path=None, with_xgboost=True, cold_k=3,
                settings=None) -> tuple[dict, dict]:
    """Tier-1 rules, their rank average and XGBoost: ({method: DataFrame(event_id, score)}, info).

    events: (event_id, src_id, dst_id, t), the whole stream (train, val, test; planted rows included on an injection
    track); works: (work_id, venue_id, ...); embeddings: (ids, vectors) or None; split: DataFrame(event_id, split
    [, cold_start]) or Series; event_labels: (event_id, label) retraction labels. tier1: precomputed
    tier1_stats.compute_features output (reused); features_path: where to write the tier-1 features first (D1 writes
    them before XGBoost). booster: an xgboost Booster or a saved model path (its feature columns are read from the
    "<path>.features.json" sidecar booster_path writes, or from the model); with_xgboost=False skips XGBoost.
    settings: the config's `baselines` block (default configs/default.yaml).

    Frames: "tier1_<feature>" and "tier1_rank_avg" hold every event (filled: no NaN), "xgboost" the test rows.
    info: kept, dropped (features NaN on every train row), signs, neutral (the signed fill value of each frame),
    reference_rows, n_val_rows, feature_columns, booster, booster_reused. Raises when the train split is empty or a
    given booster's feature columns differ from this call's.
    """
    from citecurv.eval.report_s45 import validation_sign

    st = _tier_settings(settings)
    ev = events[EVENT_COLUMNS]
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    sf = _split_frame(split, ev, cold_k)
    if tier1 is None:
        feats = t1.compute_features(ev, works, authorships, window_days=st["window_days"],
                                    min_venue_citers=st["min_venue_citers"],
                                    max_ref_candidates=st["max_ref_candidates"])
    else:
        have = pd.Index(tier1["event_id"].to_numpy(dtype=np.int64))
        if have.has_duplicates or not np.isin(ids, have).all():
            raise ValueError("tier1 features must hold every event exactly once")
        feats = tier1.set_index(have).loc[ids, list(t1.FEATURES)].reset_index(drop=True)
        feats.insert(0, "event_id", ids)
    if features_path is not None:
        Path(features_path).parent.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(features_path, index=False)
    train = (sf["split"] == "train").to_numpy()
    if not train.any():
        raise ValueError("the train split is empty: no reference rows for the tier-1 transforms")
    ref = feats.loc[train]
    dropped = [c for c in t1.FEATURES if ref[c].isna().all()]
    kept = [c for c in t1.FEATURES if c not in dropped]
    frames, signs, neutral, parts = {}, {}, {}, []
    for c in kept:
        r = t1.rule_scores(feats, c, reference=ref)
        name = f"tier1_{c}"
        sg = validation_sign(sf, r, event_labels)
        frames[name] = pd.DataFrame({"event_id": ids, "score": sg * r["score"].to_numpy(dtype=float)})
        refv = ref[c].to_numpy(dtype=float)
        refv = refv[~np.isnan(refv)]
        signs[name], neutral[name] = sg, sg * float(np.median(refv))
        parts.append(t1.ecdf_mid(sg * feats[c].to_numpy(dtype=float), sg * ref[c].to_numpy(dtype=float)))
    if parts:
        ra = np.mean(np.vstack(parts), axis=0)
        sg = validation_sign(sf, pd.DataFrame({"event_id": ids, "score": ra}), event_labels)
        frames["tier1_rank_avg"] = pd.DataFrame({"event_id": ids, "score": sg * ra})
        signs["tier1_rank_avg"], neutral["tier1_rank_avg"] = sg, sg * 0.5
    val = ((sf["split"] == "val") & ~sf["cold_start"]).to_numpy()
    info = {"kept": kept, "dropped": dropped, "signs": signs, "neutral": neutral, "reference_rows": int(train.sum()),
            "n_val_rows": int(val.sum()), "feature_columns": None, "booster": None, "booster_reused": None}
    if not with_xgboost:
        return frames, info

    X = t2.build_features(ev, works, authorships, embeddings, tier1=feats)
    dropped_all = [c for c in t2.TIER2_FEATURES if X.loc[train, c].isna().all()]
    cols = [c for c in t2.TIER2_FEATURES if c not in dropped_all]
    info["dropped"] = dropped_all
    info["feature_columns"] = cols
    labels = event_labels[["event_id", "label"]]
    if booster is None:
        scores, bst = t2.fit_predict(X, labels, sf[["event_id", "split"]], seed=seed, nthread=st["nthread"],
                                     num_boost_round=st["num_boost_round"],
                                     params={"max_depth": st["max_depth"], "eta": st["eta"]}, feature_columns=cols)
        if booster_path is not None:
            path = Path(booster_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            bst.save_model(str(path))
            path.with_name(path.name + ".features.json").write_text(json.dumps(cols), encoding="utf-8")
        reused = False
    else:
        import xgboost as xgb

        bst, side_cols = _load_booster(booster)
        names = list(bst.feature_names) if bst.feature_names else side_cols
        if names is None or list(names) != cols:
            raise ValueError(f"the given booster was fitted on feature columns {names}, this call has {cols}")
        pred = (sf["split"] == "test").to_numpy()
        d = xgb.DMatrix(X.loc[pred, cols].to_numpy(np.float32), feature_names=cols, missing=np.nan)
        scores = pd.DataFrame({"event_id": X.loc[pred, "event_id"].to_numpy(),
                               "score": bst.predict(d).astype(np.float64)})
        reused = True
    frames["xgboost"] = scores
    info["booster"], info["booster_reused"] = bst, reused
    return frames, info


# ----------------------------------------------------------------------------- snapshot


def snapshot_time(track, cutoff, events) -> int:
    """t_snap of the static detectors (G19): the cutoff on track "real", the last test day (max t of the stream) on
    an injection track "inj<r>". Raises on another track or an injection stream that ends at the cutoff."""
    track = str(track)
    if track == "real":
        return int(cutoff)
    if _TRACK.fullmatch(track):
        t_end = int(events["t"].max())
        if t_end <= int(cutoff):
            raise ValueError(f"track {track}: the stream ends at {t_end}, not after the cutoff {cutoff}")
        return t_end
    raise ValueError(f"track must be 'real' or 'inj<r>', not {track!r}")


# ----------------------------------------------------------------------------- the capped subset


@dataclass
class CappedSubset:
    """The shared capped subgraph of one track (module docstring). Detectors get node_ids, edge_index and node
    features only; event_class, event_group and weights serve evaluation."""

    node_ids: np.ndarray        # object (str), endpoints, labelled reserve, unlabelled reserve, quota neighbours
    edge_index: np.ndarray      # int64 (2, 2M): the quota edges, both directions
    event_ids: np.ndarray       # int64: the sampled rows, positives and negatives shuffled together
    reserve_ids: np.ndarray     # object (str): labelled reserve, then unlabelled reserve
    masks: dict                 # train / val / test: bool (N,) aligned with node_ids (G26)
    meta: dict
    event_class: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))   # 1 = a positive of some group
    event_group: np.ndarray = field(default_factory=lambda: np.zeros(0, object))   # a positive's group, "" else
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))               # n_scored / n_sampled
    reserve_labelled: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    @property
    def node_index(self) -> dict:
        return {k: i for i, k in enumerate(self.node_ids.tolist())}


def _edge_hash(seed, lo, hi) -> int:
    h = hashlib.blake2b(f"{lo}\x1f{hi}".encode("utf-8"), digest_size=8, key=str(int(seed)).encode("ascii"))
    return int.from_bytes(h.digest(), "big")


def _undirected(src, dst):
    src = np.asarray(src, dtype=object)
    dst = np.asarray(dst, dtype=object)
    less = src < dst
    return np.where(less, src, dst), np.where(less, dst, src)


def snapshot_pairs(events, t_snap, nodes=None) -> pd.DataFrame:
    """Distinct undirected snapshot pairs (lo, hi, t = first event time) of events with t <= t_snap, self-loops
    removed; with `nodes`, only the pairs touching one of them."""
    t = events["t"].to_numpy()
    src = events["src_id"].astype(str)
    dst = events["dst_id"].astype(str)
    m = (t <= int(t_snap)) & (src.to_numpy() != dst.to_numpy())
    if nodes is not None:
        nodes = set(map(str, nodes))
        m &= (src.isin(nodes) | dst.isin(nodes)).to_numpy()
    lo, hi = _undirected(src.to_numpy()[m], dst.to_numpy()[m])
    pairs = pd.DataFrame({"lo": lo, "hi": hi, "t": t[m].astype(np.int64)})
    return pairs.groupby(["lo", "hi"], sort=True, as_index=False)["t"].min()


def _quota_pairs(events, t_snap, nodes, q, seed) -> pd.DataFrame:
    """Union over `nodes` of each node's q incident snapshot pairs of lowest seeded hash (module docstring)."""
    pairs = snapshot_pairs(events, t_snap, nodes)
    if pairs.empty or q <= 0:
        return pairs.iloc[0:0]
    pairs["h"] = np.array([_edge_hash(seed, a, b) for a, b in zip(pairs["lo"], pairs["hi"])], dtype=np.uint64)
    nodes = set(map(str, nodes))
    a = pairs[pairs["lo"].isin(nodes)].assign(u=lambda f: f["lo"], v=lambda f: f["hi"])
    b = pairs[pairs["hi"].isin(nodes)].assign(u=lambda f: f["hi"], v=lambda f: f["lo"])
    inc = pd.concat([a, b], ignore_index=True).sort_values(["u", "h", "v"], kind="mergesort")
    pick = inc.groupby("u", sort=False).head(int(q))
    return (pick[["lo", "hi", "t"]].drop_duplicates(["lo", "hi"]).sort_values(["lo", "hi"], kind="mergesort")
            .reset_index(drop=True))


def _split_reserve(rng, arr):
    n = len(arr)
    n_val = int(round(VAL_SHARE * n)) if n else 0
    perm = rng.permutation(n)
    return arr[perm[n_val:]], arr[perm[:n_val]]


def capped_subset(events, positives_by_group: dict, scored_rows, split, *, t_snap, max_nodes, pos_cap, neg_ratio,
                  nbr_quota, reserve, labelled_train: set, seed, track="real") -> CappedSubset:
    """The label-blind capped subgraph of one track (module docstring; G20, G23, G26).

    events: the stream (planted rows included on an injection track); positives_by_group: {group: event ids}, every
    id a scored row, groups disjoint; scored_rows: event ids of the scored non-cold test rows the sample is drawn
    from; split: DataFrame(event_id, split) or Series (the reserve's train / val / test endpoints); t_snap: the
    snapshot (snapshot_time); labelled_train: paper ids carrying the paper-level label; track: "real" or "inj<r>"
    (an injection track puts the labelled reserve into the test mask too). Raises ValueError on a positive outside
    scored_rows, overlapping groups, no positive, or a node bound above max_nodes.
    """
    track = str(track)
    if track != "real" and not _TRACK.fullmatch(track):
        raise ValueError(f"track must be 'real' or 'inj<r>', not {track!r}")
    ev = events[EVENT_COLUMNS]
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    if pd.Index(ids).has_duplicates:
        raise ValueError("events.event_id must be unique")
    scored = np.unique(np.asarray(scored_rows, dtype=np.int64))
    if not np.isin(scored, ids).all():
        raise ValueError("scored_rows holds ids that are not events")
    groups = sorted(str(g) for g in positives_by_group)
    if not groups:
        raise ValueError("positives_by_group is empty")
    pos_of = {}
    for g in positives_by_group:
        p = np.unique(np.asarray(list(positives_by_group[g]), dtype=np.int64))
        if not np.isin(p, scored).all():
            raise ValueError(f"group {g}: {int((~np.isin(p, scored)).sum())} positives are not scored rows")
        pos_of[str(g)] = p
    all_pos = np.concatenate([pos_of[g] for g in groups])
    if len(np.unique(all_pos)) != len(all_pos):
        raise ValueError("a positive belongs to two groups")
    neg_cand = np.setdiff1d(scored, all_pos)
    per = int(pos_cap) // len(groups)
    quota = {g: min(per, len(pos_of[g])) for g in groups}
    P = sum(quota.values())
    if P == 0:
        raise ValueError("no positive to sample")
    N = min(int(neg_ratio) * P, len(neg_cand))

    part = _split_part(split, ids)
    src_all = ev["src_id"].astype(str).to_numpy()
    dst_all = ev["dst_id"].astype(str).to_numpy()
    tr = part == "train"
    train_nodes = set(src_all[tr]) | set(dst_all[tr])
    vt_nodes = set(src_all[~tr]) | set(dst_all[~tr])
    lab = {str(x) for x in labelled_train}
    period = train_nodes - vt_nodes
    elig_lab = np.array(sorted(period & lab), dtype=object)
    elig_unl = np.array(sorted(period - lab), dtype=object)
    target = int(reserve)
    r_lab = min(target, len(elig_lab))
    status, reason = "ok", None
    if r_lab < MIN_RESERVE:
        status = "not run"
        reason = (f"{len(elig_lab)} eligible labelled reserve papers (target {target}); CurvGAD needs at least "
                  f"{MIN_RESERVE}")
        r_lab = 0
    r_unl = min(r_lab, len(elig_unl))
    q = int(nbr_quota)
    bound = 2 * (P + N) * (1 + q) + (r_lab + r_unl) * (1 + q)
    if bound > int(max_nodes):
        raise ValueError(f"capped subset: node bound {bound} (P={P}, N={N}, q={q}, reserve {r_lab}+{r_unl}) exceeds "
                         f"max_nodes {max_nodes}; lower pos_cap, neg_ratio, nbr_quota or reserve (never truncated)")

    rng = np.random.default_rng(int(seed))
    chosen = {g: rng.choice(pos_of[g], size=quota[g], replace=False) for g in groups}
    negs = rng.choice(neg_cand, size=N, replace=False)
    rows = np.concatenate([chosen[g] for g in groups] + [negs]).astype(np.int64)
    cls = np.r_[np.ones(P, dtype=np.int8), np.zeros(N, dtype=np.int8)]
    grp = np.array([g for g in groups for _ in range(quota[g])] + [""] * N, dtype=object)
    wts = np.r_[np.concatenate([np.full(quota[g], len(pos_of[g]) / quota[g]) for g in groups if quota[g]]
                               or [np.zeros(0)]),
                np.full(N, len(neg_cand) / N if N else 0.0)]
    order = rng.permutation(len(rows))
    rows, cls, grp, wts = rows[order], cls[order], grp[order], wts[order]
    lab_res = rng.choice(elig_lab, size=r_lab, replace=False) if r_lab else np.zeros(0, dtype=object)
    unl_res = rng.choice(elig_unl, size=r_unl, replace=False) if r_unl else np.zeros(0, dtype=object)
    lab_tr, lab_va = _split_reserve(rng, np.asarray(lab_res, dtype=object))
    unl_tr, unl_va = _split_reserve(rng, np.asarray(unl_res, dtype=object))

    by_id = pd.Series(np.arange(len(ids)), index=ids)
    at = by_id.reindex(rows).to_numpy()
    endpoints = pd.unique(np.column_stack([src_all[at], dst_all[at]]).ravel()).tolist()
    reserve_ids = np.array(list(lab_res) + list(unl_res), dtype=object)
    selected = endpoints + reserve_ids.tolist()
    quota_pairs = _quota_pairs(ev, t_snap, selected, q, seed)
    sel = set(selected)
    nbrs = sorted((set(quota_pairs["lo"]) | set(quota_pairs["hi"])) - sel)
    node_ids = np.array(selected + nbrs, dtype=object)
    if len(node_ids) > bound:  # cannot happen by construction; a guard, not a truncation
        raise AssertionError(f"{len(node_ids)} nodes exceed the bound {bound}")
    index = pd.Series(np.arange(len(node_ids)), index=pd.Index(node_ids))
    a = index.reindex(quota_pairs["lo"].to_numpy()).to_numpy(dtype=np.int64)
    b = index.reindex(quota_pairs["hi"].to_numpy()).to_numpy(dtype=np.int64)
    edge_index = np.stack([np.r_[a, b], np.r_[b, a]]).astype(np.int64)
    if edge_index.shape[1]:
        edge_index = np.unique(edge_index, axis=1)
    max_t = int(quota_pairs["t"].max()) if len(quota_pairs) else None
    if max_t is not None and max_t > int(t_snap):
        raise AssertionError(f"a quota edge has t {max_t} > t_snap {t_snap}")

    is_res = np.isin(node_ids, reserve_ids)
    train_m = np.isin(node_ids, np.r_[lab_tr, unl_tr])
    val_m = np.isin(node_ids, np.r_[lab_va, unl_va])
    test_m = ~is_res
    if track != "real":
        test_m |= np.isin(node_ids, lab_res)
    lab_node = np.isin(node_ids, lab_res)
    unl_node = np.isin(node_ids, unl_res)
    masks = {"train": train_m, "val": val_m, "test": test_m}
    n_pos_scored = int(len(all_pos))
    meta = {
        "track": track, "t_snap": int(t_snap), "seed": int(seed), "max_nodes": int(max_nodes),
        "pos_cap": int(pos_cap), "neg_ratio": int(neg_ratio), "nbr_quota": q, "reserve_target": target,
        "quota_per_group": per,
        "groups": {g: {"n_scored": int(len(pos_of[g])), "quota": int(quota[g]), "shortfall": int(per - quota[g])}
                   for g in groups},
        "class_counts": {"positive": int(P), "negative": int(N)}, "n_neg_scored": int(len(neg_cand)),
        "neg_shortfall": int(int(neg_ratio) * P - N), "base_rate_sample": P / (P + N),
        "base_rate_natural": n_pos_scored / (n_pos_scored + len(neg_cand)),
        "nodes_by_role": {"endpoint": len(endpoints), "reserve_labelled": int(len(lab_res)),
                          "reserve_unlabelled": int(len(unl_res)), "neighbour": len(nbrs)},
        "n_nodes": int(len(node_ids)), "node_bound": int(bound), "n_pairs": int(len(quota_pairs)),
        "n_edges": int(edge_index.shape[1]), "max_edge_t": max_t,
        "edge_rule": "snapshot edges (t <= t_snap); per selected node its nbr_quota incident pairs of lowest "
                     "blake2b(seed, lo, hi); union",
        "reserve": {"target": target, "eligible_labelled": int(len(elig_lab)),
                    "eligible_unlabelled": int(len(elig_unl)), "n_labelled": int(len(lab_res)),
                    "n_unlabelled": int(len(unl_res)), "shortfall": int(target - min(target, len(elig_lab))),
                    "unlabelled_shortfall": int(len(lab_res) - len(unl_res)), "status": status, "reason": reason},
        "masks": {k: {"n": int(m.sum()), "n_labelled_reserve": int((m & lab_node).sum()),
                      "n_unlabelled_reserve": int((m & unl_node).sum())} for k, m in masks.items()},
    }
    reserve_lab = np.r_[np.ones(len(lab_res), dtype=bool), np.zeros(len(unl_res), dtype=bool)]
    return CappedSubset(node_ids=node_ids, edge_index=edge_index, event_ids=rows, reserve_ids=reserve_ids,
                        masks=masks, meta=meta, event_class=cls, event_group=grp, weights=wts.astype(np.float64),
                        reserve_labelled=reserve_lab)


# ----------------------------------------------------------------------------- the subset between Colab steps


CAPPED_ARRAYS = {"node_ids": None, "edge_index": np.int64, "event_ids": np.int64, "reserve_ids": None,
                 "event_class": np.int8, "event_group": None, "weights": np.float64, "reserve_labelled": bool}
CAPPED_FILES = ("subset.npz", "rows.parquet")
MASK_NAMES = ("train", "val", "test")


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _json_scalar(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"{type(obj).__name__} in a capped subset's meta is not JSON serialisable")


def save_capped(subset: CappedSubset, out_dir) -> dict:
    """Write a capped subset for the later Colab steps (plan 2026-11-29 Task 10: D1 and D3.0 draw it; D2 reads its
    CurvGAD npz; D3 CPU and D4 need its rows, classes, groups and weights again).

    Files: subset.npz (every array field and the three masks; ids as unicode strings, so no pickle is needed to
    read it), rows.parquet (event_id, event_class, event_group, weight in subset order: the `rows` file of
    report_s45's real-track spec), and meta.json (the subset's meta and the sha256 of both files), written last.
    Returns {"dir", "rows", "files": {name: sha256}}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, dtype in CAPPED_ARRAYS.items():
        v = np.asarray(getattr(subset, name))
        arrays[name] = v.astype(str) if dtype is None else v.astype(dtype)
    for k in MASK_NAMES:
        arrays[f"mask_{k}"] = np.asarray(subset.masks[k], dtype=bool)
    with open(out / "subset.npz", "wb") as f:
        np.savez(f, **arrays)
    pd.DataFrame({"event_id": arrays["event_ids"], "event_class": arrays["event_class"],
                  "event_group": arrays["event_group"], "weight": arrays["weights"]}).to_parquet(
        out / "rows.parquet", index=False)
    files = {name: _file_sha256(out / name) for name in CAPPED_FILES}
    (out / "meta.json").write_text(json.dumps({"format": "run_s44.save_capped v1", "meta": subset.meta,
                                               "files": files}, indent=1, default=_json_scalar), encoding="utf-8")
    return {"dir": str(out), "rows": str(out / "rows.parquet"), "files": files}


def load_capped(in_dir) -> CappedSubset:
    """The CappedSubset save_capped wrote, after checking both files' sha256 against meta.json (ValueError on a
    mismatch, FileNotFoundError on a missing file); dtypes as capped_subset makes them (ids as Python str in object
    arrays)."""
    d = Path(in_dir)
    info = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    for name in CAPPED_FILES:
        if _file_sha256(d / name) != info["files"][name]:
            raise ValueError(f"{d / name}: sha256 differs from meta.json")
    with np.load(d / "subset.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    kw = {name: (a[name].astype(object) if dtype is None else a[name].astype(dtype))
          for name, dtype in CAPPED_ARRAYS.items()}
    rows = pd.read_parquet(d / "rows.parquet")
    if not np.array_equal(rows["event_id"].to_numpy(dtype=np.int64), kw["event_ids"]):
        raise ValueError(f"{d}: rows.parquet and subset.npz hold other rows")
    return CappedSubset(masks={k: a[f"mask_{k}"].astype(bool) for k in MASK_NAMES}, meta=info["meta"], **kw)


# ----------------------------------------------------------------------------- shapes and the gate


class _Graph:
    """Undirected simple graph in CSR form over node codes 0..n-1 (pairs unique, no self-loops)."""

    def __init__(self, u, v, n):
        u = np.asarray(u, dtype=np.int64)
        v = np.asarray(v, dtype=np.int64)
        a, b = np.r_[u, v], np.r_[v, u]
        order = np.lexsort((b, a))
        self.n = int(n)
        self.indices = b[order]
        self.indptr = np.r_[0, np.cumsum(np.bincount(a, minlength=self.n))].astype(np.int64)

    def degree(self, nodes) -> np.ndarray:
        nodes = np.asarray(nodes, dtype=np.int64)
        return self.indptr[nodes + 1] - self.indptr[nodes]

    def clustering(self, nodes) -> np.ndarray:
        """Local clustering coefficient 2 T / (k (k - 1)) of each node (0 below degree 2)."""
        nodes = np.asarray(nodes, dtype=np.int64)
        uniq, inv = np.unique(nodes, return_inverse=True)
        out = np.zeros(len(uniq))
        mark = np.zeros(self.n, dtype=bool)
        for i, v in enumerate(uniq.tolist()):
            nb = self.indices[self.indptr[v]:self.indptr[v + 1]]
            k = len(nb)
            if k < 2:
                continue
            mark[nb] = True
            starts, lens = self.indptr[nb], self.indptr[nb + 1] - self.indptr[nb]
            total = int(lens.sum())
            offs = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(total)
            out[i] = mark[self.indices[offs]].sum() / (k * (k - 1))
            mark[nb] = False
        return out[inv]


def _features(graph: _Graph, s_code, d_code) -> pd.DataFrame:
    """GATE_FEATURES per row from endpoint codes (-1: a node outside the graph, degree 0, clustering 0)."""
    s_code = np.asarray(s_code, dtype=np.int64)
    d_code = np.asarray(d_code, dtype=np.int64)
    if graph.n == 0:  # no edge at all: every node isolated
        s_code = np.full(len(s_code), -1)
        d_code = np.full(len(d_code), -1)
        graph = _Graph(np.zeros(0), np.zeros(0), 1)
    out = {}
    ds = np.where(s_code >= 0, graph.degree(np.maximum(s_code, 0)), 0)
    dd = np.where(d_code >= 0, graph.degree(np.maximum(d_code, 0)), 0)
    cs = np.where(s_code >= 0, graph.clustering(np.maximum(s_code, 0)), 0.0)
    cd = np.where(d_code >= 0, graph.clustering(np.maximum(d_code, 0)), 0.0)
    out["max_endpoint_degree"] = np.maximum(ds, dd).astype(float)
    out["endpoint_degree_sum"] = (ds + dd).astype(float)
    out["local_clustering"] = np.maximum(cs, cd)
    return pd.DataFrame(out)


def shape_features(pairs, src, dst) -> pd.DataFrame:
    """GATE_FEATURES of rows (src[i], dst[i]) in the undirected graph `pairs` (DataFrame lo, hi; duplicates and
    self-loops are dropped): max endpoint degree, endpoint degree sum, and the larger endpoint local clustering."""
    lo = pairs["lo"].astype(str).to_numpy()
    hi = pairs["hi"].astype(str).to_numpy()
    keep = lo != hi
    lo, hi = _undirected(lo[keep], hi[keep])
    codes, uniq = pd.factorize(np.r_[lo, hi])
    m = len(lo)
    key = np.unique(np.minimum(codes[:m], codes[m:]).astype(np.int64) * len(uniq)
                    + np.maximum(codes[:m], codes[m:]))
    g = _Graph(key // max(len(uniq), 1), key % max(len(uniq), 1), len(uniq))
    index = pd.Index(uniq)
    return _features(g, index.get_indexer(np.asarray(src).astype(str)),
                     index.get_indexer(np.asarray(dst).astype(str)))


def subset_pairs(subset: CappedSubset) -> pd.DataFrame:
    """The subset's undirected edge list (lo, hi) as node ids."""
    ei = subset.edge_index
    ids = np.asarray(subset.node_ids, dtype=object)
    if ei.size == 0:
        return pd.DataFrame({"lo": np.zeros(0, object), "hi": np.zeros(0, object)})
    lo, hi = _undirected(ids[ei[0]], ids[ei[1]])
    return pd.DataFrame({"lo": lo, "hi": hi}).drop_duplicates().reset_index(drop=True)


def subset_endpoints(subset: CappedSubset, events) -> tuple[np.ndarray, np.ndarray]:
    """(src, dst) of the subset's rows, in event_ids order."""
    rows = events.set_index(events["event_id"].to_numpy(dtype=np.int64)).loc[subset.event_ids]
    return rows["src_id"].astype(str).to_numpy(), rows["dst_id"].astype(str).to_numpy()


def _snapshot_graph(events, t_snap):
    """(_Graph over the snapshot's node codes, pd.Index of node ids, sorted unique pair keys)."""
    t = events["t"].to_numpy()
    m = t <= int(t_snap)
    s = events["src_id"].astype(str).to_numpy()[m]
    d = events["dst_id"].astype(str).to_numpy()[m]
    codes, uniq = pd.factorize(np.r_[s, d])
    n = len(uniq)
    a, b = codes[:len(s)].astype(np.int64), codes[len(s):].astype(np.int64)
    keep = a != b
    key = np.unique(np.minimum(a[keep], b[keep]) * n + np.maximum(a[keep], b[keep]))
    return _Graph(key // max(n, 1), key % max(n, 1), n), pd.Index(uniq), key


def _auroc_or_nan(score, y) -> float:
    from citecurv.eval.metrics import auroc

    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return auroc(score, y)


def _label_values(labels, ids) -> np.ndarray:
    if isinstance(labels, pd.DataFrame):
        labels = pd.Series(labels["label"].to_numpy(), index=labels["event_id"].to_numpy(dtype=np.int64))
    y = labels.reindex(ids)
    if y.isna().any():
        raise ValueError(f"{int(y.isna().sum())} subset rows have no label")
    return y.to_numpy(dtype=np.int64)


def gate_clusters(subset: CappedSubset, events, cartel_of=None) -> pd.Series:
    """SE clusters of the shape gate per subset row: "cartel:<id>" for rows in cartel_of (Series event_id ->
    cartel_id, the injection track's truth), else "src:<citing paper>" (the real track's rule)."""
    src, _ = subset_endpoints(subset, events)
    keys = np.array([f"src:{s}" for s in src], dtype=object)
    if cartel_of is not None:
        c = cartel_of.astype(object).reindex(subset.event_ids)  # object: an int id stays "7", never "7.0"
        has = c.notna().to_numpy()
        keys[has] = [f"cartel:{x}" for x in c.to_numpy()[has]]
    return pd.Series(keys, index=subset.event_ids)


def capped_label_blind(subset: CappedSubset, events, t_snap, labels=None, clusters=None) -> dict:
    """The two-sided shape gate of the capped subset (module docstring), a pipeline.gate dict.

    labels: event_id -> 0/1 for the subset rows (Series or DataFrame event_id, label; None: subset.event_class);
    clusters: event_id -> cluster key (gate_clusters; a row without one is its own cluster). value: per feature
    auroc_sub, auroc_full, d = |auroc_sub - 0.5| - |auroc_full - 0.5|, se, limit, pass; n_pos, n_neg, n_clusters,
    edges_outside_snapshot, max_edge_t, t_snap."""
    from citecurv.pipeline import gate

    ids = np.asarray(subset.event_ids, dtype=np.int64)
    y = subset.event_class.astype(np.int64) if labels is None else _label_values(labels, ids)
    src, dst = subset_endpoints(subset, events)
    graph, index, keys = _snapshot_graph(events, t_snap)
    full = _features(graph, index.get_indexer(src), index.get_indexer(dst))
    pairs = subset_pairs(subset)
    sub = shape_features(pairs, src, dst)
    lo, hi = index.get_indexer(pairs["lo"].to_numpy()), index.get_indexer(pairs["hi"].to_numpy())
    known = (lo >= 0) & (hi >= 0)
    pk = np.minimum(lo, hi).astype(np.int64) * len(index) + np.maximum(lo, hi)
    inside = known & np.isin(pk, keys)
    outside = int((~inside).sum())
    if clusters is None:
        ck = pd.Series(ids.astype(str), index=ids)
    else:
        ck = clusters.reindex(ids)
        ck = ck.where(ck.notna(), pd.Series([f"row:{i}" for i in ids], index=ids)).astype(str)
    ccodes = pd.factorize(ck.to_numpy())[0]
    G = int(ccodes.max()) + 1 if len(ccodes) else 0
    feats = {}
    passed = outside == 0
    for f in GATE_FEATURES:
        xs, xf = sub[f].to_numpy(dtype=float), full[f].to_numpy(dtype=float)

        def stat(mask):
            a_s, a_f = _auroc_or_nan(xs[mask], y[mask]), _auroc_or_nan(xf[mask], y[mask])
            return abs(a_s - 0.5) - abs(a_f - 0.5), a_s, a_f

        d, a_s, a_f = stat(np.ones(len(ids), dtype=bool))
        reps = []
        for g in range(G):
            v = stat(ccodes != g)[0]
            if np.isfinite(v):
                reps.append(v)
        if len(reps) >= 2:
            r = np.asarray(reps)
            se, estimable = float(math.sqrt((len(r) - 1) / len(r) * ((r - r.mean()) ** 2).sum())), True
        else:
            se, estimable = 0.0, False
        limit = GATE_MARGIN + GATE_SE_FACTOR * se
        ok = bool(np.isfinite(d) and d <= limit)
        passed &= ok
        feats[f] = {"auroc_sub": a_s, "auroc_full": a_f, "d": d, "se": se, "se_estimable": estimable,
                    "limit": limit, "pass": ok}
    max_t = subset.meta.get("max_edge_t")
    if max_t is not None and max_t > int(t_snap):
        passed = False
    value = {"features": feats, "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), "n_clusters": G,
             "edges_outside_snapshot": outside, "max_edge_t": max_t, "t_snap": int(t_snap),
             "track": subset.meta.get("track")}
    rule = ("per feature (max endpoint degree, endpoint degree sum, local clustering): |AUROC_sub - 0.5| <= "
            "|AUROC_full - 0.5| + 0.02 + 2 SE on the subset rows (SE: delete-one-cluster jackknife of the difference); "
            "every subset edge a snapshot edge (t <= t_snap)")
    return gate(passed, value, rule)


# ----------------------------------------------------------------------------- PyGOD


def pygod_memory_bound(detector, n_nodes, dim, hid=64) -> float:
    """Bytes of the largest float32 tensors a full-batch fit must hold at once (a lower bound, not a peak forecast;
    Design notes "PyGOD scale" and the pygod_tier docstring): features 4 N d, plus DOMINANT's dense N x N adjacency
    (4 N^2), GADNR's (N, hid, hid) tensor (4 N hid^2), or CoLA's per-node embedding (4 N hid)."""
    key = str(detector).lower()
    n, d, h = float(n_nodes), float(dim), float(hid)
    x = 4.0 * n * d
    if key == "dominant":
        return x + 4.0 * n * n
    if key == "gadnr":
        return x + 4.0 * n * h * h
    if key == "cola":
        return x + 4.0 * n * h
    raise ValueError(f"unknown detector {detector!r}; expected one of {sorted(pg.DETECTORS.values())}")


def node_feature_matrix(node_features, node_ids) -> tuple[np.ndarray, int]:
    """(x float32 (len(node_ids), d), number of nodes without a vector). node_features: (ids, vectors) mapped by
    id (a node without a vector gets a zero row, counted; a repeated id keeps its last row), or an array already
    aligned with node_ids."""
    want = np.asarray(node_ids).astype(str)
    if isinstance(node_features, tuple):
        vid, vecs = node_features
        vid = np.asarray(vid).astype(str)
        vecs = np.asarray(vecs)
        if vecs.ndim != 2 or vecs.shape[0] != len(vid):
            raise ValueError(f"vectors must be (len(ids), d); got {vecs.shape} for {len(vid)} ids")
        pos = pd.Series(np.arange(len(vid), dtype=np.int64), index=pd.Index(vid))
        pos = pos[~pos.index.duplicated(keep="last")]
        at = pos.reindex(want).to_numpy()
        have = ~np.isnan(at)
        x = np.zeros((len(want), vecs.shape[1]), dtype=np.float32)
        if have.any():
            x[have] = np.asarray(vecs[at[have].astype(np.int64)], dtype=np.float32)
        return x, int((~have).sum())
    x = np.array(node_features, dtype=np.float32, copy=True)
    if x.ndim != 2 or x.shape[0] != len(want):
        raise ValueError(f"node_features must be (len(node_ids), d); got {x.shape} for {len(want)} ids")
    return x, 0


def pygod_scores(detector, node_features, edge_index, node_ids, events_to_score, *, seed=0, t_snap=None,
                 **kw) -> pd.DataFrame:
    """One PyGOD detector on an explicit edge list (the capped subset's quota edges, or snapshot_edges of the full
    snapshot): pygod_tier.score_pygod with its documented pygod 1.1.0 adjustments; DataFrame(event_id, score) by the
    max rule. attrs: n_zero_feature_rows (nodes without a vector, given zero rows), n_nodes, n_edges."""
    import torch
    from torch_geometric.data import Data

    ids = np.asarray(list(node_ids), dtype=object)
    x, n_missing = node_feature_matrix(node_features, ids)
    ei = np.ascontiguousarray(np.asarray(edge_index, dtype=np.int64))
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError(f"edge_index must be (2, M); got {ei.shape}")
    if ei.size and (ei.min() < 0 or ei.max() >= len(ids)):
        raise ValueError("edge_index refers to a node outside node_ids")
    node_index = {k: i for i, k in enumerate(ids.tolist())}
    if len(node_index) != len(ids):
        raise ValueError("node_ids must be unique")
    data = Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(ei))
    data.num_nodes = len(ids)
    snap = pg.Snapshot(data=data, node_ids=ids, node_index=node_index, cutoff=-1 if t_snap is None else int(t_snap),
                       stats={"n_edges": int(ei.shape[1]), "explicit_edges": True})
    out = pg.score_pygod(detector, snap, events_to_score, int(seed), **kw)
    out.attrs.update(n_zero_feature_rows=int(n_missing), n_nodes=int(len(ids)), n_edges=int(ei.shape[1]))
    return out


# ----------------------------------------------------------------------------- every method on the subset rows


def evaluate_on_rows(frames: dict, event_ids) -> None:
    """Raise ValueError (naming the method) when a frame misses one of the subset rows or repeats an event_id."""
    want = np.asarray(event_ids, dtype=np.int64)
    for name, f in frames.items():
        have = f["event_id"].to_numpy(dtype=np.int64)
        if pd.Index(have).has_duplicates:
            raise ValueError(f"{name}: repeated event_id values")
        miss = ~np.isin(want, have)
        if miss.any():
            raise ValueError(f"{name}: {int(miss.sum())} of {len(want)} subset rows have no score")


def capped_scores(full_scores, frame, subset: CappedSubset, *, method_kind, event_labels=None,
                  neutral=None) -> pd.Series:
    """A method's scores on the subset rows (Series in subset.event_ids order), after its family's sign and NaN rule
    (report_s45.as_scores_frame with rows = the subset): "model" reads `total` (of frame, else of full_scores);
    "control" and "tier1" take the validation sign (event_labels needed); "baseline" sign +1, no NaN allowed.
    Raises on a missing or non-finite subset row."""
    from citecurv.eval.report_s45 import FAMILY_RULES, as_scores_frame, validation_sign

    ids = np.asarray(subset.event_ids, dtype=np.int64)
    if method_kind == "model":
        src = full_scores if frame is None else frame
        s = pd.Series(src["total"].to_numpy(dtype=float), index=src["event_id"].to_numpy(dtype=np.int64))
    else:
        if method_kind not in FAMILY_RULES:
            raise ValueError(f"method_kind must be 'model' or one of {tuple(FAMILY_RULES)}, not {method_kind!r}")
        if frame is None:
            raise ValueError(f"a {method_kind} method needs its (event_id, score) frame")
        if method_kind in ("control", "tier1"):
            if event_labels is None:
                raise ValueError(f"a {method_kind} method needs event_labels for its validation sign")
            sign = validation_sign(full_scores, frame, event_labels)
        else:
            sign = 1
        f = as_scores_frame(full_scores, frame, sign=sign, nan_rule=FAMILY_RULES[method_kind], neutral=neutral,
                            rows=ids)
        s = pd.Series(f["total"].to_numpy(dtype=float), index=f["event_id"].to_numpy(dtype=np.int64))
    out = s.reindex(ids)
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError(f"{int((~np.isfinite(out.to_numpy(dtype=float))).sum())} subset rows have no finite score")
    return out


def reweighted_metrics(scores, y, w, ks=(100,)) -> dict:
    """AP and P@k with row weights (n_scored / n_sampled per (group, class)): each row stands for w rows of the
    natural test set. AP: sklearn's step definition with weighted counts at each distinct score (tied scores enter
    together); P@k: precision among the first k weighted rows in descending score order, ties by input order, the
    row at the k boundary counted in part. Equal to AP and P@k of the population in which every row is repeated w
    times (integer w). Also base_rate = sum(w y) / sum(w) and n_weighted = sum(w)."""
    s = np.asarray(scores, dtype=float).ravel()
    yy = np.asarray(y).ravel().astype(np.int64)
    ww = np.asarray(w, dtype=float).ravel()
    if not (len(s) == len(yy) == len(ww)):
        raise ValueError("scores, y and w must have equal length")
    if not np.isfinite(s).all() or not np.isfinite(ww).all() or (ww <= 0).any():
        raise ValueError("scores must be finite and weights finite and positive")
    if not np.isin(yy, (0, 1)).all():
        raise ValueError("y must be 0/1")
    order = np.argsort(-s, kind="mergesort")
    sd, yd, wd = s[order], yy[order], ww[order]
    cw = np.cumsum(wd)
    cp = np.cumsum(wd * yd)
    total_w = float(cw[-1]) if len(cw) else 0.0
    pos_w = float(cp[-1]) if len(cp) else 0.0
    out = {"base_rate": pos_w / total_w if total_w else float("nan"), "n_weighted": total_w}
    if pos_w > 0:
        last = np.flatnonzero(np.r_[sd[1:] != sd[:-1], True])
        precision = cp[last] / cw[last]
        recall = cp[last] / pos_w
        out["ap"] = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    else:
        out["ap"] = float("nan")
    for k in ks:
        kk = min(float(k), total_w)
        if kk <= 0:
            out[f"p_at_{int(k)}"] = float("nan")
            continue
        take = np.minimum(wd, np.maximum(0.0, kk - (cw - wd)))
        out[f"p_at_{int(k)}"] = float(np.sum(take * yd) / kk)
    return out


def _subset_values(scores, ids) -> np.ndarray:
    if isinstance(scores, pd.DataFrame):
        col = "score" if "score" in scores.columns else "total"
        scores = pd.Series(scores[col].to_numpy(dtype=float), index=scores["event_id"].to_numpy(dtype=np.int64))
    v = scores.reindex(ids).to_numpy(dtype=float)
    if not np.isfinite(v).all():
        raise ValueError(f"{int((~np.isfinite(v)).sum())} subset rows have no finite score (every method must score "
                         "every subset row; apply the family's NaN rule first, capped_scores)")
    return v


def capped_record(method, kind, scores, subset: CappedSubset, *, ks=(100,), gate=None, status=None, seed=0,
                  tags=None) -> dict:
    """One record of the `capped` table (eval.ablation.tables): kind, method, seed, tags {group "capped", track,
    level, snapshot}, test = ranking_metrics on the subset rows (subset order, ties by that shuffled order),
    reweighted {ap, p_at_<k>} to the natural base rate, base_rate, status ("ok", "shape gate failed" when the gate
    FAILed, or the given status, e.g. "not run"), gate; with more than one group, groups {group: {test, reweighted,
    base_rate}} (each group's positives against every negative) and pooled_auroc (the mean of the group AUROCs: equal
    group weight). scores: Series event_id -> score or a frame (capped_scores gives the family rules)."""
    from citecurv.eval.metrics import ranking_metrics

    ids = np.asarray(subset.event_ids, dtype=np.int64)
    s = _subset_values(scores, ids)
    y = subset.event_class.astype(np.int64)
    w = subset.weights

    def rw(mask):
        r = reweighted_metrics(s[mask], y[mask], w[mask], ks)
        return {"ap": r["ap"], **{f"p_at_{int(k)}": r[f"p_at_{int(k)}"] for k in ks}}, r["base_rate"]

    if status is None:
        status = "shape gate failed" if (gate is not None and gate.get("status") == "FAIL") else "ok"
    track = subset.meta["track"]
    snap = ("cutoff" if track == "real" else "t_end") + f":{subset.meta['t_snap']}"
    all_rows = np.ones(len(ids), dtype=bool)
    reweighted, _ = rw(all_rows)
    rec = {"kind": kind, "method": method, "seed": int(seed),
           "tags": {"group": "capped", "track": track, "level": track, "snapshot": snap, **(tags or {})},
           "test": ranking_metrics(s, y, ks), "reweighted": reweighted,
           "base_rate": subset.meta["base_rate_natural"], "status": status, "n_rows": int(len(ids)),
           "capped_meta": {k: subset.meta[k] for k in ("n_nodes", "n_pairs", "max_edge_t", "class_counts",
                                                       "groups", "node_bound", "nodes_by_role")}}
    if gate is not None:
        rec["gate"] = gate
    groups = list(subset.meta["groups"])
    if len(groups) > 1:
        rec["groups"] = {}
        aurocs = []
        for g in groups:
            m = (subset.event_group == g) | (y == 0)
            rg, br = rw(m)
            tg = ranking_metrics(s[m], y[m], ks)
            rec["groups"][g] = {"test": tg, "reweighted": rg, "base_rate": br}
            aurocs.append(tg["auroc"])
        fin = [a for a in aurocs if a is not None and np.isfinite(a)]
        rec["pooled_auroc"] = float(np.mean(fin)) if fin else None
    return rec


# ----------------------------------------------------------------------------- the PyGOD child job


def write_pygod_job(job_dir, detector, *, node_ids, edge_index, events, node_features, seed=0, kw=None, name=None,
                    heartbeat=None) -> Path:
    """Write one PyGOD job for `python -m citecurv.eval.baselines.run_s44 <job.json>`; returns the job path.

    Inputs are plain arrays (npz, npy with str dtype, no pickle) and parquet: the graph (edge_index, node_ids), the
    events to score (event_id, src_id, dst_id) and node_features: (ids, vectors) or an aligned array (written
    here), or a dict {"ids": path, "vectors": path} / {"matrix": path} of files already on disk (e.g. the DyGLib node
    file, read memory-mapped by the child). Every path in the job is absolute."""
    d = Path(job_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    name = name or f"{str(detector).lower()}_s{int(seed)}"
    graph = d / f"{name}_graph.npz"
    np.savez(graph, edge_index=np.asarray(edge_index, dtype=np.int64), node_ids=np.asarray(node_ids).astype(str))
    ev_path = d / f"{name}_events.parquet"
    ev = events[["event_id", "src_id", "dst_id"]].copy()
    ev["src_id"] = ev["src_id"].astype(str)
    ev["dst_id"] = ev["dst_id"].astype(str)
    ev.to_parquet(ev_path, index=False)
    if isinstance(node_features, dict):
        feats = {k: str(Path(v).resolve()) for k, v in node_features.items()}
    elif isinstance(node_features, tuple):
        ids_p, vec_p = d / f"{name}_feature_ids.npy", d / f"{name}_feature_vectors.npy"
        np.save(ids_p, np.asarray(node_features[0]).astype(str))
        np.save(vec_p, np.asarray(node_features[1], dtype=np.float32))
        feats = {"ids": str(ids_p), "vectors": str(vec_p)}
    else:
        mat = d / f"{name}_features.npy"
        np.save(mat, np.asarray(node_features, dtype=np.float32))
        feats = {"matrix": str(mat)}
    job = {"detector": str(detector), "seed": int(seed), "kw": dict(kw or {}), "graph": str(graph),
           "events": str(ev_path), "features": feats,
           "heartbeat": str(Path(heartbeat).resolve()) if heartbeat else str(d / f"{name}_heartbeat.json"),
           "scores": str(d / f"{name}_scores.parquet"), "result": str(d / f"{name}_result.json")}
    path = d / f"{name}_job.json"
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    return path


@contextmanager
def _step_counter(hb):
    """Count optimizer steps (torch's global step post-hook) into the heartbeat's epoch counter; one step per epoch
    in full-batch mode, one per batch otherwise. Yields {"source", "steps"}; "unavailable" without torch or hook."""
    state = {"source": "unavailable", "steps": 0}
    try:
        from torch.optim.optimizer import register_optimizer_step_post_hook
    except ImportError:
        yield state
        return

    def hook(optimizer, args, kwargs):
        state["steps"] += 1
        if hb is not None:
            hb.epoch = state["steps"]

    handle = register_optimizer_step_post_hook(hook)
    state["source"] = "optimizer_post_hook"
    try:
        yield state
    finally:
        handle.remove()


def run_pygod_job(job: dict, heartbeat=None) -> dict:
    """Run one job written by write_pygod_job (in this process): load, fit and score, write scores and the result
    JSON; returns the result. heartbeat: the child's HeartbeatState (its phase and epoch counter are set here)."""
    def phase(p):
        if heartbeat is not None:
            heartbeat.phase = p

    phase("load")
    z = np.load(job["graph"])
    edge_index = np.asarray(z["edge_index"], dtype=np.int64)
    node_ids = z["node_ids"].astype(str)
    events = pd.read_parquet(job["events"])
    f = job["features"]
    nf = (np.load(f["matrix"], mmap_mode="r") if "matrix" in f
          else (np.load(f["ids"]), np.load(f["vectors"], mmap_mode="r")))
    x, n_missing = node_feature_matrix(nf, node_ids)
    phase("fit")
    t0 = time.time()
    with _step_counter(heartbeat) as counter:
        scores = pygod_scores(job["detector"], x, edge_index, node_ids, events, seed=int(job.get("seed", 0)),
                              **dict(job.get("kw") or {}))
    fit_s = time.time() - t0
    phase("write")
    scores[["event_id", "score"]].to_parquet(job["scores"], index=False)
    res = {"status": "ok", "detector": job["detector"], "seed": int(job.get("seed", 0)), "kw": job.get("kw") or {},
           "n_nodes": int(len(node_ids)), "n_edges": int(edge_index.shape[1]), "n_events": int(len(events)),
           "n_zero_feature_rows": int(n_missing), "dim": int(x.shape[1]), "fit_s": fit_s,
           "steps": int(counter["steps"]), "step_counter": counter["source"],
           "memory_bound_bytes": pygod_memory_bound(job["detector"], len(node_ids), x.shape[1],
                                                    int((job.get("kw") or {}).get("hid_dim", 64)))}
    tmp = Path(job["result"] + ".tmp")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tmp.replace(job["result"])
    phase("done")
    return res


def main(argv=None) -> int:
    """Child entry point: `python -m citecurv.eval.baselines.run_s44 <job.json>` (eval.child.run_child)."""
    from citecurv.eval.child import child_setup

    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("usage: python -m citecurv.eval.baselines.run_s44 <job.json>", file=sys.stderr)
        return 2
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    hb = child_setup(job["heartbeat"])
    try:
        run_pygod_job(job, hb)
    finally:
        hb.stop()
        hb._thread.join(timeout=2 * hb.every_s)  # no beat races the last one below
        hb.beat()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
