"""S4.5 planted-cartel evaluation and the S4.4 real-track comparisons (plan docs/superpowers/plans/2026-11-29-s44-
s45-baselines-and-cartels.md, Task 7 and its Design notes; ledger rows G17 to G26).

Records (eval.ablation.write_run layout, read by eval.ablation.tables):

- injection_record: kind "injection", one per (method, realisation r), tags group "injection", level "inj<r>",
  injection_seed r, snapshot. Per planted group and view: ranking_metrics, recall_at_n, n_pos, n_pos_cold, n_nan,
  a finite-rows reading, cartels_hit_at_1000, the cross-group reference share; model cells also rank their cold
  test rows by total_cold (the S4.3 line on full / no_curvature, the G25 line on the cold2 cells).
- cartel_delta -> delta_record: kind "report", group "injection_delta": a paired cartel-clustered interval of
  metric(a) - metric(b) per group and view, pooled over realisations.
- paper_records: kind "report", group "injection_papers"; confound_readings: kind "report", group
  "injection_confounds".
- real_track_records: masked views (group "masked_view") and paired intervals (group "interval") of the `full`
  runs against each baseline or control, every one carrying `family`, which tables() puts in baseline_intervals.

Views. A group's view holds its scored planted rows (positives) and the natural scored test rows (negatives);
other groups' planted rows and retraction-labelled rows leave it. The primary view keeps only negatives whose
cited work is a slice work (G22 / G24); the all-negatives view keeps every negative. Score ties are broken by a
seeded hash of event_id (the view's row order), so top-k lists do not depend on the file order.

Method families (Design notes, "NaN and signs, per method family"): controls take the validation sign of the
retraction labels and rank NaN last; tier-1 rules and the rank average take the validation sign and the neutral
fill of tier1_stats (already applied by the driver; a NaN left over needs the neutral value); XGBoost, PyGOD and
CurvGAD frames ("baseline") must hold no NaN. Every frame entering paired_paper_bootstrap_both or cartel_delta
goes through as_scores_frame, so the paired rows are the headline record's rows; the finite-rows reading and
interval sit beside it with n_nan. The orientation reading max(AUROC, 1 - AUROC) of a control or rule is
labelled "orientation chosen on planted truth, not a method" and is never a result.

Leak argument: everything here reads finished scores, the planted truth and the labels for evaluation only;
nothing feeds back into any score, calibration or sign rule (signs come from retraction validation rows, and
planted rows all lie after the cutoff, outside the validation split).

`python -m citecurv.eval.report_s45 <spec.json>` runs run_report (as a child under eval.child.run_child in D4).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from citecurv.eval.ablation import write_run
from citecurv.eval.inject_run import GROUPS, _auroc_nan_last, group_name
from citecurv.eval.metrics import _paper_metrics, ranking_metrics, top_k_order
from citecurv.eval.report_s43 import (_Ranked, _directed, _labels, _scored_test, cluster_keys, interval_record,
                                      masked_view_records, paired_paper_bootstrap_both, sha256)

VIEWS = ("primary", "all")
FAMILY_RULES = {"control": "last", "tier1": "neutral", "baseline": "none"}
METHOD_KINDS = ("model", *FAMILY_RULES)
NAN_RULES = ("last", "neutral", "none")
ORIENTATION_NOTE = "orientation chosen on planted truth, not a method"
REAL_COMPARE = ("dst_age", "xgboost", "tier1_rank_avg")  # dst_age fixed before D1 (tables' control_method)
COUNT_BINS = ("0", "1", "2-3", "4-7", "8-15", "16+")
_BIN_EDGES = np.array([1, 2, 4, 8, 16])
RUN_COLUMNS = ["event_id", "src_id", "dst_id", "t", "split", "cold_start", "total", "total_cold"]
GROUP_ORDER = tuple(group_name(*g) for g in GROUPS)


# ----------------------------------------------------------------------------- small helpers


def _safe(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)


def _groups(truth) -> list[str]:
    present = set(truth["group"].astype(str))
    return [g for g in GROUP_ORDER if g in present] + sorted(present - set(GROUP_ORDER))


def _frame_series(frame, col=None) -> pd.Series:
    """frame[col] keyed by event_id (col: "score" when present, else "total"); raises on a repeated event_id."""
    col = col or ("score" if "score" in frame.columns else "total")
    ids = frame["event_id"].to_numpy(dtype=np.int64)
    if pd.Index(ids).has_duplicates:
        raise ValueError("score frame has duplicate event_id values")
    return pd.Series(frame[col].to_numpy(dtype=float), index=ids)


def _read_run(run_dir) -> pd.DataFrame:
    return pd.read_parquet(Path(run_dir) / "scores.parquet", columns=RUN_COLUMNS)


def _tie_key(ids, seed=0) -> np.ndarray:
    """splitmix64 of event_id (seeded): the order inside a view, so tied scores fall in a data-independent order."""
    x = np.asarray(ids, dtype=np.int64).view(np.uint64) + np.uint64((int(seed) * 0x9E3779B97F4A7C15) % 2**64)
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def _inputs(paths) -> dict:
    return {str(p): sha256(p) for p in paths}


def _changed_inputs(rec) -> list:
    """The input files of a stored record that are missing or no longer have the sha256 it recorded."""
    return [p for p, digest in (rec.get("inputs") or {}).items()
            if not Path(p).is_file() or sha256(p) != digest]


# ----------------------------------------------------------------------------- families: sign and NaN rule


def as_scores_frame(full_scores, frame, *, sign, nan_rule, neutral=None, rows=None) -> pd.DataFrame:
    """A method's (event_id, score) frame on the rows of the `full` run, in the scores.parquet layout the paired
    bootstrap reads: event_id, split, cold_start, total = sign x score after the family's NaN rule, total_cold NaN.

    nan_rule: "last" (controls: NaN, inf and missing rows below every finite value after the sign), "neutral"
    (tier-1: NaN -> `neutral`, the tier1_stats reference fill, before the sign; raises when NaN is present and no
    neutral value is given), "none" (XGBoost, PyGOD, CurvGAD: raises on a NaN in the frame or a scored test row of
    the run without a score). rows: event ids (a capped subset) to keep, each a row of the run."""
    if sign not in (1, -1):
        raise ValueError(f"sign must be 1 or -1, not {sign!r}")
    if nan_rule not in NAN_RULES:
        raise ValueError(f"nan_rule must be one of {NAN_RULES}, not {nan_rule!r}")
    base = full_scores[["event_id", "split", "cold_start"]].reset_index(drop=True)
    ids = base["event_id"].to_numpy(dtype=np.int64)
    if rows is not None:
        want = pd.unique(np.asarray(rows, dtype=np.int64))
        if not np.isin(want, ids).all():
            raise ValueError(f"{int((~np.isin(want, ids)).sum())} rows are not rows of the full run")
        base = base[np.isin(ids, want)].reset_index(drop=True)
        ids = base["event_id"].to_numpy(dtype=np.int64)
    sc = _frame_series(frame)
    v = sc.reindex(ids).to_numpy(dtype=float)
    v = np.where(np.isfinite(v), v, np.nan)
    scored = (base["split"].to_numpy() == "test") & ~base["cold_start"].to_numpy(dtype=bool)
    if nan_rule == "none":
        if not np.isfinite(sc.to_numpy()).all():
            raise ValueError(f"{int((~np.isfinite(sc.to_numpy())).sum())} NaN or infinite scores in a frame that "
                             "must hold none (XGBoost, PyGOD, CurvGAD)")
        if np.isnan(v[scored]).any():
            raise ValueError(f"{int(np.isnan(v[scored]).sum())} scored test rows of the full run have no score")
        total = sign * v
    elif nan_rule == "neutral":
        if np.isnan(v).any():
            if neutral is None:
                raise ValueError("NaN tier-1 scores need the neutral value (tier1_stats' reference fill)")
            v = np.where(np.isnan(v), float(neutral), v)
        total = sign * v
    else:
        d = sign * v
        fin = np.isfinite(d)
        fill = (float(d[fin].min()) - 1.0) if fin.any() else 0.0
        total = np.where(fin, d, fill)
    return pd.DataFrame({"event_id": ids, "split": base["split"].to_numpy(),
                         "cold_start": base["cold_start"].to_numpy(dtype=bool), "total": total,
                         "total_cold": np.full(len(ids), np.nan)})


def validation_sign(full_scores, frame, event_labels) -> int:
    """+1 or -1: the sign that gives the frame AUROC >= 0.5 on the run's scored validation rows (retraction labels;
    report_s43._directed). Planted rows lie after the cutoff, so they never enter."""
    s = full_scores
    val = (s["split"].to_numpy() == "val") & ~s["cold_start"].to_numpy(dtype=bool)
    ids = s.loc[val, "event_id"].to_numpy(dtype=np.int64)
    sc = _frame_series(frame)
    _, sign = _directed(sc, sc.reindex(ids), _labels(event_labels).reindex(ids).fillna(0).to_numpy())
    return int(sign)


def _family_scores(method_kind, scores, run, event_labels, neutral=None, sign=None):
    """(filled total, raw directed score, cold total or None, direction or None), each keyed by event_id. sign: a
    direction fixed before the run (+1 or -1) in place of the family's rule (validation sign or +1); None keeps it."""
    if method_kind not in METHOD_KINDS:
        raise ValueError(f"method_kind must be one of {METHOD_KINDS}, not {method_kind!r}")
    if sign is not None and sign not in (1, -1):
        raise ValueError(f"sign must be None, 1 or -1, not {sign!r}")
    if method_kind == "model":
        src = run if scores is None else scores
        tot = _frame_series(src, "total")
        cold = (_frame_series(src, "total_cold") if "total_cold" in src.columns
                else pd.Series(np.nan, index=tot.index))
        return tot, tot, cold, None
    if scores is None:
        raise ValueError(f"a {method_kind} method needs its (event_id, score) frame")
    if sign is None:
        sign = validation_sign(run, scores, event_labels) if method_kind in ("control", "tier1") else 1
    filled = as_scores_frame(run, scores, sign=sign, nan_rule=FAMILY_RULES[method_kind], neutral=neutral)
    ids = filled["event_id"].to_numpy(dtype=np.int64)
    raw = (sign * _frame_series(scores)).reindex(ids)
    return pd.Series(filled["total"].to_numpy(), index=ids), raw, None, sign


# ----------------------------------------------------------------------------- views


def in_slice_mask(events, slice_ids) -> pd.Series:
    """event_id -> True when the cited work is a slice work (the primary view's negatives, G22 / G24)."""
    ids = events["event_id"].to_numpy(dtype=np.int64)
    return pd.Series(events["dst_id"].astype(str).isin({str(w) for w in slice_ids}).to_numpy(), index=ids)


def _views(events, slice_ids) -> dict:
    if slice_ids is None:
        return {"all": None}
    return {"primary": in_slice_mask(events, slice_ids), "all": None}


def group_view(scores, truth, event_labels, group, *, part_rows, in_slice=None, seed=0, col=None) -> pd.DataFrame:
    """One planted group's view (module docstring): event_id, score, y (1 = a planted row of `group`).

    scores: frame keyed by event_id (column `col`, default "score" when present, else "total"); part_rows: the
    event ids of the part (scored test rows, or cold test rows for a cold line); truth: event_id, group, cartel_id
    of the realisation; in_slice: Series event_id -> bool for the primary view, None for all negatives. Other
    groups' planted rows and retraction-labelled rows are dropped; rows are ordered by a seeded hash of event_id."""
    sc = _frame_series(scores, col)
    ids = pd.unique(np.asarray(part_rows, dtype=np.int64))
    t_ids = truth["event_id"].to_numpy(dtype=np.int64)
    g_ids = truth.loc[truth["group"].astype(str) == str(group), "event_id"].to_numpy(dtype=np.int64)
    pos = np.isin(ids, g_ids)
    planted = np.isin(ids, t_ids)
    y_ret = _labels(event_labels).reindex(ids).fillna(0).to_numpy()
    keep = pos | (~planted & (y_ret == 0))
    if in_slice is not None:
        keep &= pos | in_slice.reindex(ids).fillna(False).to_numpy(dtype=bool)
    ids, pos = ids[keep], pos[keep]
    order = np.argsort(_tie_key(ids, seed), kind="stable")
    ids, pos = ids[order], pos[order]
    return pd.DataFrame({"event_id": ids, "score": sc.reindex(ids).to_numpy(dtype=float),
                         "y": pos.astype(np.int64)})


def recall_at_n(score, y) -> dict:
    """Positives found in the top n of the ranking, n = the number of positives (the view's scored planted rows).
    Ties fall in input order (the view's hash order). Skipped (recall None) when there is no positive."""
    y = np.asarray(y, dtype=np.int64)
    k = int(y.sum())
    if k == 0:
        return {"k": 0, "found": 0, "recall": None, "note": "no scored planted row in the view: skipped"}
    found = int(y[top_k_order(score)[:k]].sum())
    return {"k": k, "found": found, "recall": found / k}


def _reading(view, raw, cartel_of, ks, oriented=False) -> dict:
    s = view["score"].to_numpy(dtype=float)
    y = view["y"].to_numpy(dtype=np.int64)
    ids = view["event_id"].to_numpy(dtype=np.int64)
    n_pos = int(y.sum())
    rv = raw.reindex(ids).to_numpy(dtype=float)
    fin = np.isfinite(rv)
    out = {"n": int(len(y)), "n_pos": n_pos, "recall_at_n": recall_at_n(s, y), "n_nan": int((~fin).sum()),
           "n_pos_nan": int((~fin & (y == 1)).sum())}
    if n_pos == 0:
        out.update(test=None, finite=None, cartels_hit_at_1000=None)
        return out
    out["test"] = ranking_metrics(s, y, ks)
    out["finite"] = ranking_metrics(rv[fin], y[fin], ks) if y[fin].sum() else None
    top = top_k_order(s)[:1000]
    hit = cartel_of.reindex(ids[top][y[top] == 1]).dropna().unique()
    of = cartel_of.reindex(ids[y == 1]).dropna().unique()
    out["cartels_hit_at_1000"] = {"hit": int(len(hit)), "of": int(len(of))}
    a = out["test"]["auroc"]
    if oriented and a is not None and np.isfinite(a):
        out["orientation_reading"] = {"auroc": float(max(a, 1.0 - a)), "note": ORIENTATION_NOTE}
    return out


def cross_group_reference_share(events, truth, works, field_col="field") -> dict:
    """Per group: the largest (and mean) share of OTHER groups' planted rows among the strictly earlier rows of the
    (field of src, calendar year of t) reference cell each of its planted rows uses (scoring.components). Only the
    field-year level is measured; a row whose cell falls back to (field) or global reads another reference."""
    from citecurv.scoring.components import _field_of

    ev = events[["event_id", "src_id", "t"]].copy()
    ev = ev.astype({"event_id": np.int64, "t": np.int64}).sort_values(["t", "event_id"], kind="stable")
    ev = ev.reset_index(drop=True)
    field = _field_of(works, ev["src_id"].astype(str).to_numpy(), field_col)
    year = ev["t"].to_numpy().astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64)
    cell, _ = pd.factorize(pd.Series(field, dtype=object).astype(str) + "|" + pd.Series(year).astype(str))
    t = ev["t"].to_numpy()
    order = np.lexsort((t, cell))
    cs, ts = cell[order], t[order]
    n = len(cs)
    pos = np.arange(n)
    cell_start = np.searchsorted(cs, cs, "left")
    change = np.r_[True, (cs[1:] != cs[:-1]) | (ts[1:] != ts[:-1])] if n else np.zeros(0, bool)
    block_start = np.maximum.accumulate(np.where(change, pos, 0)) if n else pos
    n_before = block_start - cell_start
    grp = truth.set_index(truth["event_id"].to_numpy(dtype=np.int64))["group"].astype(str)
    g_sorted = grp.reindex(ev["event_id"].to_numpy()[order]).to_numpy(dtype=object)
    groups = _groups(truth)

    def before(mask):
        excl = np.r_[0, np.cumsum(mask)][:-1] if n else np.zeros(0)
        return excl[block_start] - excl[cell_start]

    planted_before = before(pd.notna(g_sorted))
    out = {}
    for g in groups:
        mine = g_sorted == g
        other = planted_before - before(mine)
        rows = mine & (n_before > 0)
        share = other[rows] / n_before[rows]
        out[g] = {"max": float(share.max()) if len(share) else None,
                  "mean": float(share.mean()) if len(share) else None,
                  "n_rows_without_reference": int((mine & (n_before == 0)).sum()), "level": "field_year"}
    return out


# ----------------------------------------------------------------------------- the per-method record


def injection_record(method, method_kind, scores, truth, event_labels, run_dir, *, injection_seed, snapshot,
                     ks=(100, 1000), slice_ids=None, neutral=None, cross_group=None, min_scored=40,
                     inputs=(), sign=None) -> dict:
    """Kind "injection" record of one method on one realisation (module docstring).

    method_kind: "model" (scores None: the run folder's own total and total_cold), "control", "tier1" or
    "baseline" (scores: the method's (event_id, score) frame, scored on the rows of run_dir, the realisation's
    `full` run). slice_ids: slice work ids (adds the primary view); cross_group: cross_group_reference_share's
    result; min_scored: a group with fewer scored planted rows carries short = True ("too few scored rows");
    sign: a direction fixed before the run (+1 or -1) instead of the family's rule (C0-a's text cosine)."""
    run_dir = Path(run_dir)
    run = _read_run(run_dir)
    ids = run["event_id"].to_numpy(dtype=np.int64)
    t_ids = truth["event_id"].to_numpy(dtype=np.int64)
    if not np.isin(t_ids, ids).all():
        raise ValueError(f"{int((~np.isin(t_ids, ids)).sum())} planted rows are not rows of {run_dir}")
    filled, raw, cold_tot, direction = _family_scores(method_kind, scores, run, event_labels, neutral, sign)
    test = run["split"].to_numpy() == "test"
    coldf = run["cold_start"].to_numpy(dtype=bool)
    part_s, part_c = ids[test & ~coldf], ids[test & coldf]
    views = _views(run, slice_ids)
    cartel_of = pd.Series(truth["cartel_id"].to_numpy(dtype=float), index=t_ids)
    fs = pd.DataFrame({"event_id": filled.index.to_numpy(), "score": filled.to_numpy()})
    oriented = method_kind in ("control", "tier1")
    groups = {}
    for g in _groups(truth):
        g_ids = t_ids[truth["group"].astype(str).to_numpy() == g]
        n_s = int(np.isin(g_ids, part_s).sum())
        entry = {"n_planted": int(len(g_ids)), "n_pos_scored": n_s, "n_pos_cold": int(np.isin(g_ids, part_c).sum()),
                 "short": bool(n_s < int(min_scored)), "cross_group_reference_share": (cross_group or {}).get(g),
                 "views": {}}
        for vname, ins in views.items():
            v = group_view(fs, truth, event_labels, g, part_rows=part_s, in_slice=ins)
            entry["views"][vname] = _reading(v, raw, cartel_of, ks, oriented)
        if cold_tot is not None and np.isfinite(cold_tot.reindex(part_c).to_numpy(dtype=float)).any():
            cs = pd.DataFrame({"event_id": cold_tot.index.to_numpy(), "score": cold_tot.to_numpy()})
            entry["cold"] = {}
            for vname, ins in views.items():
                v = group_view(cs, truth, event_labels, g, part_rows=part_c, in_slice=ins)
                fin = np.isfinite(v["score"].to_numpy())
                rd = _reading(v[fin], cold_tot, cartel_of, ks)
                rd["n_nan"] = int((~fin).sum())
                rd["n_pos_nan"] = int((~fin & (v["y"].to_numpy() == 1)).sum())
                entry["cold"][vname] = rd
        groups[g] = entry
    r = int(injection_seed)
    return {"kind": "injection", "method": method, "method_kind": method_kind, "seed": 0,
            "tags": {"group": "injection", "level": f"inj{r}", "injection_seed": r, "snapshot": snapshot},
            "test": None, "direction": direction, "nan_rule": None if method_kind == "model" else
            FAMILY_RULES[method_kind], "ks": [int(k) for k in ks], "groups": groups,
            "inputs": _inputs([run_dir / "scores.parquet", *inputs])}


# ----------------------------------------------------------------------------- the cartel-clustered bootstrap


def cartel_clusters(view_ids, truth, members, events, group) -> pd.Series:
    """Cartel of each view row (float cartel_id, NaN outside the group's cartels): a planted row's own cartel; a
    natural row belongs to its citing paper's cartel when the citing paper is a member, else to its cited paper's;
    a row whose cartel is in another group is NaN (weight 1 in group's bootstrap). members: the cartels frame
    (work_id, cartel_id, group); events: event_id, src_id, dst_id of the realisation's stream."""
    ids = np.asarray(view_ids, dtype=np.int64)
    m = members.drop_duplicates("work_id")
    cart = pd.Series(m["cartel_id"].to_numpy(dtype=float), index=m["work_id"].astype(str).to_numpy())
    cgroup = m.groupby(m["cartel_id"].to_numpy(dtype=np.int64))["group"].first().astype(str)
    planted = truth.set_index(truth["event_id"].to_numpy(dtype=np.int64))["cartel_id"].reindex(ids).to_numpy(float)
    ev = events.set_index(events["event_id"].to_numpy(dtype=np.int64)).reindex(ids)
    nat = np.isnan(planted)
    if ev.loc[nat, "src_id"].isna().any():
        raise ValueError("cartel_clusters: a natural view row is missing from events")
    src_c = cart.reindex(ev["src_id"].astype(str).to_numpy()).to_numpy(dtype=float)
    dst_c = cart.reindex(ev["dst_id"].astype(str).to_numpy()).to_numpy(dtype=float)
    c = np.where(nat, np.where(np.isnan(src_c), dst_c, src_c), planted)
    gc = cgroup.reindex(np.where(np.isnan(c), -1, c).astype(np.int64)).to_numpy(dtype=object)
    return pd.Series(np.where(gc == str(group), c, np.nan), index=ids)


def _cartel_boot(prepared, C, n_draws, seed, min_cartels):
    """prepared: [(r, ranked_a, ranked_b, codes, base, n_clusters_r)]. Returns {metric: {delta, lo, hi, ...}}."""

    def deltas(counts):
        num, den, per = {"ap": 0.0, "auroc": 0.0}, {"ap": 0.0, "auroc": 0.0}, {"ap": {}, "auroc": {}}
        for r, ra, rb, codes, base, nc in prepared:
            if counts is None:
                w, W = None, float(nc)
            else:
                w = np.ones(len(codes))
                m = codes >= 0
                w[m] = counts[codes[m]]
                W = float(counts[base:base + nc].sum())
            if W <= 0:
                continue
            ma, mb = ra.metrics(w), rb.metrics(w)
            for k in num:
                d = ma[k] - mb[k]
                per[k][str(r)] = float(d)
                if np.isfinite(d):
                    num[k] += W * d
                    den[k] += W
        return {k: (num[k] / den[k] if den[k] > 0 else float("nan")) for k in num}, per

    point, per = deltas(None)
    out = {k: {"delta": float(point[k]), "lo": float("nan"), "hi": float("nan"), "excludes_0": False,
               "per_realisation": per[k]} for k in point}
    note = None
    if C < int(min_cartels):
        note = f"fewer than {int(min_cartels)} cartels with a scored planted row: no interval"
    else:
        rng = np.random.default_rng([int(seed), 7919])
        draws = {k: np.empty(int(n_draws)) for k in point}
        for i in range(int(n_draws)):
            counts = np.bincount(rng.integers(0, C, C), minlength=C).astype(float)
            d, _ = deltas(counts)
            for k in d:
                draws[k][i] = d[k]
        for k in out:
            fin = draws[k][np.isfinite(draws[k])]
            if len(fin):
                lo, hi = np.percentile(fin, [2.5, 97.5])
                out[k].update(lo=float(lo), hi=float(hi), excludes_0=bool(lo > 0 or hi < 0))
    return out, note


def cartel_delta(pairs_by_r, truth_by_r, members_by_r, event_labels, *, events_by_r, slice_ids=None, cold=False,
                 n_draws=1000, seed=0, min_cartels=5, groups=None) -> dict:
    """metric(a) - metric(b) per planted group and view, pooled over realisations, with a cartel-clustered
    bootstrap (Design notes, "Bootstrap").

    pairs_by_r: {r: (a, b)} frames in the scores.parquet layout (event_id, split, cold_start, total, total_cold;
    model runs as stored, baselines and controls through as_scores_frame); truth_by_r: {r: truth}; members_by_r:
    {r: cartels frame (work_id, cartel_id, group)}; events_by_r: {r: event_id, src_id, dst_id}; slice_ids: adds the
    primary view; cold: compare the cold test rows by total_cold instead of the scored rows by total.

    Rows: the part's test rows finite on both sides, in the group's view. Clusters are (r, cartel_id) of the
    group's cartels with a scored planted row: the cartel's planted rows and the natural rows touching its members
    (cartel_clusters); every other row keeps weight 1 in every draw. Each draw resamples the pooled clusters with
    replacement, computes the delta per realisation with the drawn weights, and averages the realisation deltas
    weighted by their drawn cartel counts (the point estimate weights each realisation by its cartel count). The
    group's cartels without a scored planted row are counted (n_left_out) and stay at weight 1; with fewer than
    min_cartels clusters there is no interval. groups: compute only these planted groups (the truth keeps every
    group, so the other groups' planted rows still leave each view); None computes all. Returns {group: {view:
    {"ap": {...}, "auroc": {...}, n_clusters, n_left_out, n_pos, n_rows, n_draws, note}}}."""
    col = "total_cold" if cold else "total"
    rs = sorted(pairs_by_r)
    all_truth = pd.concat([truth_by_r[r] for r in rs], ignore_index=True)
    todo = _groups(all_truth)
    if groups is not None:
        todo = [g for g in todo if g in {str(x) for x in groups}]
        if not todo:
            raise ValueError(f"no planted group of {list(groups)} in the truth")
    out = {}
    for g in todo:
        out[g] = {}
        for vname in (VIEWS if slice_ids is not None else ("all",)):
            prepared, n_clusters, left_out, n_pos, n_rows = [], 0, 0, 0, 0
            for r in rs:
                a, b = pairs_by_r[r]
                sa, sb = _scored_test(a, cold=cold, col=col), _scored_test(b, cold=cold, col=col)
                ids = sa.index.intersection(sb.index)
                ok = np.isfinite(sa.reindex(ids).to_numpy()) & np.isfinite(sb.reindex(ids).to_numpy())
                ids = ids[ok].to_numpy(dtype=np.int64)
                ins = in_slice_mask(events_by_r[r], slice_ids) if vname == "primary" else None
                v = group_view(pd.DataFrame({"event_id": ids, "score": sa.reindex(ids).to_numpy()}), truth_by_r[r],
                               event_labels, g, part_rows=ids, in_slice=ins)
                vid = v["event_id"].to_numpy(dtype=np.int64)
                y = v["y"].to_numpy(dtype=np.int64)
                cl = cartel_clusters(vid, truth_by_r[r], members_by_r[r], events_by_r[r], g).to_numpy()
                scored_c = np.unique(cl[(y == 1) & np.isfinite(cl)])
                mem = members_by_r[r]
                all_c = np.unique(mem.loc[mem["group"].astype(str) == g, "cartel_id"].to_numpy(dtype=float))
                left_out += int((~np.isin(all_c, scored_c)).sum())
                lookup = pd.Series(np.arange(len(scored_c)) + n_clusters, index=scored_c)
                codes = lookup.reindex(np.where(np.isfinite(cl), cl, -1.0)).fillna(-1).to_numpy(dtype=np.int64)
                prepared.append((r, _Ranked(sa.reindex(vid).to_numpy(), y), _Ranked(sb.reindex(vid).to_numpy(), y),
                                 codes, n_clusters, len(scored_c)))
                n_clusters += len(scored_c)
                n_pos += int(y.sum())
                n_rows += int(len(y))
            res, note = _cartel_boot(prepared, n_clusters, n_draws, seed, min_cartels)
            if n_pos == 0:
                note = "no scored planted row in any realisation"
            out[g][vname] = {**res, "n_clusters": int(n_clusters), "n_left_out": int(left_out), "n_pos": int(n_pos),
                             "n_rows": int(n_rows), "n_draws": int(n_draws), "cold": bool(cold), "note": note}
    return out


def delta_record(comparison, scope, result, *, realisations, inputs=()) -> dict:
    """Kind "report", group "injection_delta": one cartel_delta result (scope "scored" or "cold")."""
    a, b = comparison
    return {"kind": "report", "method": f"{a} - {b}", "seed": -1,
            "tags": {"group": "injection_delta", "level": "injection"}, "test": None, "comparison": [a, b],
            "scope": scope, "realisations": [int(r) for r in realisations], "groups": result,
            "inputs": _inputs(inputs)}


# ----------------------------------------------------------------------------- per paper


def _labelled_papers(run, event_labels) -> set:
    """Papers carrying a retraction label: the citing paper of a positive event labelled through it (via_src),
    the cited paper of one labelled through it (via_dst); both endpoints when the labels have no source columns."""
    lab = event_labels[event_labels["label"].astype(int) == 1]
    rows = run.set_index(run["event_id"].to_numpy(dtype=np.int64)).reindex(lab["event_id"].to_numpy(dtype=np.int64))
    ok = rows["src_id"].notna().to_numpy()
    src, dst = rows["src_id"].astype(str).to_numpy(), rows["dst_id"].astype(str).to_numpy()
    if "via_src" in lab.columns and "via_dst" in lab.columns:
        vs = lab["via_src"].fillna(0).to_numpy(dtype=bool)
        vd = lab["via_dst"].fillna(0).to_numpy(dtype=bool)
        neither = ~vs & ~vd
        return set(src[ok & (vs | neither)]) | set(dst[ok & (vd | neither)])
    return set(src[ok]) | set(dst[ok])


def _auroc_few(pos, neg_sorted) -> float:
    lo = np.searchsorted(neg_sorted, pos, "left")
    hi = np.searchsorted(neg_sorted, pos, "right")
    return float(np.mean((lo + hi) / 2.0) / len(neg_sorted))


def _bin_matched(score, member, bins):
    per_bin, num, den = [], 0.0, 0
    for b, name in enumerate(COUNT_BINS):
        m = bins == b
        nm, nn = int(member[m].sum()), int((~member[m]).sum())
        a = _auroc_few(score[m][member[m]], np.sort(score[m][~member[m]])) if nm and nn else None
        per_bin.append({"bin": name, "n_members": nm, "n_nonmembers": nn, "auroc": a})
        if a is not None:
            num += nm * a
            den += nm
    return (num / den if den else None), per_bin


def paper_records(method, method_kind, scores, truth, cartels, event_labels, run_dir, *, injection_seed, snapshot,
                  slice_ids=None, node_scores=None, neutral=None, n_perm=200, seed=0, ks=(100, 1000),
                  inputs=()) -> dict:
    """Kind "report", group "injection_papers" (Design notes, "Per-paper reading"): per group and view, the
    group's member papers against non-member papers of the same bin of natural scored test-event count (0, 1,
    2-3, 4-7, 8-15, 16+); retraction-labelled papers and members of other groups are left out.

    A paper's events are the view's rows it is an endpoint of (citing or cited). Event-level methods: paper score
    = mean of its event scores (the G10 aggregate; metrics._paper_metrics(agg="mean") gives the pooled reading,
    agg="max" the secondary "count-biased" one); node-level detectors (node_scores: work_id, score): the paper's own
    node score. auroc_bin_matched = per-bin AUROCs averaged with the bins' member counts; the null comes from
    n_perm permutations of the event scores within the view (node scores among the papers for node detectors)."""
    run_dir = Path(run_dir)
    run = _read_run(run_dir)
    filled, _, _, _ = _family_scores(method_kind, scores, run, event_labels, neutral)
    fs = pd.DataFrame({"event_id": filled.index.to_numpy(), "score": filled.to_numpy()})
    test = run["split"].to_numpy() == "test"
    ids_all = run["event_id"].to_numpy(dtype=np.int64)
    part = ids_all[test & ~run["cold_start"].to_numpy(dtype=bool)]
    t_ids = truth["event_id"].to_numpy(dtype=np.int64)
    idx = run.set_index(ids_all)
    nat = idx.loc[part[~np.isin(part, t_ids)]]
    nat_count = pd.concat([nat["src_id"], nat["dst_id"]]).astype(str).value_counts()
    labelled = _labelled_papers(run, event_labels)
    members_all = set(cartels["work_id"].astype(str))
    node = (None if node_scores is None else
            pd.Series(node_scores["score"].to_numpy(dtype=float), index=node_scores["work_id"].astype(str).to_numpy()))
    rng = np.random.default_rng([int(seed), 3571])
    groups = {}
    for g in _groups(truth):
        mem_g = set(cartels.loc[cartels["group"].astype(str) == g, "work_id"].astype(str))
        groups[g] = {}
        for vname, ins in _views(run, slice_ids).items():
            v = group_view(fs, truth, event_labels, g, part_rows=part, in_slice=ins)
            s = v["score"].to_numpy(dtype=float)
            ev = idx.loc[v["event_id"].to_numpy(dtype=np.int64)]
            paper = np.r_[ev["src_id"].astype(str).to_numpy(), ev["dst_id"].astype(str).to_numpy()]
            codes, uniq = pd.factorize(paper)
            uniq = np.asarray(uniq, dtype=object)
            n = len(uniq)
            is_m = np.isin(uniq, list(mem_g))
            in_any = np.isin(uniq, list(members_all))
            is_lab = np.isin(uniq, list(labelled))
            keep = is_m | (~in_any & ~is_lab)
            bins = np.digitize(nat_count.reindex(uniq).fillna(0).to_numpy(dtype=float), _BIN_EDGES)
            cnt = np.maximum(np.bincount(codes, minlength=n), 1)

            def paper_score(sv):
                if node is not None:
                    return sv
                return np.bincount(codes, weights=np.r_[sv, sv], minlength=n) / cnt

            if node is not None:
                base = node.reindex(uniq).to_numpy(dtype=float)
                if np.isnan(base[keep]).any():
                    raise ValueError(f"{int(np.isnan(base[keep]).sum())} view papers have no node score")
            else:
                base = s
            score = paper_score(base)
            matched, per_bin = _bin_matched(score[keep], is_m[keep], bins[keep])
            null = []
            for _ in range(int(n_perm)):
                if node is not None:
                    perm = score.copy()
                    perm[keep] = rng.permutation(score[keep])
                    sc_p = perm
                else:
                    sc_p = paper_score(rng.permutation(s))
                a, _ = _bin_matched(sc_p[keep], is_m[keep], bins[keep])
                if a is not None:
                    null.append(a)
            null = np.asarray(null, dtype=float)
            entry = {"auroc_bin_matched": matched, "bins": per_bin, "n_members": int((is_m & keep).sum()),
                     "n_nonmembers": int((~is_m & keep).sum()), "n_labelled_excluded": int((is_lab & ~in_any).sum()),
                     "null": {"n_perm": int(n_perm), "mean": float(null.mean()) if len(null) else None,
                              "sd": float(null.std(ddof=1)) if len(null) > 1 else None,
                              "p95": float(np.percentile(null, 95)) if len(null) else None,
                              "p_value": (float((np.sum(null >= matched) + 1) / (len(null) + 1))
                                          if len(null) and matched is not None else None)}}
            if node is None:
                row_keep = keep[codes]
                row_pos = is_m[codes].astype(np.int64)
                s2 = np.r_[s, s]
                if row_pos[row_keep].sum():
                    entry["pooled"] = _paper_metrics(s2[row_keep], row_pos[row_keep], paper[row_keep], ks, agg="mean")
                    entry["max"] = {**_paper_metrics(s2[row_keep], row_pos[row_keep], paper[row_keep], ks, agg="max"),
                                    "note": "count-biased"}
                else:
                    entry["pooled"], entry["max"] = None, None
            else:
                entry["pooled"] = (ranking_metrics(score[keep], is_m[keep].astype(np.int64), ks)
                                   if is_m[keep].any() else None)
                entry["max"] = None
            groups[g][vname] = entry
    r = int(injection_seed)
    return {"kind": "report", "method": method, "method_kind": method_kind, "seed": 0,
            "tags": {"group": "injection_papers", "level": f"inj{r}", "injection_seed": r, "snapshot": snapshot},
            "test": None, "n_perm": int(n_perm), "groups": groups,
            "inputs": _inputs([run_dir / "scores.parquet", *inputs])}


# ----------------------------------------------------------------------------- confound readings


def null_pairs(planted_events, works, *, exclude, events, seed=0, field_col="field") -> pd.DataFrame:
    """For each planted row (u, v, t): a null pair (u, v') with v' outside every cartel (exclude: the members of
    every group and realisation), of v's field (the pool), published before t, whose publication day is the
    closest to v's (the age rule: the same cited age up to the day), never u itself, never a citation u already
    makes in `events`, never a pair already drawn. Equal gaps are broken at random (seed). Returns event_id (the
    planted row's), src_id, dst_id (None when no candidate exists), t, age_gap_days."""
    from citecurv.eval.inject import _pub_days
    from citecurv.scoring.components import _field_of

    w = works.drop_duplicates("work_id")
    wid = w["work_id"].astype(str).to_numpy()
    pub = pd.Series(_pub_days(w).to_numpy(dtype=float), index=wid)
    fld = pd.Series(_field_of(w, wid, field_col), index=wid)
    excl = {str(x) for x in exclude}
    rng = np.random.default_rng([int(seed), 4243])
    elig = ~pd.Index(wid).isin(excl) & np.isfinite(pub.to_numpy())
    pool = pd.DataFrame({"work_id": wid[elig], "pub": pub.to_numpy()[elig], "field": fld.to_numpy()[elig]})
    pool = pool.sort_values(["field", "pub", "work_id"], kind="stable")
    by_field = {f: (d["pub"].to_numpy(), d["work_id"].to_numpy()) for f, d in pool.groupby("field", sort=False)}
    pe = planted_events.reset_index(drop=True)
    srcs = set(pe["src_id"].astype(str))
    ev = events[events["src_id"].astype(str).isin(srcs)]
    used = set(zip(ev["src_id"].astype(str), ev["dst_id"].astype(str)))
    rows = []
    for eid, u, v, t in zip(pe["event_id"].to_numpy(dtype=np.int64), pe["src_id"].astype(str),
                            pe["dst_id"].astype(str), pe["t"].to_numpy(dtype=np.int64)):
        pick, gap = None, None
        arr = by_field.get(fld.get(v))
        pv = pub.get(v, np.nan)
        if arr is not None and np.isfinite(pv):
            pubs, names = arr
            i = int(np.searchsorted(pubs, pv))
            lo, hi = i - 1, i
            while lo >= 0 or hi < len(pubs):
                dl = pv - pubs[lo] if lo >= 0 else np.inf
                dh = pubs[hi] - pv if hi < len(pubs) else np.inf
                if dl < dh or (dl == dh and rng.random() < 0.5):
                    j, lo = lo, lo - 1
                else:
                    j, hi = hi, hi + 1
                cand = str(names[j])
                if pubs[j] < t and cand != u and (u, cand) not in used:
                    pick, gap = cand, float(abs(pubs[j] - pv))
                    break
        if pick is not None:
            used.add((u, pick))
        rows.append((int(eid), u, pick, int(t), gap))
    return pd.DataFrame(rows, columns=["event_id", "src_id", "dst_id", "t", "age_gap_days"])


def confound_readings(full_scores, nocurv_scores, truth, event_labels, *, injection_seed, cosine, coupling,
                      null_overlap, slice_ids=None, coupling_sign=1, min_per_bin=20, max_bins=4, inputs=()) -> dict:
    """Kind "report", group "injection_confounds" (Design notes, "Confound readings"), per group and view:

    - cosine_bins: full minus no_curvature (AUROC, AP) within bins of the endpoints' SPECTER2 cosine (cosine:
      event_id, cosine), bin edges from the planted rows' quantiles, min(max_bins, n_planted // min_per_bin) bins
      (none below min_per_bin planted rows with a cosine), the outer edges open;
    - null_pairs: the AUROC of planted vs natural rows next to null pairs vs natural rows, both scored by the
      coupling control (coupling_sign x minus the overlap; coupling: event_id, overlap of the injected stream;
      null_overlap: event_id of the planted row, overlap of its null pair from overlap_of_pairs), NaN last; null
      pairs without a candidate are dropped and counted."""
    sa, sb = _scored_test(full_scores), _scored_test(nocurv_scores)
    ids = sa.index.intersection(sb.index)
    ok = np.isfinite(sa.reindex(ids).to_numpy()) & np.isfinite(sb.reindex(ids).to_numpy())
    ids = ids[ok].to_numpy(dtype=np.int64)
    cos = _frame_series(cosine, "cosine")
    share = -float(coupling_sign) * _frame_series(coupling, "overlap")
    nshare = -float(coupling_sign) * _frame_series(null_overlap, "overlap")
    fs = pd.DataFrame({"event_id": ids, "score": sa.reindex(ids).to_numpy()})
    groups = {}
    for g in _groups(truth):
        groups[g] = {}
        for vname, ins in _views(full_scores, slice_ids).items():
            v = group_view(fs, truth, event_labels, g, part_rows=ids, in_slice=ins)
            vid, y = v["event_id"].to_numpy(dtype=np.int64), v["y"].to_numpy(dtype=np.int64)
            a, b = sa.reindex(vid).to_numpy(), sb.reindex(vid).to_numpy()
            c = cos.reindex(vid).to_numpy(dtype=float)
            cf = np.isfinite(c)
            entry = {"n_cosine_nan": int((~cf).sum()), "cosine_bins": [], "note": None}
            pc = c[(y == 1) & cf]
            nb = min(int(max_bins), len(pc) // int(min_per_bin))
            if nb < 1:
                entry["note"] = f"fewer than {int(min_per_bin)} planted rows with a cosine: no bins"
            else:
                edges = np.unique(np.quantile(pc, np.linspace(0, 1, nb + 1)))
                edges = np.r_[-np.inf, edges[1:-1], np.inf] if len(edges) > 2 else np.array([-np.inf, np.inf])
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = cf & (c >= lo) & (c < hi)
                    row = {"lo": None if not np.isfinite(lo) else float(lo),
                           "hi": None if not np.isfinite(hi) else float(hi),
                           "n_planted": int(y[m].sum()), "n_natural": int((y[m] == 0).sum()),
                           "delta_auroc": None, "delta_ap": None}
                    if 0 < y[m].sum() < m.sum():
                        ma, mb = ranking_metrics(a[m], y[m]), ranking_metrics(b[m], y[m])
                        row["delta_auroc"] = float(ma["auroc"] - mb["auroc"])
                        row["delta_ap"] = float(ma["ap"] - mb["ap"])
                    entry["cosine_bins"].append(row)
            pos, neg = vid[y == 1], vid[y == 0]
            sp, sneg = share.reindex(pos).to_numpy(), share.reindex(neg).to_numpy()
            have = np.isin(pos, nshare.index.to_numpy())
            sn = nshare.reindex(pos[have]).to_numpy()
            entry["null_pairs"] = {
                "auroc_planted_vs_natural": _auroc_nan_last(np.r_[sp, sneg], np.r_[np.ones(len(sp)),
                                                                                    np.zeros(len(sneg))]),
                "auroc_null_vs_natural": _auroc_nan_last(np.r_[sn, sneg], np.r_[np.ones(len(sn)),
                                                                                 np.zeros(len(sneg))]),
                "n_planted": int(len(pos)), "n_null": int(len(sn)), "n_null_missing": int((~have).sum()),
                "n_null_nan": int(np.isnan(sn).sum()), "n_planted_nan": int(np.isnan(sp).sum()),
                "n_natural": int(len(neg))}
            groups[g][vname] = entry
    r = int(injection_seed)
    return {"kind": "report", "method": "full - no_curvature", "seed": 0,
            "tags": {"group": "injection_confounds", "level": f"inj{r}", "injection_seed": r}, "test": None,
            "coupling_sign": int(coupling_sign), "groups": groups, "inputs": _inputs(inputs)}


# ----------------------------------------------------------------------------- the real track


def real_track_records(full_dirs, frames: dict, labels, masks, batches, *, compare=REAL_COMPARE, n_draws=1000,
                       seed=0, level="real", reuse=None, emit=None) -> list[dict]:
    """Masked views and paired intervals of the real-label track (Design notes, "Real-track comparisons").

    full_dirs: the `full` run folders (one per seed); frames: {method: {"frame": (event_id, score), "family":
    "control" | "tier1" | "baseline", "neutral": value or None, "rows": event ids of a capped subset or None,
    "inputs": [files]}}; masks: {name: Series event_id -> keep, or (Series, note)}; batches: {work_id: batch id}
    for the batch cluster key (None: the citing paper). Every frame passes through as_scores_frame on each full
    run's rows (validation sign per run for controls and tier-1). Records: one masked view per (full run, frame,
    mask) (group "masked_view", the frame's method, the run's seed), and for each method in `compare` the paired
    interval full - method per seed and pooled (seed -1), views "scored:<metric>" ("capped:<metric>" on a capped
    subset), plus "scored_finite:<metric>" on rows finite on both sides when the raw frame has NaN (`n_nan`).
    reuse(key, group) -> record or None and emit(record, key) give run_report its checkpoints."""
    out = []
    full_dirs = [Path(d) for d in full_dirs]
    norm = {k: (v if isinstance(v, tuple) else (v, None)) for k, v in (masks or {}).items()}
    loaded = {}

    def load(d):
        if d not in loaded:
            loaded[d] = (json.loads((d / "metrics.json").read_text(encoding="utf-8")), _read_run(d))
        return loaded[d]

    def done(key, group):
        rec = reuse(key, group) if reuse is not None else None
        if rec is not None:
            out.append(rec)
        return rec is not None

    def put(rec, key):
        if emit is not None:
            emit(rec, key)
        out.append(rec)

    keys = None
    for method, spec in frames.items():
        fam = spec["family"]
        if fam not in FAMILY_RULES:
            raise ValueError(f"{method}: family must be one of {tuple(FAMILY_RULES)}, not {fam!r}")
        frame, rows, extra = spec["frame"], spec.get("rows"), list(spec.get("inputs") or [])
        per = {}
        for d in full_dirs:
            m, sc = load(d)
            sign = validation_sign(sc, frame, labels) if fam in ("control", "tier1") else 1
            filled = as_scores_frame(sc, frame, sign=sign, nan_rule=FAMILY_RULES[fam], neutral=spec.get("neutral"),
                                     rows=rows)
            raw = filled.copy()
            raw["total"] = (sign * _frame_series(frame)).reindex(filled["event_id"].to_numpy()).to_numpy()
            per[d] = (m, sc, filled, raw, sign)
            if rows is None:
                for name, (keep, note) in norm.items():
                    key = f"{d.name}__{method}__{name}"
                    if not done(key, "masked_view"):
                        r = masked_view_records(d, labels, {name: (keep, note)}, level, frame=filled, method=method,
                                                inputs=extra)[0]
                        r.update(family=fam, direction=int(sign))
                        put(r, key)
        if method not in compare:
            continue
        prefix = "capped" if rows is not None else "scored"
        row_mask = None if rows is None else pd.Series(True, index=pd.unique(np.asarray(rows, dtype=np.int64)))
        m0, sc0, f0, raw0, _ = per[full_dirs[0]]
        scored0 = _scored_test(f0).index
        if row_mask is not None:
            scored0 = scored0[row_mask.reindex(scored0).fillna(False).to_numpy(dtype=bool)]
        n_nan = int((~np.isfinite(raw0.set_index("event_id")["total"].reindex(scored0).to_numpy())).sum())
        variants = [(prefix, 2), (f"{prefix}_finite", 3)] if n_nan else [(prefix, 2)]
        for variant, which in variants:
            seeds = [-1] + [int(per[d][0]["seed"]) for d in full_dirs]
            for s in seeds:
                ks = [f"{per[full_dirs[0]][0]['method']}__{method}__{variant}_{mm}__{s}" for mm in ("ap", "auroc")]
                if reuse is not None and all(reuse(k, "interval") is not None for k in ks):
                    for k in ks:
                        done(k, "interval")
                    continue
                use = full_dirs if s == -1 else [d for d in full_dirs if int(per[d][0]["seed"]) == s]
                if keys is None:
                    ev = sc0[["event_id", "src_id", "dst_id"]]
                    keys = cluster_keys(ev, labels, batches)
                pairs = [(per[d][1], per[d][which]) for d in use]
                both = paired_paper_bootstrap_both(pairs, labels, keys, n_draws=n_draws, seed=seed, row_mask=row_mask)
                inputs = [d / "scores.parquet" for d in use] + extra
                for mm, k in zip(("ap", "auroc"), ks):
                    rec = interval_record((per[use[0]][0]["method"], method), f"{variant}:{mm}", both[mm], s, inputs,
                                          level)
                    rec.update(family=fam, n_nan=n_nan, direction=int(per[use[0]][4]),
                               finite_rows=which == 3)
                    put(rec, k)
    return out


# ----------------------------------------------------------------------------- the whole regeneration


class _Realisation:
    """One realisation's inputs for run_report, loaded once on first use."""

    def __init__(self, rz, truth, cartels, cells, works):
        self.r, self.rz, self.truth, self.cartels, self.cells = int(rz["r"]), rz, truth, cartels, cells
        self.frames = rz.get("frames") or {}
        self.full_dir = cells["full"]
        self.works = works
        self._memo = {}

    def full_run(self):
        if "run" not in self._memo:
            self._memo["run"] = _read_run(self.full_dir)
        return self._memo["run"]

    def frame(self, method):
        if ("frame", method) not in self._memo:
            self._memo[("frame", method)] = pd.read_parquet(self.frames[method]["path"])
        return self._memo[("frame", method)]

    def cross(self):
        if self.works is None:
            return None
        if "cross" not in self._memo:
            self._memo["cross"] = cross_group_reference_share(self.full_run(), self.truth, self.works)
        return self._memo["cross"]

    def side(self, method, labels):
        """(scores frame in the scores.parquet layout, its input file) of a cell or a frame method."""
        if method in self.cells:
            return _read_run(self.cells[method]), self.cells[method] / "scores.parquet"
        fsp = self.frames[method]
        run, fam = self.full_run(), fsp["family"]
        sign = fsp.get("sign")  # a direction fixed before the run (C0-a's text cosine), else the family's rule
        if sign is None:
            sign = validation_sign(run, self.frame(method), labels) if fam in ("control", "tier1") else 1
        return (as_scores_frame(run, self.frame(method), sign=sign, nan_rule=FAMILY_RULES[fam],
                                neutral=fsp.get("neutral")), fsp["path"])


def _check_planted(pdir: Path):
    meta = pdir / "meta.json"
    if not meta.exists():
        return
    files = json.loads(meta.read_text(encoding="utf-8")).get("files") or {}
    from citecurv.eval.inject_run import _sha

    for name in ("truth.parquet", "cartels.parquet"):
        if name in files and _sha(pdir / name) != files[name]:
            raise ValueError(f"{pdir / name}: sha256 differs from meta.json")


def run_report(spec: dict) -> list[dict]:
    """Regenerate every S4.5 record (and the S4.4 real-track records) from run folders and score frames. Each
    record is written as soon as it is made under <out>/runs/<stable name>/metrics.json, and an existing one is
    reused unless a file it read is missing or changed since (spec["force"] recomputes everything). Spec keys:

    heartbeat (optional, read by main: the child's heartbeat file for eval.child.run_child), out, labels (retraction labels: event_id, label[, via_src, via_dst]), slice_works (parquet work_id: adds the
    primary views), works (work_id, pub_date, field: cross-group share and null pairs), context (the S4.3 context
    rows, for the null pairs' overlap), n_draws, n_perm, seed, force;
    realisations: [{r, planted (folder with truth.parquet and cartels.parquet, checked against meta.json when
    present), runs (folder with <cell>_0/ run folders), snapshot (default "t<=T_END"), frames ({method: {path,
    family, neutral, snapshot, node_scores}}), papers (methods; default every cell and frame), cosine (event_id,
    cosine), coupling (event_id, overlap of the injected stream), null_overlap (optional: event_id, overlap)}];
    deltas: [[a, b], ...] on the scored rows (a cell or a frame method each); cold_deltas: on the cold rows
    (default [["full_cold2", "no_curvature_cold2"]] when both cells exist in every realisation);
    real: {full_dirs, labels (default: labels), frames ({method: {path, family, neutral, rows (parquet event_id)}}),
    masks ({name: parquet event_id, keep}), mask_notes, batches (JSON {work_id: batch id}), compare, level}."""
    from citecurv.curvature.overlap import overlap_of_pairs

    out = Path(spec["out"])
    runs_out = out / "runs"
    labels = pd.read_parquet(spec["labels"])
    slice_ids = (set(pd.read_parquet(spec["slice_works"])["work_id"].astype(str)) if spec.get("slice_works")
                 else None)
    works = pd.read_parquet(spec["works"]) if spec.get("works") else None
    context = pd.read_parquet(spec["context"]) if spec.get("context") else None
    n_draws, n_perm, seed = int(spec.get("n_draws", 1000)), int(spec.get("n_perm", 200)), int(spec.get("seed", 0))
    force = bool(spec.get("force"))
    records = []

    def reuse(name):
        p = runs_out / _safe(name) / "metrics.json"
        if force or not p.exists():
            return None
        rec = json.loads(p.read_text(encoding="utf-8"))
        changed = _changed_inputs(rec)
        if changed:  # a file it read was rewritten since (a rerun on another host): made again, never mixed
            print(f"{name}: recomputed, {len(changed)} input files changed (e.g. {changed[0]})", flush=True)
            return None
        return rec

    def emit(rec, name):
        # written as soon as it is made; the in-memory list then holds the stored (JSON) form, as on a rerun
        write_run(runs_out / _safe(name), rec)

    realis, all_members = [], set()
    for rz in spec.get("realisations") or []:
        fixed = sorted(m for m, f in (rz.get("frames") or {}).items() if f.get("sign") is not None)
        if fixed:  # _Realisation.side would honour it while the records below take the family's sign
            raise ValueError(f"run_report takes no frame with a fixed sign ({fixed}); c0_checks.run_c0 does")
        pdir = Path(rz["planted"])
        _check_planted(pdir)
        truth = pd.read_parquet(pdir / "truth.parquet")
        cartels = pd.read_parquet(pdir / "cartels.parquet")
        all_members |= set(cartels["work_id"].astype(str))
        realis.append((rz, truth, cartels))

    def cells_of(runs: Path) -> dict:
        found = {}
        for d in sorted(runs.iterdir()) if runs.is_dir() else []:
            mp = d / "metrics.json"
            if d.name.endswith("_0") and mp.exists() and (d / "scores.parquet").exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if m.get("kind") == "model":
                    found[m["method"]] = d
        return found

    reals = []
    for rz, truth, cartels in realis:
        cells = cells_of(Path(rz["runs"]))
        if "full" not in cells:
            raise ValueError(f"realisation {rz['r']}: no full_0 run under {rz['runs']}")
        reals.append(_Realisation(rz, truth, cartels, cells, works))
    for x in reals:
        r, snap = x.r, x.rz.get("snapshot", "t<=T_END")
        for cell, d in x.cells.items():
            if reuse(f"{cell}_inj{r}") is None:
                rec = injection_record(cell, "model", None, x.truth, labels, d, injection_seed=r, snapshot="stream",
                                       slice_ids=slice_ids, cross_group=x.cross())
                emit(rec, f"{cell}_inj{r}")
            records.append(reuse(f"{cell}_inj{r}") if not force else rec)
        for method, fsp in x.frames.items():
            if reuse(f"{method}_inj{r}") is None:
                rec = injection_record(method, fsp["family"], x.frame(method), x.truth, labels, x.full_dir,
                                       injection_seed=r, snapshot=fsp.get("snapshot", snap), slice_ids=slice_ids,
                                       neutral=fsp.get("neutral"), cross_group=x.cross(), inputs=[fsp["path"]])
                emit(rec, f"{method}_inj{r}")
            records.append(reuse(f"{method}_inj{r}") if not force else rec)
        for method in x.rz.get("papers") or [*x.cells, *x.frames]:
            name = f"report_injection_papers_{method}_inj{r}"
            if reuse(name) is None:
                if method in x.cells:
                    rec = paper_records(method, "model", None, x.truth, x.cartels, labels, x.cells[method],
                                        injection_seed=r, snapshot="stream", slice_ids=slice_ids, n_perm=n_perm,
                                        seed=seed)
                else:
                    fsp = x.frames[method]
                    node = pd.read_parquet(fsp["node_scores"]) if fsp.get("node_scores") else None
                    rec = paper_records(method, fsp["family"], x.frame(method), x.truth, x.cartels, labels,
                                        x.full_dir, injection_seed=r, snapshot=fsp.get("snapshot", snap),
                                        slice_ids=slice_ids, node_scores=node, neutral=fsp.get("neutral"),
                                        n_perm=n_perm, seed=seed, inputs=[fsp["path"]])
                emit(rec, name)
            records.append(reuse(name) if not force else rec)
        if x.rz.get("cosine") and x.rz.get("coupling") and "no_curvature" in x.cells:
            name = f"report_injection_confounds_inj{r}"
            if reuse(name) is None:
                run = x.full_run()
                if x.rz.get("null_overlap"):
                    nul = pd.read_parquet(x.rz["null_overlap"])
                else:
                    if works is None:
                        raise ValueError("confound readings need spec['works'] (or a null_overlap file)")
                    prow = run[run["event_id"].isin(x.truth["event_id"])][["event_id", "src_id", "dst_id", "t"]]
                    pairs = null_pairs(prow, works, exclude=all_members, events=run, seed=seed)
                    pairs = pairs[pairs["dst_id"].notna()].reset_index(drop=True)
                    ov = overlap_of_pairs(run[["event_id", "src_id", "dst_id", "t"]], pairs, context=context)
                    nul = pd.DataFrame({"event_id": pairs["event_id"].to_numpy(), "overlap": ov["overlap"].to_numpy()})
                rec = confound_readings(run, _read_run(x.cells["no_curvature"]), x.truth, labels, injection_seed=r,
                                        cosine=pd.read_parquet(x.rz["cosine"]),
                                        coupling=pd.read_parquet(x.rz["coupling"]), null_overlap=nul,
                                        slice_ids=slice_ids,
                                        inputs=[x.rz["cosine"], x.rz["coupling"], x.full_dir / "scores.parquet"])
                emit(rec, name)
            records.append(reuse(name) if not force else rec)

    rs = [x.r for x in reals]
    by_r = {x.r: x for x in reals}
    cold_default = [["full_cold2", "no_curvature_cold2"]] if reals and all(
        {"full_cold2", "no_curvature_cold2"} <= set(x.cells) for x in reals) else []
    jobs = [(tuple(c), "scored") for c in spec.get("deltas") or []]
    jobs += [(tuple(c), "cold") for c in (spec.get("cold_deltas") if spec.get("cold_deltas") is not None
                                          else cold_default)]
    for (a, b), scope in jobs:
        name = f"report_injection_delta_{a}__{b}__{scope}"
        if reuse(name) is None:
            pairs, inputs = {}, []
            for r in rs:
                (fa, pa), (fb, pb) = by_r[r].side(a, labels), by_r[r].side(b, labels)
                pairs[r] = (fa, fb)
                inputs += [pa, pb]
            events_by_r = {r: by_r[r].full_run()[["event_id", "src_id", "dst_id"]] for r in rs}
            res = cartel_delta(pairs, {r: by_r[r].truth for r in rs}, {r: by_r[r].cartels for r in rs}, labels,
                               events_by_r=events_by_r, slice_ids=slice_ids, cold=scope == "cold", n_draws=n_draws,
                               seed=seed)
            rec = delta_record((a, b), scope, res, realisations=rs, inputs=inputs)
            emit(rec, name)
        records.append(reuse(name) if not force else rec)

    real = spec.get("real")
    if real:
        rlabels = pd.read_parquet(real["labels"]) if real.get("labels") else labels
        rframes = {}
        for method, fsp in (real.get("frames") or {}).items():
            rows = pd.read_parquet(fsp["rows"])["event_id"].to_numpy(dtype=np.int64) if fsp.get("rows") else None
            rframes[method] = {"frame": pd.read_parquet(fsp["path"]), "family": fsp["family"],
                               "neutral": fsp.get("neutral"), "rows": rows, "inputs": [fsp["path"]]}
        notes = real.get("mask_notes") or {}
        masks = {name: (pd.read_parquet(p).set_index("event_id")["keep"], notes.get(name))
                 for name, p in (real.get("masks") or {}).items()}
        batches = json.loads(Path(real["batches"]).read_text()) if real.get("batches") else None
        records += real_track_records(real["full_dirs"], rframes, rlabels, masks, batches,
                                      compare=tuple(real.get("compare") or REAL_COMPARE), n_draws=n_draws, seed=seed,
                                      level=real.get("level", "real"),
                                      reuse=lambda key, group: reuse(f"report_{group}_{key}"),
                                      emit=lambda rec, key: emit(rec, f"report_{rec['tags']['group']}_{key}"))
    return records


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m citecurv.eval.report_s45 <spec.json>", file=sys.stderr)
        return 2
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    hb = None
    if spec.get("heartbeat"):  # a run_child child (D1, D4): oom_score_adj 1000 and a heartbeat (eval.child)
        from citecurv.eval.child import child_setup

        hb = child_setup(spec["heartbeat"])
        hb.phase = "report"
    try:
        recs = run_report(spec)
    finally:
        if hb is not None:
            hb.stop()
            hb._thread.join(timeout=2 * hb.every_s)  # no beat races the last one below
            hb.phase = "done"
            hb.beat()
    print(f"{len(recs)} records written or reused")
    return 0


if __name__ == "__main__":
    sys.exit(main())
