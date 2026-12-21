"""Real-case records of the combined learner (plan 2026-12-15 idea 1, Task 6; rulings R4, R14, R23, R32, R34, R35).
NOT pinned: a fix here falls under the amendment rule and remakes only the real-case records (report.RECORD_CODE).

- learner_real_intervals: comparison D. report_s45.real_track_records can only make `full` minus a method, so the
  pairs are built here on report_s43.paired_paper_bootstrap_both (which takes row_mask), cluster_keys and
  interval_record. The batch map of the stored real track is required: without it the "batch" clustering silently
  equals the citing-paper one (R34).
- unseen_identity_mask: one row set for every pair of comparison D (section 7.1): a test positive is dropped when its
  citing or cited work is an endpoint of a retraction-positive event with t <= C; negatives are kept.
- positive_cluster_counts / unseen_floor: the floor of the unseen-identities view (40 positive events and 5 positive
  clusters under each clustering).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from citecurv.eval.learner.decide import REAL_CLUSTERINGS, UNSEEN_FLOOR


def unseen_identity_mask(natural_events, event_labels, cutoff_c) -> pd.Series:
    """event_id -> keep over natural_events (event_id, src_id, dst_id, t): False exactly for the positives with
    t > cutoff_c whose citing or cited work is an endpoint of a positive with t <= cutoff_c."""
    ev = natural_events
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    lab = event_labels.set_index(event_labels["event_id"].to_numpy(dtype=np.int64))["label"]
    y = lab.reindex(ids).fillna(0).to_numpy(dtype=np.int64)
    t = ev["t"].to_numpy(dtype=np.int64)
    src, dst = ev["src_id"].astype(str).to_numpy(), ev["dst_id"].astype(str).to_numpy()
    early = (y == 1) & (t <= int(cutoff_c))
    known = set(src[early]) | set(dst[early])
    later = (y == 1) & (t > int(cutoff_c))
    drop = later & (np.isin(src, list(known)) | np.isin(dst, list(known)))
    return pd.Series(~drop, index=ids, name="keep")


def positive_cluster_counts(events, labels, batches, row_mask) -> dict:
    """{"n_pos": positive events kept, "src", "dst", "batch": distinct clusters among them} over the rows of events
    (the scored test rows of the view) inside row_mask (None: every row)."""
    from citecurv.eval.report_s43 import cluster_keys

    keys = cluster_keys(events, labels, batches)
    ids = events["event_id"].to_numpy(dtype=np.int64)
    y = labels.set_index(labels["event_id"].to_numpy(dtype=np.int64))["label"].reindex(ids).fillna(0).to_numpy()
    keep = (y == 1)
    if row_mask is not None:
        keep &= row_mask.reindex(ids).fillna(False).to_numpy(dtype=bool)
    pos = ids[keep]
    return {"n_pos": int(len(pos)), **{k: int(keys[k].reindex(pos).nunique()) for k in REAL_CLUSTERINGS}}


def unseen_floor(counts: dict, floor=UNSEEN_FLOOR) -> bool:
    """The view leads only with at least min_events positive events and min_clusters clusters under each clustering
    (rulings R23, R32)."""
    return counts["n_pos"] >= int(floor["min_events"]) and all(counts[k] >= int(floor["min_clusters"])
                                                               for k in REAL_CLUSTERINGS)


def learner_real_intervals(pairs: list, labels, events, batches, *, row_mask=None, n_draws=1000, seed=0,
                           view=None) -> list[dict]:
    """Interval records (report_s43.interval_record, AP and AUROC from one set of draws) of left - right for each
    (left name, left frame, right name, right frame) in pairs; frames in the scores.parquet layout (model runs as
    stored, with NaN on cold rows; other methods through as_scores_frame). row_mask: Series event_id -> keep (the
    unseen-identities view). batches: {work_id: batch id}, required. Each record carries per_key {clustering: {lo,
    hi, n_clusters}}."""
    from citecurv.eval.report_s43 import cluster_keys, interval_record, paired_paper_bootstrap_both

    if not batches:
        raise ValueError("learner_real_intervals needs the stored real track's batch map: without it the 'batch' "
                         "clustering silently equals the citing-paper one")
    keys = cluster_keys(events[["event_id", "src_id", "dst_id"]], labels, batches)
    vname = view or ("unseen" if row_mask is not None else "scored")
    out = []
    for lname, lframe, rname, rframe in pairs:
        both = paired_paper_bootstrap_both([(lframe, rframe)], labels, keys, n_draws=n_draws, seed=seed,
                                           row_mask=row_mask)
        for m in ("ap", "auroc"):
            rec = interval_record((lname, rname), f"{vname}:{m}", both[m], 0, [], "real")
            out.append(rec)
    return out


def claim_intervals(records: list, left: str, comparators, *, metric: str, view: str) -> dict:
    """{comparator: {clustering: {point, lo, hi}}} for claim 3 from learner_real_intervals' records."""
    out = {}
    for rec in records:
        a, b = rec["comparison"]
        if a != left or b not in comparators or rec["view"] != f"{view}:{metric}":
            continue
        out[b] = {k: {"point": float(rec["delta"]), "lo": float(rec["per_key"][k]["lo"]),
                      "hi": float(rec["per_key"][k]["hi"])} for k in REAL_CLUSTERINGS}
    missing = [c for c in comparators if c not in out]
    if missing:
        raise ValueError(f"claim 3: no {view}:{metric} interval of {left} against {missing}")
    return out


LABEL_VIEWS = ("all", "citing_side", "cited_side", "per_citing_paper", "per_cited_paper")


def real_rows(sides: dict, natural_run: pd.DataFrame, event_labels: pd.DataFrame, masks: dict) -> list[dict]:
    """Per-row real-case numbers (plan 7.1, review C3): for every side (method -> frame with event_id and total or
    score) and every view (name -> Series event_id -> keep, or None for every row), AUROC, AP, P@100 and R@1000 on the
    scored natural test rows (split "test", not cold), with the citing-side, cited-side and per-paper views of
    eval.metrics.label_views. Rows a side leaves NaN are counted in n_nan and left out of that side's numbers."""
    from citecurv.eval.metrics import label_views, ranking_metrics
    from citecurv.pipeline import label_sources

    run = natural_run
    scored = run[(run["split"] == "test") & ~run["cold_start"].to_numpy(dtype=bool)]
    ids = scored["event_id"].to_numpy(dtype=np.int64)
    lab = event_labels.set_index(event_labels["event_id"].to_numpy(dtype=np.int64))
    y = lab["label"].reindex(ids).fillna(0).to_numpy().astype(np.int64)
    src = label_sources(ids, event_labels)
    src_ids, dst_ids = scored["src_id"].to_numpy(), scored["dst_id"].to_numpy()
    out = []
    for method, f in sides.items():
        col = "total" if "total" in f.columns else "score"
        s = pd.Series(f[col].to_numpy(dtype=float), index=f["event_id"].to_numpy(dtype=np.int64)).reindex(ids).to_numpy()
        for view, keep in masks.items():
            k = np.ones(len(ids), dtype=bool) if keep is None else keep.reindex(ids).fillna(False).to_numpy(dtype=bool)
            finite = np.isfinite(s)
            n_nan = int((k & ~finite).sum())
            k = k & finite
            got = {"all": ranking_metrics(s[k], y[k])}
            if src is not None:
                got.update(label_views(s[k], y[k], src[0][k], src[1][k], src_ids[k], dst_ids[k]))
            for lv in LABEL_VIEWS:
                if lv not in got:
                    continue
                m = got[lv]
                out.append({"method": method, "view": view, "label view": lv, "n": m["n"], "n_pos": m["n_pos"],
                            "n_nan": n_nan, "AUROC": m["auroc"], "AP": m["ap"], "P@100": m["p_at_100"],
                            "R@1000": m["found_at_1000"] / m["n_pos"] if m["n_pos"] else float("nan")})
    return out
