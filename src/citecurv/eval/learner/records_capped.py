"""Capped-subgraph records of the combined learner, comparison A-capped (plan 2026-12-15 idea 1, section 7.2, Task 6;
ruling R35). NOT pinned: a fix here falls under the amendment rule and remakes only the capped records.

The stored capped subset is read with run_s44.load_capped (read-only; the cell does that) and every subset row must
carry a score of every fold used (run_s44.evaluate_on_rows). Injection track: one record `learner_full` whose
groups[g] come from run_s44.capped_record on the scores of the fold that scores g (decide.fold_for_group), whose
pooled_auroc is the mean of those group AUROCs, and whose top-level `test` and `reweighted` are left empty (the
capped table's "all" row would otherwise mix models of different folds); plus `learner_full_seen` from fold "all"
as it comes. Real track: one record from fold "all", on the subset rows the retraction-notice rule keeps (row_keep,
records_real.notice_keep; the record says how many rows and positives left; the stored rows of the other methods
beside it keep them). Read as description only: point values per group beside curvgad, dominant and gadnr, no bar
and no claim (a capped group holds about 33 positives).
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from citecurv.eval.learner.decide import fold_for_group


def _series(frame) -> pd.Series:
    if isinstance(frame, pd.Series):
        return frame
    return pd.Series(frame["score"].to_numpy(dtype=float), index=frame["event_id"].to_numpy(dtype=np.int64))


def capped_learner_records(scores_by_fold: dict, subset, track: str, *, row_keep=None) -> list[dict]:
    """The learner's capped records (module docstring). scores_by_fold: {fold: (event_id, score) frame or Series}
    covering the subset rows; subset: run_s44.CappedSubset; track: "injection" or "real"; row_keep (real track
    only): Series event_id -> keep of the retraction-notice rule, an event it does not name staying."""
    from citecurv.eval.baselines.run_s44 import capped_record, evaluate_on_rows

    if track not in ("injection", "real"):
        raise ValueError(f"track must be 'injection' or 'real', not {track!r}")
    left = None
    if row_keep is not None:
        if track != "real":
            raise ValueError("the retraction-notice rule applies to the real track only")
        ids = np.asarray(subset.event_ids, dtype=np.int64)
        k = row_keep.reindex(ids).fillna(True).to_numpy(dtype=bool)
        cls = np.asarray(subset.event_class)
        left = {"rows": int((~k).sum()), "positives": int(((~k) & (cls == 1)).sum())}
        kept = copy.copy(subset)  # the rows only; the graph and the meta stay as stored
        kept.event_ids, kept.event_class = ids[k], cls[k]
        kept.event_group, kept.weights = np.asarray(subset.event_group)[k], np.asarray(subset.weights)[k]
        subset = kept
    ids = np.asarray(subset.event_ids, dtype=np.int64)
    if "all" not in scores_by_fold:
        raise ValueError("capped_learner_records needs the scores of fold 'all'")
    frames = {f"learner_full[{f}]": pd.DataFrame({"event_id": _series(v).index, "score": _series(v).to_numpy()})
              for f, v in scores_by_fold.items()}
    evaluate_on_rows(frames, ids)
    tags = {"learner": True}
    all_rec = capped_record("learner_full", "model", _series(scores_by_fold["all"]), subset, tags=tags)
    if track == "real":
        if left is not None:
            all_rec["notices_left"] = left
        return [all_rec]
    groups = list(subset.meta["groups"])
    need = {g: fold_for_group(g) for g in groups}
    missing = sorted(set(need.values()) - set(scores_by_fold))
    if missing:
        raise ValueError(f"capped_learner_records: no scores of fold {missing}")
    by_fold = {f: capped_record("learner_full", "model", _series(scores_by_fold[f]), subset, tags=tags)
               for f in sorted(set(need.values()))}
    rec = {**all_rec, "groups": {g: by_fold[need[g]]["groups"][g] for g in groups}, "folds": need,
           "test": None, "reweighted": None}
    aurocs = [rec["groups"][g]["test"]["auroc"] for g in groups]
    fin = [a for a in aurocs if a is not None and np.isfinite(a)]
    rec["pooled_auroc"] = float(np.mean(fin)) if fin else None
    seen = {**all_rec, "method": "learner_full_seen",
            "note": "fold 'all' as it comes: the model saw every age-matched level"}
    return [rec, seen]
