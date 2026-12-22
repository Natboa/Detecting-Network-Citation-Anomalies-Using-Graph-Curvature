"""Ring records of the combined learner (plan 2026-12-15 idea 1, Task 6; rulings R14, R15, R35). NOT pinned: a fix
here falls under the amendment rule (section 7.4 step 6a) and remakes only the ring records (report.RECORD_CODE).

- learner_injection_record: report_s45.injection_record scores every planted group from one frame, so it is called
  once per fold (method kind "baseline": sign +1, no NaN allowed) and each group is taken from the fold that scores it
  (decide.fold_for_group): an age-matched level from the model that never saw that level, the plain groups from fold
  "all".
- contribution_frame: the per-citation block breakdown of learner_full (choice 5), with the fold that made each row.
- loso_range: the range of learner_full's AUROC per group over the refits that each leave one learning stream out
  (section 7.1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from citecurv.eval.learner import train
from citecurv.eval.learner.decide import fold_for_group
from citecurv.eval.learner.features import FEATURES

SNAPSHOT = "stream (causal), frozen learner"


def learner_injection_record(row, frames_by_fold: dict, planted, labels, *, run_dir, injection_seed,
                             snapshot=SNAPSHOT, slice_ids=None, min_scored=40, inputs=()) -> dict:
    """Kind "injection" record of one learner row on one realisation. frames_by_fold: {fold: (event_id, score) frame
    of that fold's booster on the realisation's scored test rows}; planted: the realisation's truth; run_dir: its
    `full` run folder (rows, split, cold flags). Raises ValueError when a fold a group needs is missing."""
    groups = sorted(planted["group"].astype(str).unique())
    need = {g: fold_for_group(g) for g in groups}
    missing = sorted(set(need.values()) - set(frames_by_fold))
    if missing:
        raise ValueError(f"{row}: no frame of fold {missing}")
    from citecurv.eval.report_s45 import injection_record

    recs = {f: injection_record(row, "baseline", frames_by_fold[f], planted, labels, run_dir,
                                injection_seed=injection_seed, snapshot=snapshot, slice_ids=slice_ids,
                                min_scored=min_scored, inputs=list(inputs))
            for f in sorted(set(need.values()))}
    first = recs[sorted(recs)[0]]
    out = {**first, "groups": {g: recs[need[g]]["groups"][g] for g in groups}, "folds": need}
    merged = {}
    for r in recs.values():
        merged.update(r["inputs"])
    out["inputs"] = merged
    return out


def seen_record(row, frame_all, planted, labels, *, run_dir, injection_seed, slice_ids=None, inputs=()) -> dict:
    """The "<row>_seen" record: the age-matched groups scored by fold "all", whose model saw every level ("same
    generator" upper bound, marked circular, never the headline)."""
    from citecurv.eval.report_s45 import injection_record

    aged = planted[planted["group"].astype(str).str.startswith("age_matched/")]
    rec = injection_record(f"{row}_seen", "baseline", frame_all, aged, labels, run_dir, injection_seed=injection_seed,
                           snapshot=SNAPSHOT, slice_ids=slice_ids, inputs=list(inputs))
    rec["note"] = "same generator: the model saw every level; circular, never the headline"
    return rec


def contribution_frame(boosters_by_fold: dict, table: pd.DataFrame, truth) -> pd.DataFrame:
    """learner_full's block contributions on a test stream's scored test rows: the age-matched planted rows of level L
    from fold lolo_L, every other row from fold "all"; a column `fold` names the model. Rows in table order."""
    out = train.block_contributions(boosters_by_fold["all"], table, FEATURES, part="test")
    out["fold"] = "all"
    out = out.set_index("event_id")
    for g in sorted(truth["group"].astype(str).unique()):
        if not g.startswith("age_matched/"):
            continue
        fold = fold_for_group(g)
        ids = truth.loc[truth["group"].astype(str) == g, "event_id"].to_numpy(dtype=np.int64)
        part = table[table["event_id"].isin(ids)]
        if not len(part):
            continue
        c = train.block_contributions(boosters_by_fold[fold], part, FEATURES, part="test").set_index("event_id")
        c["fold"] = fold
        out.loc[c.index, c.columns] = c
    return out.reset_index()


def _group_auroc(rec, g, view):
    v = rec["groups"].get(g, {}).get("views", {}).get(view) or {}
    t = v.get("test")
    return float(t["auroc"]) if t and t.get("auroc") is not None else np.nan


def loso_range(frames_by_left_out: dict, planted: dict, labels, *, slice_ids=None) -> dict:
    """{group: (min, max)} over the leave-one-stream-out refits of learner_full's AUROC (primary view when slice_ids
    is given, else the all-negatives view), each refit's AUROC being the mean over the test realisations.
    frames_by_left_out: {left_out r: {test r: {fold: frame}}}; planted: {test r: {"truth", "run_dir"}}."""
    view = "primary" if slice_ids is not None else "all"
    per = {}
    for left, by_r in frames_by_left_out.items():
        vals = {}
        for r, frames in by_r.items():
            rec = learner_injection_record("learner_full_loso", frames, planted[r]["truth"], labels,
                                           run_dir=planted[r]["run_dir"], injection_seed=r, slice_ids=slice_ids)
            for g in rec["groups"]:
                vals.setdefault(g, []).append(_group_auroc(rec, g, view))
        per[left] = {g: float(np.nanmean(v)) for g, v in vals.items()}
    groups = sorted({g for d in per.values() for g in d})
    return {g: (float(np.nanmin([per[k][g] for k in per])), float(np.nanmax([per[k][g] for k in per])))
            for g in groups}


def matched_rows(run, truth, labels, cosine_frame, age_frame, *, r, slice_ids, cfg=None) -> dict:
    """The rows of the matched reading on one realisation (decide.matched_sets, rule v2). run: the `full` run's
    scores (event_id, split, cold_start, src_id, dst_id); cosine_frame and age_frame: the stored text_cosine and
    dst_age frames (event_id, score), whose scores are minus the SPECTER2 cosine and minus dst_age's own age, so the
    matching variables are minus their scores (a negative age stays as it is). Natural rows: the scored test rows of
    the primary view with retraction-labelled rows dropped (report_s45.group_view), the same for every level. Returns
    {"nat": {ids, cos, age}, "levels": {level: {plant_ids, plant_cos, plant_age, clusters, sets, reason}}}; clusters
    are "<r>:<cartel_id>", one per planted row."""
    from citecurv.eval.learner.decide import matched_sets
    from citecurv.eval.learner.train import LEVELS
    from citecurv.eval.report_s45 import group_view, in_slice_mask

    ids_all = run["event_id"].to_numpy(dtype=np.int64)
    part = ids_all[(run["split"].to_numpy() == "test") & ~run["cold_start"].to_numpy(dtype=bool)]
    ins = in_slice_mask(run[["event_id", "src_id", "dst_id"]], slice_ids)
    dummy = pd.DataFrame({"event_id": ids_all, "score": 0.0})
    cos = -cosine_frame.set_index(cosine_frame["event_id"].to_numpy(dtype=np.int64))["score"].astype(float)
    age = -age_frame.set_index(age_frame["event_id"].to_numpy(dtype=np.int64))["score"].astype(float)
    cart = truth.set_index(truth["event_id"].to_numpy(dtype=np.int64))["cartel_id"]
    out, nat = {"levels": {}}, None
    for level in LEVELS:
        v = group_view(dummy, truth, labels, f"age_matched/{level}", part_rows=part, in_slice=ins)
        vid = v["event_id"].to_numpy(dtype=np.int64)
        y = v["y"].to_numpy(dtype=np.int64) == 1
        if nat is None:
            nid = vid[~y]
            nat = {"ids": nid, "cos": cos.reindex(nid).to_numpy(dtype=float),
                   "age": age.reindex(nid).to_numpy(dtype=float)}
        elif not np.array_equal(np.sort(vid[~y]), np.sort(nat["ids"])):
            raise ValueError(f"matched_rows: the natural rows of inj{r} differ between levels")
        pid = vid[y]
        pc, pa = cos.reindex(pid).to_numpy(dtype=float), age.reindex(pid).to_numpy(dtype=float)
        sets, reason = matched_sets(nat["cos"], nat["age"], pc, pa, cfg, nat_ids=nat["ids"])
        out["levels"][level] = {"plant_ids": pid, "plant_cos": pc, "plant_age": pa, "sets": sets, "reason": reason,
                                "clusters": np.array([f"{r}:{c}" for c in cart.reindex(pid).to_numpy()], dtype=object)}
    out["nat"] = nat
    return out


def matched_scores(frame, ids) -> np.ndarray:
    """A method's scores (the scores.parquet layout's `total`) on the given event ids, NaN where it has none."""
    s = frame.set_index(frame["event_id"].to_numpy(dtype=np.int64))["total"].astype(float)
    return s.reindex(np.asarray(ids, dtype=np.int64)).to_numpy(dtype=float)
