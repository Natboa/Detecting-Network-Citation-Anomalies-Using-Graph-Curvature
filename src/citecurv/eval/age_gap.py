"""D3.0 age-gap diagnostic (2026-11-30, Maor's "Measure on Colab first"): why an age-matched group's dst_age control
lands outside G24's band [0.40, 0.60]. Read-only: it plants nothing and writes nothing.

Per age-matched group, five AUROCs of the dst_age control, all with its validation sign (the planted_checks
direction; +1 means a younger cited work scores higher):

- official: planted_checks' primary-view number (scored planted rows vs scored natural test citations of slice
  works, retraction-labelled rows dropped, NaN last). The tests pin it to planted_checks.
- all_rows: the same without the cold filter.
- no_selfwarm: the cold filter, but a planted row counts as scored only when its cited work has >= k NATURAL
  earlier citations, so the ring's own citations cannot warm a young recipient up.
- drift: publication-date cited ages of the draw's reference (natural citations of slice works made in the ref_days
  before each cartel's window, inject_cartel's age_ref_days) vs the natural primary-view test citations.
- construction: publication-date ages of the planted citations vs that reference.

The reference is pooled over the group's cartels (at most ref_sample ages each); inject_cartel draws per field when
the field has 30 events, so the pooled reference approximates the per-field draw. Medians, counts and the share of
young rows (cited age < young_days) that pass the filter, planted vs natural, come with each group.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def natural_prior_counts(events: pd.DataFrame, is_planted) -> np.ndarray:
    """Per row (input order): natural rows (not is_planted) citing the same work with a strictly earlier t."""
    dst = pd.factorize(events["dst_id"])[0].astype(np.int64)
    t = events["t"].to_numpy(dtype=np.int64)
    t = t - t.min() + 1
    big = int(t.max()) + 2
    key = dst * big + t
    nat = np.sort(key[~np.asarray(is_planted, dtype=bool)])
    return (np.searchsorted(nat, key, "left") - np.searchsorted(nat, dst * big, "left")).astype(np.int64)


def _auroc(score, pos, neg):
    from citecurv.eval.inject_run import _auroc_nan_last

    m = pos | neg
    return _auroc_nan_last(score[m], pos[m].astype(np.int64))


def _auroc_values(pos_scores, neg_scores):
    from citecurv.eval.inject_run import _auroc_nan_last

    if not len(pos_scores) or not len(neg_scores):
        return None
    s = np.concatenate([pos_scores, neg_scores]).astype(float)
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))]).astype(np.int64)
    return _auroc_nan_last(s, y)


def _median(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def age_gap_diagnostic(planted, works, event_labels, *, context, cutoff: int, val_frac: float = 0.10, k: int = 3,
                       ref_days: int = 365, young_days: int = 60, ref_sample: int = 20000, seed: int = 0) -> dict:
    """The module docstring's five AUROCs per age-matched group of a PlantedStream (inject_run.plant_groups or
    load_planted). works: the slice works; event_labels: event_id, label (retraction labels); context: the cited
    works' reference rows (pipeline.build_context), as planted_checks takes them."""
    from citecurv.data.cited import prior_citation_counts
    from citecurv.eval.inject import _pub_days
    from citecurv.eval.report_s43 import _directed
    from citecurv.eval.split import split_events

    ev = planted.events.reset_index(drop=True)
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    t = ev["t"].to_numpy(dtype=np.int64)
    is_planted = np.isin(ids, planted.truth["event_id"].to_numpy())
    cold = prior_citation_counts(ev) < int(k)
    cold_nat = natural_prior_counts(ev, is_planted) < int(k)
    split = split_events(ev, int(cutoff), val_frac=val_frac).to_numpy()
    y_ret = event_labels.set_index("event_id")["label"].reindex(ids).fillna(0).to_numpy(dtype=np.int64)

    # dst_age exactly as controls.counting_controls, then its validation sign as planted_checks applies it
    citers = [ev[["src_id", "t"]].rename(columns={"src_id": "w"})]
    if context is not None and len(context):
        citers.append(context[["src_id", "t"]].rename(columns={"src_id": "w"}))
    first_seen = pd.concat(citers).groupby("w")["t"].min()
    score = -(t - ev["dst_id"].map(first_seen).to_numpy(dtype=float))
    val = (split == "val") & ~cold & ~is_planted
    sc = pd.Series(score, index=ids)
    directed, sign = _directed(sc, sc.reindex(ids[val]), y_ret[val])
    dscore = directed.reindex(ids).to_numpy(dtype=float)

    slice_ids = set(works["work_id"].astype(str))
    pub = pd.Series(_pub_days(works).to_numpy(), index=works["work_id"].astype(str).to_numpy())
    pub = pub[~pub.index.duplicated()]
    dst = ev["dst_id"].astype(str)
    in_slice = dst.isin(slice_ids).to_numpy()
    page = t - pub.reindex(dst).to_numpy(dtype=float)  # publication-date age, the draw's own definition

    neg_all = (split == "test") & ~is_planted & (y_ret == 0) & in_slice
    neg_scored = neg_all & ~cold
    ref_pool = ~is_planted & in_slice & np.isfinite(page) & (page > 0)  # plant_groups draws from the natural stream
    young = np.isfinite(page) & (page < young_days)
    rng = np.random.default_rng(seed)

    truth_group = planted.truth.set_index("event_id")["group"]
    out = {}
    for g in sorted(planted.truth["group"].unique()):
        if not str(g).startswith("age_matched"):
            continue
        pos_all = np.isin(ids, truth_group.index[truth_group == g].to_numpy())
        pos_scored = pos_all & ~cold
        pos_noself = pos_all & ~cold_nat
        starts = planted.cartels.loc[planted.cartels["group"] == g, "t_window_start"].drop_duplicates()
        ref = []
        for w0 in starts.to_numpy(dtype=np.int64):
            a = page[ref_pool & (t >= w0 - int(ref_days)) & (t < w0)]
            if len(a) > ref_sample:
                a = rng.choice(a, size=ref_sample, replace=False)
            ref.append(a)
        ref = np.concatenate(ref) if ref else np.array([], dtype=float)
        nat_ages = page[neg_all & np.isfinite(page)]
        pl_ages = page[pos_all & np.isfinite(page)]
        yp, yn = (pos_all & young).sum(), (neg_all & young).sum()
        out[g] = {
            "n_planted": int(pos_all.sum()), "n_scored": int(pos_scored.sum()),
            "n_scored_natural_prior": int(pos_noself.sum()), "n_reference": int(len(ref)),
            "auroc_official": _auroc(dscore, pos_scored, neg_scored),
            "auroc_all_rows": _auroc(dscore, pos_all, neg_all),
            "auroc_no_selfwarm": _auroc(dscore, pos_noself, neg_scored),
            "auroc_drift": _auroc_values(sign * -ref, sign * -nat_ages),
            "auroc_construction": _auroc_values(sign * -pl_ages, sign * -ref),
            "median_age_reference": _median(ref), "median_age_planted": _median(pl_ages),
            "median_age_natural": _median(nat_ages),
            "median_age_planted_scored": _median(page[pos_scored]),
            "median_age_natural_scored": _median(page[neg_scored]),
            "young_scored_share_planted": float((pos_scored & young).sum() / yp) if yp else None,
            "young_scored_share_natural": float((neg_scored & young).sum() / yn) if yn else None,
        }
    return {"direction": int(sign), "k": int(k), "ref_days": int(ref_days), "young_days": int(young_days),
            "groups": out}
