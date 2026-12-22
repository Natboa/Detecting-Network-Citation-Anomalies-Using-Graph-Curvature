"""Planted cartels on the real stream (plan docs/superpowers/plans/2026-11-29-s44-s45-baselines-and-cartels.md,
Tasks 3 and 6; ledger rows G17 to G26).

One realisation r is one stream holding six disjoint groups, {plain, age_matched} x {blatant, moderate, subtle},
planted with eval.inject.inject_cartel after the cutoff:

- windows are scaled to the test period (G21): window_days = round(f x L), f = 0.25 / 0.5 / 1.0, L = last
  publication day of the node works minus (cutoff + 1); size, density and reciprocity keep inject.OBVIOUSNESS;
- age-matched groups draw cited ages from the natural citations of the 365 days before each window whose cited work
  is a slice work (G24); recipients are slice works that are DyGLib nodes;
- a group with fewer than `min_scored` scored planted citations (not cold at k = 3) gets 10 more cartels at a time,
  up to `max_cartels` (G25); a group still short is marked in meta["short"];
- members are nodes, not labelled, not members of any earlier group or realisation (exclude_ids); every planted
  endpoint is asserted to be a node;
- planted rows are renumbered from max(natural ids, context ids) + 1 + r * 10**7 in (group, t, src_id, dst_id)
  order, so they collide with no event, no context row of pipeline.build_context and no other realisation;
  cartel ids are r * 10000 + k * 100 + 10 * j + c (k group, j batch, c local index).

The truth (truth, cartels, members) is outcome data: it never reaches a scorer, a calibration or a sign rule.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from citecurv.eval.inject import OBVIOUSNESS, _pub_days, inject_cartel

GROUPS = tuple((kind, level) for kind in ("plain", "age_matched") for level in ("blatant", "moderate", "subtle"))
WINDOW_FRACTIONS = {"blatant": 0.25, "moderate": 0.5, "subtle": 1.0}
EVENT_COLUMNS = ["event_id", "src_id", "dst_id", "t"]
ID_STRIDE = 10**7


def group_name(kind: str, level: str) -> str:
    return f"{kind}/{level}"


@dataclass
class PlantedStream:
    events: pd.DataFrame                 # natural plus planted rows, (t, event_id) order, EVENT_COLUMNS
    truth: pd.DataFrame                  # event_id, group, cartel_id: exactly the planted rows
    cartels: pd.DataFrame                # one row per member: inject's columns plus group, batch, cartel stats
    members: frozenset = field(default_factory=frozenset)
    meta: dict = field(default_factory=dict)


def _natural(events) -> pd.DataFrame:
    ev = events[EVENT_COLUMNS].copy()
    ev = ev.astype({"event_id": np.int64, "t": np.int64})
    return ev.sort_values(["t", "event_id"], kind="stable").reset_index(drop=True)


def _n_scored(events: pd.DataFrame, ids, k: int) -> int:
    from citecurv.data.cited import prior_citation_counts

    cold = prior_citation_counts(events) < int(k)
    return int((~cold[events["event_id"].isin(set(ids)).to_numpy()]).sum())


def plant_groups(events, works, cutoff: int, r: int, *, node_ids, exclude_ids, context_max_id: int,
                 n_cartels: int = 10, min_scored: int = 40, max_cartels: int = 50, k: int = 3,
                 groups=GROUPS, period=None, diag=None) -> PlantedStream:
    """Plant the six groups of realisation r (module docstring). events: the natural stream (EVENT_COLUMNS);
    works: the slice works (work_id, pub_date, field or concepts, is_retracted_oa); node_ids: the DyGLib nodes;
    exclude_ids: papers never to be members (labelled papers, earlier realisations' members); context_max_id:
    the largest context-row id of pipeline.build_context. Raises ValueError when a cartel cannot be placed.

    period=None plants after the cutoff (above). period=(t_lo, t_hi) (plan 2026-12-15 idea 1, Task 1: learning
    streams planted in the validation period) plants inside [t_lo, t_hi]: inject_cartel gets t_min = t_lo and a
    works frame cut at t_hi as the member pool and as the recipient pool, so every paper that makes a planted
    citation is published in [t_lo, t_hi]; the windows are WINDOW_FRACTIONS x (t_hi - t_lo); meta gains "period".
    inject.py was unchanged by `period`; it changed once afterwards (amendment approved by Maor on 2026-12-22 after
    K1's stop): an age-matched field whose recipient pool is too small is skipped instead of raising, which leaves
    every planting the old injector completed unchanged.

    diag: an optional list that receives inject_cartel's per-cartel diagnostics of the age-matched groups, each with
    its group, batch and final cartel_id (ring_report reads them). It changes nothing in the planting."""
    nat = _natural(events)
    nodes = {str(w) for w in node_ids}
    wk = works[works["work_id"].astype(str).isin(nodes)].reset_index(drop=True)
    if period is not None:
        t_lo, t_hi = int(period[0]), int(period[1])
        if not t_lo < t_hi:
            raise ValueError(f"period {period}: t_lo must lie before t_hi")
        wk = wk[(_pub_days(wk) <= t_hi).to_numpy()].reset_index(drop=True)
        if not len(wk):
            raise ValueError(f"period {period}: no node work is published by {t_hi}")
    pub = pd.Series(_pub_days(wk).to_numpy(), index=wk["work_id"].astype(str).to_numpy())
    t_last = int(np.nanmax(pub.to_numpy()))
    if period is None:
        t_min = int(cutoff) + 1
        L = t_last - t_min
        if L <= 0:
            raise ValueError(f"no publication day after the cutoff {cutoff} among the node works")
    else:
        t_min, L = t_lo, t_hi - t_lo
    window_days = {lv: int(round(f * L)) for lv, f in WINDOW_FRACTIONS.items()}
    slice_ids = set(works.loc[works["work_id"].astype(str).isin(nodes), "work_id"].astype(str))  # uncut by period
    excl = {str(w) for w in (exclude_ids or ())}
    planted_parts, cartel_parts = [], []
    meta_scored, meta_cartels, short = {}, {}, []
    running = nat  # natural plus every group planted so far: cold flags count planted citations too
    n_prev = 0  # planted rows of earlier groups in `running`, under temporary ids -1, -2, ...
    for kk, (kind, level) in enumerate(groups):
        g = group_name(kind, level)
        preset = {key: v for key, v in OBVIOUSNESS[level].items() if key != "window_days"}
        aged = kind == "age_matched"
        g_rows, n_done, j = [], 0, 0
        while True:
            call_diag = [] if diag is not None else None
            res = inject_cartel(nat, wk, n_cartels, seed=int(r) * 100 + kk + 10 * j, t_min=t_min,
                                window_days=window_days[level], exclude_ids=excl, age_matched=aged,
                                recipient_pool=wk if aged else None, age_ref_days=365 if aged else None,
                                age_dst_ids=slice_ids if aged else None, diag=call_diag, **preset)
            for d in call_diag or ():
                diag.append({**d, "group": g, "batch": int(j),
                             "cartel_id": int(r) * 10000 + kk * 100 + 10 * j + int(d["cartel"])})
            new = res.events[res.events["event_id"].isin(res.truth_event_ids)][EVENT_COLUMNS].copy()
            c = res.cartels.copy()
            c["cartel_id"] = int(r) * 10000 + kk * 100 + 10 * j + c["cartel_id"].astype(np.int64)
            c["group"], c["batch"] = g, j
            owner = c.set_index("work_id")["cartel_id"]
            new["cartel_id"] = owner.reindex(new["src_id"].astype(str)).to_numpy()
            new["group"] = g
            excl |= set(c["work_id"].astype(str))
            g_rows.append(new)
            cartel_parts.append(c)
            n_done += n_cartels
            rows = pd.concat(g_rows, ignore_index=True)
            # cold flags on the stream with this group's rows (later groups cite other members only)
            tmp_ids = -1 - n_prev - np.arange(len(rows), dtype=np.int64)
            probe = pd.concat([running, rows[EVENT_COLUMNS].assign(event_id=tmp_ids)], ignore_index=True)
            scored = _n_scored(probe, set(tmp_ids.tolist()), k)
            if scored >= min_scored or n_done + n_cartels > max_cartels:
                break
            j += 1
        if scored < min_scored:
            short.append(g)
        meta_scored[g], meta_cartels[g] = int(scored), int(n_done)
        planted_parts.append(rows)
        running = probe
        n_prev += len(rows)
    planted = pd.concat(planted_parts, ignore_index=True)
    order = {group_name(*gk): i for i, gk in enumerate(groups)}
    planted["_g"] = planted["group"].map(order)
    planted = planted.sort_values(["_g", "t", "src_id", "dst_id"], kind="stable").reset_index(drop=True)
    base = max(int(nat["event_id"].max()), int(context_max_id)) + 1 + int(r) * ID_STRIDE
    planted["event_id"] = base + np.arange(len(planted), dtype=np.int64)
    if planted.duplicated(["src_id", "dst_id"]).any():
        raise AssertionError("a planted (src, dst) pair repeats")
    if not (set(planted["src_id"].astype(str)) | set(planted["dst_id"].astype(str))) <= nodes:
        raise AssertionError("a planted endpoint is not a DyGLib node")
    if planted["cartel_id"].isna().any():
        raise AssertionError("a planted row's citing paper is not a member of any cartel")
    cartels = pd.concat(cartel_parts, ignore_index=True)
    if cartels["work_id"].duplicated().any():
        raise AssertionError("a work is a member of two cartels")
    cartels["effective_window_days"] = np.minimum(cartels["t_window_end"], t_last) - cartels["t_window_start"]
    member_day = pub.reindex(cartels["work_id"].astype(str)).to_numpy()
    cartels["n_member_days"] = (pd.Series(member_day).groupby(cartels["cartel_id"].to_numpy()).transform("nunique")
                                .to_numpy(dtype=np.int64))
    per_cartel = planted.groupby("cartel_id").size()
    cartels["n_events"] = per_cartel.reindex(cartels["cartel_id"]).fillna(0).to_numpy(dtype=np.int64)
    truth = planted[["event_id", "group", "cartel_id"]].astype({"cartel_id": np.int64}).reset_index(drop=True)
    all_events = pd.concat([nat, planted[EVENT_COLUMNS]], ignore_index=True)
    all_events = all_events.sort_values(["t", "event_id"], kind="stable").reset_index(drop=True)
    meta = {"r": int(r), "cutoff": int(cutoff), "L": int(L), "t_last": int(t_last),
            "window_days": {lv: int(v) for lv, v in window_days.items()}, "n_cartels": meta_cartels,
            "n_planted": {g: int(n) for g, n in planted.groupby("group").size().items()}, "n_scored": meta_scored,
            "short": sorted(short), "t_end": int(all_events["t"].max()), "id_base": int(base), "k": int(k),
            "min_scored": int(min_scored), "max_cartels": int(max_cartels), "batch_cartels": int(n_cartels)}
    if period is not None:
        meta["period"] = [t_lo, t_hi]
    return PlantedStream(events=all_events, truth=truth, cartels=cartels.reset_index(drop=True),
                         members=frozenset(cartels["work_id"].astype(str)), meta=meta)


# ----------------------------------------------------------------------------- ring report (K1, report only)

RING_COLUMNS = ("group", "batch", "cartel_id", "field", "field_papers", "n_members", "n_recipients", "n_events",
                "share_rec_before_first_donor", "median_cited_age", "pool_at_pick", "median_drawn_age",
                "n_skipped_short")
DIAG_ONLY = ("pool_at_pick", "median_drawn_age", "n_skipped_short")  # need plant_groups(diag=...): not stored


def ring_report(cartels, planted_rows, truth, works, diag=None) -> pd.DataFrame:
    """One row per cartel (RING_COLUMNS), a report with no gate (amendment of 2026-12-22, Maor's three additions).
    field_papers: the works of the ring's field in `works` (the caller passes the slice's node works); n_events: its
    planted rows (truth); share_rec_before_first_donor: its recipients published before its earliest donor;
    median_cited_age: days from each planted row's cited paper to the row. The DIAG_ONLY columns come from
    plant_groups' diag and are NaN without it (the stored test streams)."""
    from citecurv.eval.inject import _first_concept

    w = works.drop_duplicates("work_id")
    wid = w["work_id"].astype(str).to_numpy()
    pub = pd.Series(_pub_days(w).to_numpy(dtype=float), index=wid)
    fld = (w["field"] if "field" in w else w["concepts"].map(_first_concept)).astype(str)
    field_n = fld.value_counts()
    c = cartels.assign(work_id=cartels["work_id"].astype(str))
    c["pub"] = pub.reindex(c["work_id"]).to_numpy()
    n_ev = truth.groupby("cartel_id").size()
    rows = planted_rows.merge(truth[["event_id", "cartel_id"]], on="event_id", how="inner")
    age = (rows["t"].to_numpy(dtype=float) - pub.reindex(rows["dst_id"].astype(str)).to_numpy())
    med_age = pd.Series(age, index=rows.index).groupby(rows["cartel_id"].to_numpy()).median()
    by_id = {int(d["cartel_id"]): d for d in (diag or ())}
    out = []
    for cid, m in c.groupby("cartel_id", sort=True):
        don, rec = m[m["role"] == "donor"], m[m["role"] == "recipient"]
        first = don["pub"].min() if len(don) else np.nan
        d = by_id.get(int(cid))
        out.append({"group": m["group"].iloc[0] if "group" in m else None,
                    "batch": int(m["batch"].iloc[0]) if "batch" in m else -1, "cartel_id": int(cid),
                    "field": str(m["field"].iloc[0]), "field_papers": int(field_n.get(str(m["field"].iloc[0]), 0)),
                    "n_members": len(m), "n_recipients": len(rec), "n_events": int(n_ev.get(cid, 0)),
                    "share_rec_before_first_donor": float((rec["pub"] < first).mean()) if len(rec) else np.nan,
                    "median_cited_age": float(med_age.get(cid, np.nan)),
                    "pool_at_pick": float(d["pool"]) if d else np.nan,
                    "median_drawn_age": float(d["drawn_age_median"]) if d else np.nan,
                    "n_skipped_short": float(len(d["skipped_short"])) if d else np.nan})
    return pd.DataFrame(out, columns=list(RING_COLUMNS))


def ring_comparison(learning: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Per age-matched group, the learning rings beside the test rings (medians and the 10th percentile of the
    sizes; no pass mark). The DIAG_ONLY columns are NaN on the test side: the stored streams cannot give them."""
    out = []
    for side, rep in (("learning", learning), ("test", test)):
        rep = rep[rep["group"].astype(str).str.startswith("age_matched/")]
        for g, x in rep.groupby("group", sort=True):
            out.append({"group": g, "side": side, "n_rings": len(x),
                        "field_papers_median": float(x["field_papers"].median()),
                        "field_papers_q10": float(x["field_papers"].quantile(0.1)),
                        "n_events_median": float(x["n_events"].median()),
                        "n_events_q10": float(x["n_events"].quantile(0.1)),
                        "rings_with_0_events": int((x["n_events"] == 0).sum()),
                        "share_rec_before_first_donor_median": float(x["share_rec_before_first_donor"].median()),
                        "median_cited_age_median": float(x["median_cited_age"].median()),
                        "median_drawn_age_median": float(x["median_drawn_age"].median()),
                        "pool_at_pick_median": float(x["pool_at_pick"].median()),
                        "pool_at_pick_min": float(x["pool_at_pick"].min()),
                        "skipped_short_total": float(x["n_skipped_short"].sum(min_count=1))})
    return pd.DataFrame(out)


def skipped_summary(diag) -> dict:
    """{group: {batch: fields skipped for a short recipient pool}} of plant_groups' diag."""
    out: dict = {}
    for d in diag:
        per = out.setdefault(d["group"], {})
        per[str(d["batch"])] = per.get(str(d["batch"]), 0) + len(d["skipped_short"])
    return out


# ----------------------------------------------------------------------------- checks before the GPU step (D3.0)


def _ks(a, b):
    a, b = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    if not len(a) or not len(b):
        return None
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a)
                                - np.searchsorted(b, grid, "right") / len(b))))


def _auroc_nan_last(score: np.ndarray, y: np.ndarray):
    from citecurv.eval.metrics import ranking_metrics

    if y.sum() == 0 or y.sum() == len(y):
        return None
    fin = np.isfinite(score)
    v = np.where(fin, score, (np.nanmin(score[fin]) - 1.0) if fin.any() else 0.0)
    return float(ranking_metrics(v, y)["auroc"])


def clustered_auroc(score: np.ndarray, pos: np.ndarray, neg: np.ndarray, clusters, *, n_boot: int = 2000,
                    seed: int = 0) -> tuple:
    """AUROC of the pos rows against the neg rows (NaN last, ties 0.5) and its cartel-clustered bootstrap SE (G28).
    clusters: one label per pos row, in row order (the planted row's cartel). With a negative set this large each
    positive's share of lower-scored negatives is its contribution, so whole clusters are resampled with the
    negatives held fixed. Returns (auroc, se); se is None with fewer than 2 clusters."""
    m = np.asarray(pos, dtype=bool) | np.asarray(neg, dtype=bool)
    s = np.asarray(score, dtype=float)[m]
    fin = np.isfinite(s)
    v = np.where(fin, s, (np.min(s[fin]) - 1.0) if fin.any() else 0.0)
    p = np.asarray(pos, dtype=bool)[m]
    nv = np.sort(v[~p])
    if not len(nv) or not p.any():
        return None, None
    pv = v[p]
    lo, hi = np.searchsorted(nv, pv, "left"), np.searchsorted(nv, pv, "right")
    u = (lo + 0.5 * (hi - lo)) / len(nv)
    auroc = float(u.mean())
    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
    if len(labels) < 2:
        return auroc, None
    sums, counts = np.bincount(inv, weights=u), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(labels), size=(int(n_boot), len(labels)))
    boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return auroc, float(boots.std(ddof=1))


def planted_checks(planted: PlantedStream, works, event_labels, *, context, coupling, cited_dates=None,
                   cutoff: int, k: int = 3, val_frac: float = 0.10, age_band=(0.40, 0.60),
                   age_backstop=(0.30, 0.70)) -> dict:
    """Per group, before any GPU step (plan D3.0): counts, the AUROC of every counting control (validation sign
    from the retraction labels, NaN last) on the primary view (natural test citations of slice works) and on the
    all-negatives view, the KS distance of planted vs primary-view cited ages, and the age diagnostics of G24.
    Rows: scored test rows (not cold at k); retraction-labelled rows are dropped from the negatives."""
    from citecurv.data.cited import prior_citation_counts
    from citecurv.eval.controls import counting_controls
    from citecurv.eval.report_s43 import _directed
    from citecurv.eval.split import split_events

    ev = planted.events.reset_index(drop=True)
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    cold = prior_citation_counts(ev) < int(k)
    split = split_events(ev, int(cutoff), val_frac=val_frac).to_numpy()
    lab = event_labels.set_index("event_id")["label"]
    y_ret = lab.reindex(ids).fillna(0).to_numpy(dtype=np.int64)
    is_planted = np.isin(ids, planted.truth["event_id"].to_numpy())
    slice_ids = set(works["work_id"].astype(str))
    pub = pd.Series(_pub_days(works).to_numpy(), index=works["work_id"].astype(str).to_numpy())
    pub = pub[~pub.index.duplicated()]
    in_slice = ev["dst_id"].astype(str).isin(slice_ids).to_numpy()
    age = ev["t"].to_numpy(dtype=float) - pub.reindex(ev["dst_id"].astype(str)).to_numpy(dtype=float)
    ctl = counting_controls(ev, context, coupling)
    val = (split == "val") & ~cold & ~is_planted
    directed, directions = {}, {}
    for name, frame in ctl.items():
        sc = pd.Series(frame["score"].to_numpy(dtype=float), index=frame["event_id"].to_numpy(dtype=np.int64))
        d, sign = _directed(sc, sc.reindex(ids[val]), y_ret[val])
        directed[name] = d.reindex(ids).to_numpy(dtype=float)
        directions[name] = int(sign)
    neg_all = (split == "test") & ~cold & ~is_planted & (y_ret == 0)
    neg_primary = neg_all & in_slice
    cartel_of = planted.truth.set_index(planted.truth["event_id"].to_numpy(dtype=np.int64))["cartel_id"]
    out = {}
    cutoff_t = int(cutoff)
    for g in sorted(planted.truth["group"].unique()):
        g_ids = planted.truth.loc[planted.truth["group"] == g, "event_id"].to_numpy()
        pos = np.isin(ids, g_ids) & ~cold
        row = {"n_planted": int(len(g_ids)), "n_scored": int(pos.sum()),
               "n_cartels": int(planted.cartels.loc[planted.cartels["group"] == g, "cartel_id"].nunique()),
               "short": g in planted.meta.get("short", [])}
        cg = planted.cartels[planted.cartels["group"] == g]
        row["cartels_with_0_events"] = int((cg.groupby("cartel_id")["n_events"].first() == 0).sum())
        for view, neg in (("primary", neg_primary), ("all", neg_all)):
            m = pos | neg
            row[f"controls_{view}"] = {n: _auroc_nan_last(directed[n][m], pos[m].astype(np.int64)) for n in directed}
        row["dst_age_auroc_primary"] = row["controls_primary"]["dst_age"]
        row["ks_age_primary"] = _ks(age[pos & np.isfinite(age)], age[neg_primary & np.isfinite(age)])
        if g.startswith("age_matched"):
            # G28: the gate reads the point with its cartel-clustered SE (the planted rows of one cartel move together)
            row["dst_age_se_primary"] = None
            if row["dst_age_auroc_primary"] is not None:
                cl = cartel_of.reindex(ids[pos]).to_numpy()
                row["dst_age_se_primary"] = clustered_auroc(directed["dst_age"], pos, neg_primary, cl)[1]
            rec = cg[cg["role"] == "recipient"]["work_id"].astype(str)
            dates = works.set_index(works["work_id"].astype(str))["pub_date"].astype(str)
            dates = dates[~dates.index.duplicated()]
            row["share_recipients_dated_jan1"] = (float(dates.reindex(rec).str.endswith("-01-01").mean())
                                                  if len(rec) else None)
            if cited_dates is not None:
                allpub = pd.concat([pub, pd.Series(_pub_days(cited_dates).to_numpy(),
                                                   index=cited_dates["work_id"].astype(str).to_numpy())])
                allpub = allpub[~allpub.index.duplicated()]
                before = (ev["t"].to_numpy() <= cutoff_t) & (ev["t"].to_numpy() > cutoff_t - 365) & ~is_planted
                a_all = (ev["t"].to_numpy(dtype=float)
                         - allpub.reindex(ev["dst_id"].astype(str)).to_numpy(dtype=float))[before]
                a_all = a_all[np.isfinite(a_all) & (a_all > 0)]
                cap = float(ev.loc[pos, "t"].mean()) - float(np.nanmin(pub.to_numpy())) if pos.any() else np.nan
                row["share_of_draws_above_cap"] = float((a_all > cap).mean()) if len(a_all) and np.isfinite(cap) \
                    else None
            else:
                row["share_of_draws_above_cap"] = None
        out[g] = row
    return {"groups": out, "age_band": tuple(age_band), "age_backstop": tuple(age_backstop), "directions": directions,
            "rows": "scored test rows (not cold at k); retraction-labelled rows dropped from the negatives"}


def learning_checks(planted: PlantedStream, works, *, context, coupling, t_lo: int, t_hi: int, k: int = 3,
                    age_band=(0.40, 0.60), age_backstop=(0.30, 0.70)) -> dict:
    """Per group of a stream planted inside [t_lo, t_hi] (plan 2026-12-15 idea 1, Task 1, ruling R14): n_planted,
    n_scored, n_cartels, cartels_with_0_events, and the AUROC of minus the cited age (counting_controls' dst_age,
    in its own fixed direction: no sign is fitted, no label is read) of the scored planted rows against the natural
    scored rows of the period whose cited work is a slice work (the primary view), with its cartel-clustered SE.
    The keys are exactly those stop_reasons and split_reasons read, so the age gate of G24 and G28 applies as is."""
    from citecurv.data.cited import prior_citation_counts
    from citecurv.eval.controls import counting_controls

    ev = planted.events.reset_index(drop=True)
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    t = ev["t"].to_numpy(dtype=np.int64)
    cold = np.asarray(prior_citation_counts(ev) < int(k))
    is_planted = np.isin(ids, planted.truth["event_id"].to_numpy())
    in_slice = ev["dst_id"].astype(str).isin(set(works["work_id"].astype(str))).to_numpy()
    age_score = (counting_controls(ev, context, coupling)["dst_age"].set_index("event_id")["score"]
                 .reindex(ids).to_numpy(dtype=float))  # = -1 x cited age
    neg = ~is_planted & ~cold & in_slice & (t >= int(t_lo)) & (t <= int(t_hi))
    cartel_of = planted.truth.set_index(planted.truth["event_id"].to_numpy(dtype=np.int64))["cartel_id"]
    out = {}
    for g in sorted(planted.truth["group"].unique()):
        g_ids = planted.truth.loc[planted.truth["group"] == g, "event_id"].to_numpy()
        pos = np.isin(ids, g_ids) & ~cold
        cg = planted.cartels[planted.cartels["group"] == g]
        row = {"n_planted": int(len(g_ids)), "n_scored": int(pos.sum()), "n_cartels": int(cg["cartel_id"].nunique()),
               "cartels_with_0_events": int((cg.groupby("cartel_id")["n_events"].first() == 0).sum()),
               "short": g in planted.meta.get("short", [])}
        m = pos | neg
        row["dst_age_auroc_primary"] = _auroc_nan_last(age_score[m], pos[m].astype(np.int64))
        row["dst_age_se_primary"] = None
        if row["dst_age_auroc_primary"] is not None:
            row["dst_age_se_primary"] = clustered_auroc(age_score, pos, neg, cartel_of.reindex(ids[pos]).to_numpy())[1]
        out[g] = row
    return {"groups": out, "age_band": tuple(age_band), "age_backstop": tuple(age_backstop),
            "direction": "-1 x cited age (fixed)", "period": [int(t_lo), int(t_hi)],
            "rows": "scored rows of the period (not cold at k); no label read"}


def stop_reasons(checks: dict) -> list[str]:
    """Reasons D3.0 stops for Maor: a cartel that planted 0 events; an age-matched group whose dst_age AUROC on the
    primary view lies outside the band (G24). A group short of scored rows after its top-ups is marked, not stopped."""
    lo, hi = checks.get("age_band", (0.40, 0.60))
    out = []
    for g, row in sorted(checks["groups"].items()):
        if row.get("cartels_with_0_events", 0):
            out.append(f"{g}: {row['cartels_with_0_events']} cartels with 0 events")
        a = row.get("dst_age_auroc_primary")
        if g.startswith("age_matched") and a is not None and not lo <= a <= hi:
            out.append(f"{g}: dst_age AUROC {a:.3f} on the primary view, outside [{lo:.2f}, {hi:.2f}]")
    return out


def split_reasons(checks: dict) -> tuple[list[str], list[str]]:
    """Which of stop_reasons(checks) still stop D3.0 and which are only noted.
    G27 (Maor, 2026-11-30): a cartel that planted 0 events is noted (it plants nothing).
    G28 (Maor, 2026-11-30, "Yes, do that" to the Fable 5.2 review; replaces G27's age clause): an age-matched group
    whose dst_age AUROC lies outside the band is noted when the point stays inside the backstop and its interval,
    point +- 2 cartel-clustered SE (planted_checks' dst_age_se_primary), still overlaps the band; it stops when the
    interval lies wholly outside the band, the point is past the backstop, or no SE exists. Returns (stops, notes);
    each reason of stop_reasons(checks) begins exactly one entry of the two lists."""
    lo, hi = checks.get("age_band", (0.40, 0.60))
    blo, bhi = checks.get("age_backstop", (0.30, 0.70))
    stops, notes = [], []
    for reason in stop_reasons(checks):
        g = reason.split(":", 1)[0]
        if reason.endswith("cartels with 0 events"):
            notes.append(f"{reason} (noted, G27: an empty cartel plants nothing)")
            continue
        row = checks["groups"][g]
        a, se = row.get("dst_age_auroc_primary"), row.get("dst_age_se_primary")
        if se is None or not blo <= a <= bhi:
            stops.append(reason)
            continue
        low, high = a - 2.0 * se, a + 2.0 * se
        if high < lo or low > hi:
            stops.append(f"{reason}; interval [{low:.3f}, {high:.3f}] lies outside the band")
        else:
            notes.append(f"{reason}; interval [{low:.3f}, {high:.3f}] overlaps the band (noted, G28)")
    return stops, notes


# ----------------------------------------------------------------------------- model cells (Task 6)


INJECTED_CELLS = ("full", "no_curvature", "full_learned", "full_cold2", "no_curvature_cold2")
COMPONENT_COLUMNS = ("s_embed", "s_geom", "s_temp", "s_curvdyn", "cold_start", "total_cold")


def host_key(host) -> str:
    """First 8 hex digits of the sha256 of a host fingerprint (the notebook's host_fingerprint() dict)."""
    return hashlib.sha256(json.dumps(host, sort_keys=True, default=str).encode()).hexdigest()[:8]


def _move_other_host_runs(runs_dir: Path, cells, host) -> list[str]:
    """Rename every cell folder whose stored host differs from `host` to <name>.otherhost.<n> (kept, not deleted),
    so run_matrix's resume never mixes a run of another host into this session's comparison."""
    moved = []
    for cell in cells:
        d = runs_dir / f"{cell}_0"
        mp = d / "metrics.json"
        if not mp.exists():
            continue
        try:
            stored = (json.loads(mp.read_text(encoding="utf-8")).get("tags") or {}).get("host")
        except ValueError:
            stored = None
        if stored != host:
            n = 0
            while (runs_dir / f"{cell}_0.otherhost.{n}").exists():
                n += 1
            d.rename(runs_dir / f"{cell}_0.otherhost.{n}")
            moved.append(cell)
    return moved


def _run_cells(events, data, tgn, out_dir: Path, *, cells, context, coupling, cfg, tags):
    from citecurv.eval.ablation import run_matrix

    d = {**{k: v for k, v in data.items() if k != "events"}, "events": events, **tgn}
    _move_other_host_runs(out_dir / "runs", cells, tags.get("host"))
    run_matrix(list(cells), [0], d, out_dir, cfg=cfg, tags=tags, resume=True, context=context, coupling=coupling)
    return out_dir


def run_base_cells(data, tgn, base_root, *, context, coupling, cfg, tags, cells=INJECTED_CELLS) -> Path:
    """The injected cells seed 0 on the NATURAL stream (data["events"]) into base_root/host_<sha8>/runs/, tagged
    group "injection_base", skipped where this host's folder is already complete. These are the base cells
    injected_calibration compares with (plan Design notes, "Calibration across hosts"); S4.3's folders never are."""
    host = tags.get("host")
    out = Path(base_root) / f"host_{host_key(host)}"
    t = {**tags, "group": "injection_base", "level": "base"}
    return _run_cells(data["events"], data, tgn, out, cells=cells, context=context, coupling=coupling, cfg=cfg,
                      tags=t)


def run_injected_cells(planted: PlantedStream, data, tgn, out_dir, *, context, coupling, cells=INJECTED_CELLS,
                       cfg, tags) -> list[str]:
    """The cells seed 0 on the injected stream into out_dir/inj<r>/runs/, with the retraction labels of `data` (the
    planted truth is never an input), tags group "injection", level "inj<r>", injection_seed r. A stored run of
    another host is moved aside and rerun. Raises ValueError when `coupling` does not cover exactly the injected
    stream's event ids (a natural-stream coupling, for one). Returns the run folders."""
    r = int(planted.meta["r"])
    ids = planted.events["event_id"].to_numpy(dtype=np.int64)
    c_ids = coupling["event_id"].to_numpy(dtype=np.int64)
    if len(c_ids) != len(ids) or not np.isin(ids, c_ids).all():
        raise ValueError("coupling does not belong to the injected stream (its event ids differ); compute "
                         "reference_overlap(_canonical_events(planted.events), context=context)")
    t = {**tags, "group": "injection", "level": f"inj{r}", "injection_seed": r}
    out = _run_cells(planted.events, data, tgn, Path(out_dir) / f"inj{r}", cells=cells, context=context,
                     coupling=coupling, cfg=cfg, tags=t)
    return [str(out / "runs" / f"{c}_0") for c in cells]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def injected_calibration(inj_run_dir, base_run_dir, *, boundary_t=None) -> dict:
    """Gate: an injected cell fitted exactly what its base cell fitted (plan Review Focus 1). Compared: weights.json,
    zstats.json, thresholds.json, metrics["learned"], the cold-start fitted parts, and, standing in for the
    s_curvdyn ridge (not a run file), the component columns of scores.parquet on every row with t <= cutoff
    (NaN-aware). Both runs must carry the same host fingerprint.

    boundary_t (plan 2026-12-15 idea 1, Task 2): for a stream planted inside the validation period, a day below the
    run's cutoff (ValueError otherwise). The component columns are then compared on rows with t <= boundary_t, and
    weights.json and the learned head are not compared (they read validation labels on rows the planting changes);
    the value lists them under "not_compared"."""
    from citecurv.pipeline import _cold_fitted, gate

    a, b = Path(inj_run_dir), Path(base_run_dir)
    ma, mb = _read_json(a / "metrics.json"), _read_json(b / "metrics.json")
    cutoff = int(ma["cutoff_t"])
    if boundary_t is not None and not int(boundary_t) < cutoff:
        raise ValueError(f"boundary_t {boundary_t} must lie below the run's cutoff {cutoff}")
    not_compared = [] if boundary_t is None else ["weights.json", "learned"]
    diffs = []
    if (ma.get("tags") or {}).get("host") != (mb.get("tags") or {}).get("host"):
        diffs.append("host")
    for name in ("weights.json", "zstats.json", "thresholds.json"):
        if name not in not_compared and _read_json(a / name) != _read_json(b / name):
            diffs.append(name)
    if "learned" not in not_compared and ma.get("learned") != mb.get("learned"):
        diffs.append("learned")
    if _cold_fitted(ma) != _cold_fitted(mb):
        diffs.append("cold_start_scoring")
    if int(mb["cutoff_t"]) != cutoff:
        diffs.append("cutoff")
    upto = cutoff if boundary_t is None else int(boundary_t)
    sa = pd.read_parquet(a / "scores.parquet")
    sb = pd.read_parquet(b / "scores.parquet")
    pa = sa[sa["t"] <= upto].set_index("event_id").sort_index()
    pb = sb[sb["t"] <= upto].set_index("event_id").sort_index()
    if not pa.index.equals(pb.index):
        diffs.append("pre-cutoff rows")
    else:
        for col in COMPONENT_COLUMNS:
            if (col in pa) != (col in pb):  # a column only one run wrote fails the gate; it is never skipped
                diffs.append(f"{col} (only in the {'injected' if col in pa else 'base'} run)")
            elif col in pa:
                x, y = pa[col].to_numpy(), pb[col].to_numpy()
                same = (x == y) | (pd.isna(x) & pd.isna(y)) if x.dtype != bool else (x == y)
                if not np.asarray(same, dtype=bool).all():
                    diffs.append(col)
    value = {"differs": diffs, "inj": str(a), "base": str(b)}
    if boundary_t is not None:
        value.update(not_compared=not_compared, boundary_t=int(boundary_t))
        return gate(not diffs, value, "an injected cell's train-fitted objects and component values on rows with "
                                      "t <= boundary_t equal its base cell's (one host)")
    return gate(not diffs, value,
                "an injected cell's fitted objects and pre-cutoff component values equal its base cell's (one host)")


# ----------------------------------------------------------------------------- hand-off between Colab steps


FILES = ("truth.parquet", "cartels.parquet", "planted_events.parquet", "members.parquet")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def save_planted(planted: PlantedStream, out_dir) -> dict:
    """Write truth, cartels, planted rows and members as parquet files plus meta.json (the stream's meta and every
    file's sha256); returns {"files": {name: sha256}, "planted_sha256"}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = planted.events[planted.events["event_id"].isin(planted.truth["event_id"])][EVENT_COLUMNS]
    planted.truth.to_parquet(out / "truth.parquet", index=False)
    planted.cartels.to_parquet(out / "cartels.parquet", index=False)
    rows.reset_index(drop=True).to_parquet(out / "planted_events.parquet", index=False)
    pd.DataFrame({"work_id": sorted(planted.members)}).to_parquet(out / "members.parquet", index=False)
    files = {name: _sha(out / name) for name in FILES}
    (out / "meta.json").write_text(json.dumps({"meta": planted.meta, "files": files}, indent=1), encoding="utf-8")
    return {"files": files, "planted_sha256": files["planted_events.parquet"]}


def load_planted(in_dir, natural_events) -> PlantedStream:
    """The PlantedStream saved by save_planted, rebuilt on the natural stream after checking every file's sha256
    against meta.json (ValueError on a mismatch)."""
    d = Path(in_dir)
    info = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    for name, want in info["files"].items():
        if _sha(d / name) != want:
            raise ValueError(f"{d / name}: sha256 differs from meta.json")
    rows = pd.read_parquet(d / "planted_events.parquet")
    events = pd.concat([_natural(natural_events), rows.astype({"event_id": np.int64, "t": np.int64})],
                       ignore_index=True).sort_values(["t", "event_id"], kind="stable").reset_index(drop=True)
    members = frozenset(pd.read_parquet(d / "members.parquet")["work_id"].astype(str))
    return PlantedStream(events=events, truth=pd.read_parquet(d / "truth.parquet"),
                         cartels=pd.read_parquet(d / "cartels.parquet"), members=members, meta=info["meta"])
