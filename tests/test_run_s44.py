"""S4.4 baseline driver, label-blind capped subgraph, PyGOD (citecurv.eval.baselines.run_s44; plan 2026-11-29
S4.4/S4.5, Task 8; Review Focus 5; ledger rows G19, G20, G23, G26).

Every test says in a comment what a broken implementation would do. The XGBoost and PyGOD tests use importorskip:
they skip on the laptop (no xgboost, torch_geometric or pygod) and are must-PASS in Colab step D0.

Fixture: a synthetic stream shaped like the full run (papers of 2015 to 2023, cutoff 2023-03-30), labelled
synthetic. Test rows are t > CUTOFF; val rows the 120 days before it.
"""

import dataclasses
import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from citecurv.data.cited import prior_citation_counts
from citecurv.data.synthetic import generate_citation_stream
from citecurv.eval.baselines import pygod_tier as pg
from citecurv.eval.baselines import run_s44 as R
from citecurv.eval.baselines import tier1_stats as t1
from citecurv.eval.inject import OBVIOUSNESS, inject_cartel
from citecurv.eval.metrics import auroc, average_precision, ranking_metrics

CUTOFF = int((pd.Timestamp("2023-03-30") - pd.Timestamp("1970-01-01")).days)
COLS = ["event_id", "src_id", "dst_id", "t"]
CAP = dict(max_nodes=10_000, pos_cap=200, neg_ratio=4, nbr_quota=3, reserve=250, seed=0)


def _split(ev, cutoff=CUTOFF, val_days=120):
    t = ev["t"].to_numpy()
    part = np.where(t > cutoff, "test", np.where(t > cutoff - val_days, "val", "train"))
    return pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "split": part})


def _scored(ev, cutoff=CUTOFF):
    ok = (ev["t"].to_numpy() > cutoff) & (prior_citation_counts(ev) >= 3)
    return ev["event_id"].to_numpy()[ok]


def _citing(ev):
    return pd.Series(ev["src_id"].astype(str).to_numpy(), index=ev["event_id"].to_numpy())


def _pairs(sub):
    ids = np.asarray(sub.node_ids, dtype=object)
    a, b = ids[sub.edge_index[0]], ids[sub.edge_index[1]]
    return {(x, y) if x < y else (y, x) for x, y in zip(a, b)}


def _degree(sub):
    deg = np.bincount(sub.edge_index[0], minlength=len(sub.node_ids))  # both directions are stored
    return dict(zip(sub.node_ids, deg))


@pytest.fixture(scope="module")
def natural():
    s = generate_citation_stream(n_works=9000, n_fields=3, years=(2015, 2023), refs_mean=8, emb_dim=8, seed=11)
    return s["works"], s["events"][COLS].reset_index(drop=True)


@pytest.fixture(scope="module")
def cartel(natural):
    works, events = natural
    ob = {k: v for k, v in OBVIOUSNESS["blatant"].items() if k != "window_days"}
    inj = inject_cartel(events, works, 1, t_min=CUTOFF + 1, window_days=120, seed=0, **ob)
    ev = inj.events[COLS].reset_index(drop=True)
    truth = set(inj.truth_event_ids.tolist())
    scored = _scored(ev)
    pos = np.array([e for e in scored if e in truth], dtype=np.int64)
    t_end = R.snapshot_time("inj0", CUTOFF, ev)
    return {"ev": ev, "truth": truth, "scored": scored, "pos": pos, "t_end": t_end, "split": _split(ev)}


@pytest.fixture(scope="module")
def small():
    s = generate_citation_stream(n_works=1500, n_fields=3, years=(2015, 2023), refs_mean=8, emb_dim=8, seed=5)
    ev = s["events"][COLS].reset_index(drop=True)
    rng = np.random.default_rng(1)
    labels = pd.DataFrame({"event_id": ev["event_id"], "label": (rng.random(len(ev)) < 0.1).astype(int)})
    return {"works": s["works"], "ev": ev, "split": _split(ev), "labels": labels, "embeddings": s["embeddings"]}


# ----------------------------------------------------------------------------- snapshot time


def test_snapshot_time_follows_the_track(cartel):
    # broken: the injection track also uses the cutoff (a cutoff snapshot holds no planted citation, G19), or an
    # unknown track silently falls back to one of the two
    ev = cartel["ev"]
    assert R.snapshot_time("real", CUTOFF, ev) == CUTOFF
    assert R.snapshot_time("inj2", CUTOFF, ev) == int(ev["t"].max()) > CUTOFF
    with pytest.raises(ValueError):
        R.snapshot_time("injection", CUTOFF, ev)
    with pytest.raises(ValueError):  # an injection stream must reach past the cutoff
        R.snapshot_time("inj0", CUTOFF, ev[ev["t"] <= CUTOFF])


# ----------------------------------------------------------------------------- the capped subset


def test_capped_subset_is_label_blind_on_a_planted_cartel(cartel):
    # broken: the induced construction (every snapshot edge between the selected nodes, the sampled endpoints:
    # pygod_tier.snapshot_graph's rule on the sample) hands the detector the planted edges among truth-selected
    # members; the gate must FAIL on it, and PASS on the quota construction. SE clusters: the citing paper (one
    # cartel only, so cartel clusters would be a single cluster). Measured on seeds 0 to 4 before this test was
    # fixed: quota construction PASS on all five, endpoint-induced FAIL on all five (endpoint degree sum).
    ev, t_end = cartel["ev"], cartel["t_end"]
    assert len(cartel["pos"]) >= 40
    sub = R.capped_subset(ev, {"plain/blatant": cartel["pos"]}, cartel["scored"], cartel["split"], t_snap=t_end,
                          labelled_train=set(), track="inj0", **{**CAP, "reserve": 0})
    assert sub.meta["class_counts"]["positive"] == len(cartel["pos"])
    clusters = _citing(ev)
    g = R.capped_label_blind(sub, ev, t_end, None, clusters)
    assert g["status"] == "PASS", g["value"]
    assert set(g["value"]["features"]) == set(R.GATE_FEATURES)
    induced, _, _ = pg.snapshot_edges(ev, t_end, sub.node_ids, undirected=True)
    n_end = sub.meta["nodes_by_role"]["endpoint"]  # endpoints come first in node_ids
    induced = induced[:, (induced < n_end).all(axis=0)]
    planted_pairs = {(a, b) if a < b else (b, a) for a, b in
                     ev[ev["event_id"].isin(cartel["truth"])][["src_id", "dst_id"]].astype(str).to_numpy()}
    assert len(_pairs(dataclasses.replace(sub, edge_index=induced)) & planted_pairs) > len(_pairs(sub) & planted_pairs)
    bad = R.capped_label_blind(dataclasses.replace(sub, edge_index=induced), ev, t_end, None, clusters)
    assert bad["status"] == "FAIL", bad["value"]
    assert bad["value"]["edges_outside_snapshot"] == 0  # it fails on shape, not on time
    assert not bad["value"]["features"]["endpoint_degree_sum"]["pass"]


def test_capped_subset_positives_sharing_a_late_citing_paper_are_not_favoured(natural):
    # 20 positives from one citing paper published after t_snap (real track). broken: the sampled events' own edges
    # enter the subgraph, so the late paper becomes a degree-20 hub that only positives touch; it must stay
    # isolated, as in the full-size cutoff snapshot, and the own-edge construction must FAIL the gate
    works, ev0 = natural
    rng = np.random.default_rng(4)
    prior = ev0[ev0["t"] <= CUTOFF]["dst_id"].value_counts()
    old = rng.choice(np.sort(prior[prior >= 3].index.to_numpy().astype(str)), size=20, replace=False)
    late = pd.DataFrame({"event_id": np.arange(20) + int(ev0["event_id"].max()) + 1, "src_id": "LATE",
                         "dst_id": old, "t": CUTOFF + 10})
    ev = pd.concat([ev0, late], ignore_index=True)
    scored = _scored(ev)
    late_ids = late["event_id"].to_numpy()
    assert np.isin(late_ids, scored).all()
    others = rng.choice(np.setdiff1d(scored, late_ids), size=20, replace=False)
    pos = np.r_[late_ids, others]
    sub = R.capped_subset(ev, {"real": pos}, scored, _split(ev), t_snap=CUTOFF, labelled_train=set(),
                          track="real", **{**CAP, "reserve": 0, "pos_cap": 40})
    assert np.isin(late_ids, sub.event_ids).all()
    assert _degree(sub)["LATE"] == 0
    g = R.capped_label_blind(sub, ev, CUTOFF, None, _citing(ev))
    assert g["status"] == "PASS", g["value"]
    idx = sub.node_index
    rows = ev.set_index("event_id").loc[sub.event_ids]
    own = np.stack([rows["src_id"].astype(str).map(idx).to_numpy(), rows["dst_id"].astype(str).map(idx).to_numpy()])
    own_ei = np.unique(np.concatenate([sub.edge_index, own, own[::-1]], axis=1), axis=1)
    bad = R.capped_label_blind(dataclasses.replace(sub, edge_index=own_ei), ev, CUTOFF, None, _citing(ev))
    assert bad["status"] == "FAIL" and bad["value"]["edges_outside_snapshot"] > 0


def test_capped_subset_hub_positive_is_not_favoured(natural):
    # Label-permutation null on a stream with hubs: positives are random scored rows, so under a label-blind rule
    # E[AUROC_sub] = 0.5 for every in-subgraph feature (positives and negatives are exchangeable). broken: a rule
    # that reads the class (e.g. hands a positive's endpoint, such as a hub, its whole neighbourhood or a larger
    # quota) moves the mean far from 0.5. Bound: 3 x the analytic null SD of the mean of M AUROCs (ties shrink it).
    works, ev = natural
    scored = _scored(ev, CUTOFF)
    dst_of = ev.set_index("event_id")["dst_id"].astype(str)
    hub = dst_of.loc[scored].value_counts().index[0]
    assert dst_of.loc[scored].value_counts().iloc[0] >= 30  # a real hub among the scored rows' cited works
    split = _split(ev)
    M, P = 40, 20
    per_feature = {f: [] for f in R.GATE_FEATURES}
    hub_draws = 0
    for m in range(M):
        pos = np.random.default_rng(100 + m).choice(scored, size=P, replace=False)
        hub_draws += int((dst_of.loc[pos] == hub).any())
        sub = R.capped_subset(ev, {"g": pos}, scored, split, t_snap=int(ev["t"].max()), labelled_train=set(),
                              track="inj0", **{**CAP, "reserve": 0, "pos_cap": P, "seed": m})
        f = R.shape_features(R.subset_pairs(sub), *R.subset_endpoints(sub, ev))
        for name in R.GATE_FEATURES:
            per_feature[name].append(auroc(f[name].to_numpy(), sub.event_class))
    assert hub_draws >= 1
    n1, n0 = P, 4 * P
    sd = math.sqrt((n1 + n0 + 1) / (12 * n1 * n0)) / math.sqrt(M)
    for name, vals in per_feature.items():
        assert abs(np.mean(vals) - 0.5) <= 3 * sd, (name, np.mean(vals), sd)


def test_capped_subset_has_no_edge_after_t_snap(natural):
    # Real track, t_snap = cutoff, sampled events after it. broken: edges are cut at another time (or the sampled
    # events' own edges enter), so test-period papers get edges and an edge has t > t_snap
    works, ev = natural
    scored = _scored(ev)
    pos = np.random.default_rng(2).choice(scored, size=40, replace=False)
    sub = R.capped_subset(ev, {"real": pos}, scored, _split(ev), t_snap=CUTOFF, labelled_train=set(),
                          track="real", **{**CAP, "reserve": 0, "pos_cap": 40})
    snap = ev[ev["t"] <= CUTOFF]
    allowed = {(a, b) if a < b else (b, a) for a, b in zip(snap["src_id"].astype(str), snap["dst_id"].astype(str))}
    assert _pairs(sub) and _pairs(sub) <= allowed
    assert sub.meta["max_edge_t"] <= CUTOFF
    in_snap = set(snap["src_id"].astype(str)) | set(snap["dst_id"].astype(str))
    rows = ev.set_index("event_id").loc[sub.event_ids]
    late = [s for s in rows["src_id"].astype(str) if s not in in_snap]
    assert late  # test-period citing papers are sampled ...
    deg = _degree(sub)
    assert all(deg[s] == 0 for s in late)  # ... and isolated, as in the full-size PyGOD input


def test_shape_features_match_networkx(small):
    # broken: duplicate or reversed pairs counted twice, self-loops kept, or a clustering coefficient that counts
    # each triangle once (half of networkx's value) or uses the wrong denominator
    nx = pytest.importorskip("networkx")
    ev = small["ev"]
    snap = ev[ev["t"] <= CUTOFF]
    pairs = pd.DataFrame({"lo": snap["src_id"].astype(str), "hi": snap["dst_id"].astype(str)})
    pairs = pd.concat([pairs, pairs.rename(columns={"lo": "hi", "hi": "lo"}).iloc[:50],
                       pd.DataFrame({"lo": ["SELF"], "hi": ["SELF"]})], ignore_index=True)
    g = nx.Graph()
    g.add_edges_from((a, b) for a, b in zip(pairs["lo"], pairs["hi"]) if a != b)
    rows = ev.sample(300, random_state=0)
    src, dst = rows["src_id"].astype(str).to_numpy(), rows["dst_id"].astype(str).to_numpy()
    got = R.shape_features(pairs, src, dst)
    deg = lambda n: g.degree(n) if n in g else 0  # noqa: E731
    cl = lambda n: nx.clustering(g, n) if n in g else 0.0  # noqa: E731
    assert np.array_equal(got["max_endpoint_degree"], [max(deg(a), deg(b)) for a, b in zip(src, dst)])
    assert np.array_equal(got["endpoint_degree_sum"], [deg(a) + deg(b) for a, b in zip(src, dst)])
    assert np.allclose(got["local_clustering"], [max(cl(a), cl(b)) for a, b in zip(src, dst)], atol=1e-12)
    assert (got["local_clustering"] > 0).any()


def test_capped_label_blind_fails_on_a_below_chance_shape(natural):
    # broken: a one-sided gate (only AUROC_sub - 0.5 above the full reading) passes a subgraph in which the
    # positives' endpoints are cut off (in-subgraph degree far below chance); the two-sided gate must FAIL
    works, ev = natural
    t_end = int(ev["t"].max())
    scored = _scored(ev)
    pos = np.random.default_rng(7).choice(scored, size=40, replace=False)
    sub = R.capped_subset(ev, {"g": pos}, scored, _split(ev), t_snap=t_end, labelled_train=set(), track="inj0",
                          **{**CAP, "reserve": 0, "pos_cap": 40})
    ok = R.capped_label_blind(sub, ev, t_end, None, _citing(ev))
    assert ok["status"] == "PASS", ok["value"]
    rows = ev.set_index("event_id").loc[sub.event_ids[sub.event_class == 1]]
    idx = sub.node_index
    cut = {idx[x] for x in set(rows["src_id"].astype(str)) | set(rows["dst_id"].astype(str))}
    keep = ~(np.isin(sub.edge_index[0], list(cut)) | np.isin(sub.edge_index[1], list(cut)))
    below = dataclasses.replace(sub, edge_index=sub.edge_index[:, keep])
    g = R.capped_label_blind(below, ev, t_end, None, _citing(ev))
    assert g["status"] == "FAIL", g["value"]
    assert g["value"]["features"]["max_endpoint_degree"]["auroc_sub"] < 0.5


def test_gate_clusters_follow_the_track(cartel):
    # broken: planted rows clustered by citing paper on an injection track (a cartel's donors then count as many
    # independent clusters and the SE shrinks), or natural rows left without a cluster
    ev = cartel["ev"]
    sub = R.capped_subset(ev, {"plain/blatant": cartel["pos"]}, cartel["scored"], cartel["split"],
                          t_snap=cartel["t_end"], labelled_train=set(), track="inj0",
                          **{**CAP, "reserve": 0, "pos_cap": 40})
    cartel_of = pd.Series(7, index=np.array(sorted(cartel["truth"]), dtype=np.int64))
    c = R.gate_clusters(sub, ev, cartel_of)
    pos = sub.event_class == 1
    assert set(c[pos]) == {"cartel:7"}
    src = ev.set_index("event_id").loc[sub.event_ids[~pos], "src_id"].astype(str)
    assert c[~pos].tolist() == [f"src:{s}" for s in src]
    real = R.gate_clusters(sub, ev)
    assert real[pos].str.startswith("src:").all()


def test_capped_subset_raises_instead_of_truncating(natural):
    # broken: the cap is met by dropping nodes or edges after drawing (positives drawn first would then be
    # favoured); the bound 2 (P + N)(1 + q) + (R_lab + R_unlab)(1 + q) is checked before drawing and raises
    works, ev = natural
    scored = _scored(ev)
    split = _split(ev)
    pos = np.random.default_rng(3).choice(scored, size=30, replace=False)
    lab = _eligible(ev, split)[:40]
    kw = dict(t_snap=CUTOFF, labelled_train=set(lab), track="real", pos_cap=30, neg_ratio=4, nbr_quota=3,
              reserve=40, seed=0)
    bound = 2 * (30 + 120) * 4 + (40 + 40) * 4
    with pytest.raises(ValueError, match="max_nodes"):
        R.capped_subset(ev, {"real": pos}, scored, split, max_nodes=bound - 1, **kw)
    sub = R.capped_subset(ev, {"real": pos}, scored, split, max_nodes=bound, **kw)
    assert sub.meta["node_bound"] == bound
    assert len(sub.node_ids) <= bound and len(set(sub.node_ids)) == len(sub.node_ids)
    assert sub.edge_index.max() < len(sub.node_ids)


def _eligible(ev, split):
    sp = split.set_index("event_id")["split"].reindex(ev["event_id"]).to_numpy()
    tr = ev[sp == "train"]
    vt = ev[sp != "train"]
    train_nodes = set(tr["src_id"].astype(str)) | set(tr["dst_id"].astype(str))
    vt_nodes = set(vt["src_id"].astype(str)) | set(vt["dst_id"].astype(str))
    return sorted(train_nodes - vt_nodes)


def test_reserve_shortfall_is_recorded(natural):
    # broken: labelled papers that are endpoints of val or test events count as eligible, the shortfall against
    # the target of 250 is not recorded, or a reserve under 25 is still handed to CurvGAD
    works, ev = natural
    scored = _scored(ev)
    split = _split(ev)
    pos = np.random.default_rng(5).choice(scored, size=20, replace=False)
    elig = _eligible(ev, split)
    rows = ev.set_index("event_id").loc[scored[:50]]
    ineligible = set(rows["dst_id"].astype(str))  # cited by test events: never reserve papers
    kw = dict(t_snap=CUTOFF, track="real", **{**CAP, "pos_cap": 20})
    sub = R.capped_subset(ev, {"real": pos}, scored, split, labelled_train=set(elig[:30]) | ineligible, **kw)
    res = sub.meta["reserve"]
    assert res["eligible_labelled"] == 30 and res["n_labelled"] == 30 and res["shortfall"] == 220
    assert res["status"] == "ok" and res["n_unlabelled"] == 30
    assert set(sub.reserve_ids[sub.reserve_labelled]) <= set(elig[:30])
    assert not set(sub.reserve_ids) & ineligible
    few = R.capped_subset(ev, {"real": pos}, scored, split, labelled_train=set(elig[:24]) | ineligible, **kw)
    assert few.meta["reserve"]["status"] == "not run" and few.meta["reserve"]["eligible_labelled"] == 24
    assert len(few.reserve_ids) == 0 and not few.masks["train"].any() and not few.masks["val"].any()


def test_reserve_split_gives_every_mask_both_classes(natural):
    # broken: an unstratified 80/20 split (a mask may then miss a class, and the counts drift from 20/5), masks
    # that overlap on the real track, or labelled reserve papers missing from the injection track's test mask
    works, ev = natural
    scored = _scored(ev)
    split = _split(ev)
    pos = np.random.default_rng(6).choice(scored, size=20, replace=False)
    lab = set(_eligible(ev, split)[:25])
    kw = dict(scored_rows=scored, split=split, t_snap=CUTOFF, labelled_train=lab, **{**CAP, "pos_cap": 20})
    for seed in (0, 1, 2):
        sub = R.capped_subset(ev, {"real": pos}, track="real", **{**kw, "seed": seed})
        is_lab = np.isin(sub.node_ids, list(lab))
        for mask, n in (("train", 20), ("val", 5)):
            m = sub.masks[mask]
            assert (m & is_lab).sum() == n and (m & ~is_lab).sum() == n, (seed, mask)
        assert not (sub.masks["train"] & sub.masks["val"]).any()
        assert not (sub.masks["test"] & (sub.masks["train"] | sub.masks["val"])).any()
        assert sub.masks["test"].sum() == len(sub.node_ids) - 50
    inj = R.capped_subset(ev, {"g": pos}, track="inj0", **kw)
    assert inj.masks["test"][np.isin(inj.node_ids, list(lab))].all()  # G26: internal metric only
    assert inj.meta["masks"]["test"]["n_labelled_reserve"] == 25


def test_capped_rows_are_shared_by_every_method(natural):
    # broken: a method is evaluated on its own rows (a control's NaN rows dropped, a PyGOD frame on another node
    # set), so n and n_pos differ between records; or a frame missing a subset row passes silently
    works, ev = natural
    scored = _scored(ev)
    split = _split(ev)
    rng = np.random.default_rng(8)
    pos = rng.choice(scored, size=30, replace=False)
    sub = R.capped_subset(ev, {"real": pos}, scored, split, t_snap=CUTOFF, labelled_train=set(), track="real",
                          **{**CAP, "reserve": 0, "pos_cap": 30})
    full = _fake_full_run(ev, split, rng)
    labels = pd.DataFrame({"event_id": ev["event_id"], "label": np.isin(ev["event_id"], pos).astype(int)})
    ctl = pd.DataFrame({"event_id": ev["event_id"], "score": rng.normal(size=len(ev))})
    ctl.loc[ctl.sample(frac=0.2, random_state=1).index, "score"] = np.nan
    tier = pd.DataFrame({"event_id": ev["event_id"], "score": rng.normal(size=len(ev))})
    pyg = pd.DataFrame({"event_id": sub.event_ids, "score": rng.random(len(sub.event_ids))})
    frames = {"dst_age": ctl, "tier1_rank_avg": tier, "dominant": pyg}
    R.evaluate_on_rows(frames, sub.event_ids)
    series = {"full": R.capped_scores(full, None, sub, method_kind="model"),
              "dst_age": R.capped_scores(full, ctl, sub, method_kind="control", event_labels=labels),
              "tier1_rank_avg": R.capped_scores(full, tier, sub, method_kind="tier1", event_labels=labels),
              "dominant": R.capped_scores(full, pyg, sub, method_kind="baseline")}
    recs = [R.capped_record(m, "baseline", s, sub) for m, s in series.items()]
    assert {r["test"]["n"] for r in recs} == {len(sub.event_ids)}
    assert {r["test"]["n_pos"] for r in recs} == {int(sub.event_class.sum())}
    for s in series.values():
        assert s.index.tolist() == sub.event_ids.tolist() and np.isfinite(s.to_numpy()).all()
    with pytest.raises(ValueError, match="dominant"):
        R.evaluate_on_rows({"dominant": pyg.iloc[1:]}, sub.event_ids)
    with pytest.raises(ValueError):
        R.capped_record("dominant", "baseline", series["dominant"].iloc[1:], sub)


def _fake_full_run(ev, split, rng):
    sp = split.set_index("event_id")["split"].reindex(ev["event_id"]).to_numpy()
    return pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "split": sp,
                         "cold_start": prior_citation_counts(ev) < 3, "total": rng.normal(size=len(ev)),
                         "total_cold": np.nan})


def test_reweighted_ap_recovers_the_natural_base_rate(natural):
    # broken: no weights, or one weight per class with the groups pooled: AP and P@k then describe the sample
    # (base rate 1/5), not the natural test set. Exact check: each sampled row standing for w identical rows.
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(50), np.zeros(200)].astype(int)
    w = np.r_[np.full(30, 3.0), np.full(20, 5.0), np.full(200, 10.0)]  # group A, group B, negatives
    s = rng.normal(size=250) + 0.8 * y
    pop_s, pop_y = np.repeat(s, w.astype(int)), np.repeat(y, w.astype(int))
    got = R.reweighted_metrics(s, y, w, ks=(100, 1000))
    assert got["ap"] == pytest.approx(average_precision(pop_s, pop_y), abs=1e-12)
    pk = ranking_metrics(pop_s, pop_y, ks=(100, 1000))
    assert got["p_at_100"] == pytest.approx(pk["p_at_100"], abs=1e-12)
    assert got["p_at_1000"] == pytest.approx(pk["p_at_1000"], abs=1e-12)
    pooled = np.r_[np.full(50, (90 + 100) / 50), np.full(200, 10.0)]  # per class only: groups pooled
    assert R.reweighted_metrics(s, y, pooled)["ap"] != pytest.approx(got["ap"], abs=1e-6)
    flat = R.reweighted_metrics(np.zeros(250), y, w)
    assert flat["ap"] == pytest.approx(190 / 2190, abs=1e-12) == flat["base_rate"]
    # the subset's weights are n_scored / n_sampled per (group, class)
    works, ev = natural
    scored = _scored(ev)
    r2 = np.random.default_rng(9)
    a = r2.choice(scored, size=90, replace=False)
    b = r2.choice(np.setdiff1d(scored, a), size=20, replace=False)
    sub = R.capped_subset(ev, {"A": a, "B": b}, scored, _split(ev), t_snap=CUTOFF, labelled_train=set(),
                          track="inj0", **{**CAP, "reserve": 0, "pos_cap": 60})
    q = sub.meta["groups"]
    assert q["A"]["quota"] == 30 and q["B"]["quota"] == 20 and q["B"]["shortfall"] == 10
    n_neg = len(scored) - 110
    wa = sub.weights[sub.event_group == "A"]
    wn = sub.weights[sub.event_class == 0]
    assert np.allclose(wa, 3.0) and np.allclose(sub.weights[sub.event_group == "B"], 1.0)
    assert np.allclose(wn, n_neg / 200) and len(wn) == 200
    assert sub.meta["base_rate_natural"] == pytest.approx(110 / len(scored))


def test_capped_record_fills_the_capped_table(natural):
    # broken: the record misses a field the capped table reads (blank AUROC, AP re-weighted, base rate, status),
    # or the injection track's per-group rows and the equal-group-weight pooled AUROC are missing
    from citecurv.eval import ablation as A

    works, ev = natural
    scored = _scored(ev)
    r2 = np.random.default_rng(10)
    a = r2.choice(scored, size=40, replace=False)
    b = r2.choice(np.setdiff1d(scored, a), size=10, replace=False)  # unequal groups: pooled != overall AUROC
    sub = R.capped_subset(ev, {"plain/blatant": a, "plain/subtle": b}, scored, _split(ev),
                          t_snap=int(ev["t"].max()), labelled_train=set(), track="inj1",
                          **{**CAP, "reserve": 0, "pos_cap": 40})
    s = pd.Series(r2.random(len(sub.event_ids)) + (sub.event_group == "plain/blatant"), index=sub.event_ids)
    gate = {"status": "FAIL", "value": {}, "rule": "x"}
    rec = R.capped_record("dominant", "baseline", s, sub, gate=gate)
    assert rec["status"] == "shape gate failed" and rec["tags"]["group"] == "capped"
    assert rec["tags"]["track"] == "inj1" and "snapshot" in rec["tags"]
    a_g = [rec["groups"][g]["test"]["auroc"] for g in ("plain/blatant", "plain/subtle")]
    assert rec["pooled_auroc"] == pytest.approx(np.mean(a_g))
    assert abs(rec["pooled_auroc"] - rec["test"]["auroc"]) > 0.05  # equal group weight, not row weight
    t = A.tables([rec])["capped"]
    assert list(t["cartel group"]) == sorted(["all", "plain/blatant", "plain/subtle", "pooled (equal group weight)"])
    full_rows = t[t["cartel group"] != "pooled (equal group weight)"]
    for col in ("AUROC", "AP", "AP re-weighted", "P@100", "P@100 re-weighted", "base rate"):
        assert full_rows[col].notna().all(), col
    assert set(t["status"]) == {"shape gate failed"}
    real = R.capped_subset(ev, {"real": a}, scored, _split(ev), t_snap=CUTOFF, labelled_train=set(), track="real",
                           **{**CAP, "reserve": 0, "pos_cap": 40})
    rr = R.capped_record("full", "model", pd.Series(np.zeros(len(real.event_ids)), index=real.event_ids), real)
    assert rr["status"] == "ok" and "groups" not in rr and rr["base_rate"] == real.meta["base_rate_natural"]


def test_saved_capped_subset_round_trips_and_checks_its_shas(natural, tmp_path):
    # broken: a field is lost or comes back with another dtype (node ids as bytes, event ids as float, masks as
    # int, the overlapping injection-track masks merged), the meta drifts, a later Colab step reads a subset whose
    # files changed since D1 / D3.0 without noticing, or the rows file D4's report spec points at is missing or in
    # another order than the subset's rows
    works, ev = natural
    scored = _scored(ev)
    split = _split(ev)
    rng = np.random.default_rng(12)
    a = rng.choice(scored, size=30, replace=False)
    b = rng.choice(np.setdiff1d(scored, a), size=12, replace=False)
    lab = set(_eligible(ev, split)[:40])
    sub = R.capped_subset(ev, {"plain/blatant": a, "plain/subtle": b}, scored, split, t_snap=int(ev["t"].max()),
                          labelled_train=lab, track="inj1", **{**CAP, "pos_cap": 40})
    assert (sub.masks["test"] & sub.masks["train"]).any()  # the injection track's overlapping masks (G26)
    info = R.save_capped(sub, tmp_path / "capped")
    got = R.load_capped(tmp_path / "capped")
    for f in dataclasses.fields(R.CappedSubset):
        x, y = getattr(sub, f.name), getattr(got, f.name)
        if f.name == "meta":
            assert y == x
        elif f.name == "masks":
            assert set(y) == set(x) == {"train", "val", "test"}
            for k in x:
                assert y[k].dtype == bool and np.array_equal(y[k], x[k]), k
        else:
            assert y.dtype == x.dtype and y.shape == x.shape and np.array_equal(y, x), f.name
    assert got.node_index == sub.node_index
    s = pd.Series(rng.random(len(sub.event_ids)), index=sub.event_ids)
    same = [json.dumps(R.capped_record("m", "baseline", s, x), sort_keys=True, default=str) for x in (sub, got)]
    assert same[0] == same[1]
    rows = pd.read_parquet(info["rows"])
    assert rows["event_id"].tolist() == sub.event_ids.tolist()
    assert rows["event_class"].tolist() == sub.event_class.tolist()
    assert set(info["files"]) == {"subset.npz", "rows.parquet"}
    # a changed file is refused, not read
    p = tmp_path / "capped" / "subset.npz"
    data = p.read_bytes()
    p.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="sha256"):
        R.load_capped(tmp_path / "capped")


# ----------------------------------------------------------------------------- tier-1 rules and XGBoost


def _hand_features(ev, split, labels, rng):
    """Tier-1 features built by hand: venue_gini follows the label on val rows (and the reverse on test rows),
    burst_z the reverse on val rows; ref_overlap is noise; self_citation is all NaN."""
    sp = split.set_index("event_id")["split"].reindex(ev["event_id"]).to_numpy()
    y = labels.set_index("event_id")["label"].reindex(ev["event_id"]).to_numpy()
    n = len(ev)
    val, test = sp == "val", sp == "test"
    g = rng.normal(size=n)
    g[val] += 3 * y[val]
    g[test] -= 3 * y[test]
    b = rng.normal(size=n)
    b[val] -= 3 * y[val]
    b[test] += 3 * y[test]
    feats = pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "self_citation": np.nan, "venue_gini": g,
                          "burst_z": b, "ref_overlap": rng.normal(size=n)})
    feats.loc[rng.random(n) < 0.1, "venue_gini"] = np.nan
    return feats, sp


def test_tier_rules_are_signed_on_validation(small):
    # broken: signs taken from test rows (venue_gini and burst_z follow the label the other way there), or no sign
    rng = np.random.default_rng(2)
    feats, sp = _hand_features(small["ev"], small["split"], small["labels"], rng)
    frames, info = R.tier_scores(small["ev"], small["works"], None, small["split"], small["labels"], tier1=feats,
                                 with_xgboost=False)
    assert info["signs"]["tier1_venue_gini"] == 1 and info["signs"]["tier1_burst_z"] == -1
    raw = t1.rule_scores(feats, "burst_z", reference=feats[sp == "train"])
    got = frames["tier1_burst_z"].set_index("event_id")["score"].reindex(raw["event_id"])
    assert np.allclose(got.to_numpy(), -raw["score"].to_numpy(), atol=0, rtol=0)
    for name, f in frames.items():
        assert np.isfinite(f["score"]).all() and len(f) == len(small["ev"]), name  # filled, every event


def test_tier_scores_use_train_rows_only(small):
    # broken: the ECDF reference or the median fill taken from all rows or from the scored rows (val and test values
    # here sit 5 above the train values: the test-rows median is far off, the all-rows median about 0.2 off, both
    # far outside the tolerance of the neutral check; the rank average is pinned to 1e-12)
    rng = np.random.default_rng(3)
    feats, sp = _hand_features(small["ev"], small["split"], small["labels"], rng)
    for c in ("venue_gini", "burst_z", "ref_overlap"):
        feats.loc[sp != "train", c] += 5.0
    frames, info = R.tier_scores(small["ev"], small["works"], None, small["split"], small["labels"], tier1=feats,
                                 with_xgboost=False)
    train = feats[sp == "train"]
    for c in ("venue_gini", "burst_z", "ref_overlap"):
        sign = info["signs"][f"tier1_{c}"]
        med = float(np.nanmedian(train[c]))
        assert info["neutral"][f"tier1_{c}"] == pytest.approx(sign * med, abs=1e-12)
        assert abs(med - float(np.nanmedian(feats.loc[sp == "test", c]))) > 1.0
        assert abs(med - float(np.nanmedian(feats[c]))) > 0.05
    parts = [t1.ecdf_mid(info["signs"][f"tier1_{c}"] * feats[c].to_numpy(),
                         info["signs"][f"tier1_{c}"] * train[c].to_numpy()) for c in ("venue_gini", "burst_z",
                                                                                     "ref_overlap")]
    want = info["signs"]["tier1_rank_avg"] * np.mean(parts, axis=0)
    got = frames["tier1_rank_avg"].set_index("event_id")["score"].reindex(feats["event_id"]).to_numpy()
    assert np.allclose(got, want, atol=1e-12, rtol=0)
    assert info["reference_rows"] == int((sp == "train").sum())


def test_tier1_normaliser_ignores_test_rows(small):
    # Appending planted test rows (after every natural row) leaves every natural row's score unchanged. broken: a
    # reference built from the scored rows or from all rows shifts the ECDF and the fill of every natural row
    ev, split, labels = small["ev"], small["split"], small["labels"]
    a, _ = R.tier_scores(ev, small["works"], None, split, labels, with_xgboost=False)
    rng = np.random.default_rng(4)
    t_max = int(ev["t"].max())
    dst = rng.choice(ev["dst_id"].astype(str).unique(), size=300)
    planted = pd.DataFrame({"event_id": np.arange(300) + int(ev["event_id"].max()) + 1,
                            "src_id": [f"PL{i % 30}" for i in range(300)], "dst_id": dst, "t": t_max + 1})
    ev2 = pd.concat([ev, planted], ignore_index=True)
    split2 = pd.concat([split, pd.DataFrame({"event_id": planted["event_id"], "split": "test"})], ignore_index=True)
    labels2 = pd.concat([labels, pd.DataFrame({"event_id": planted["event_id"], "label": 0})], ignore_index=True)
    b, _ = R.tier_scores(ev2, small["works"], None, split2, labels2, with_xgboost=False)
    assert set(a) == set(b)
    for name in a:
        x = a[name].set_index("event_id")["score"]
        y = b[name].set_index("event_id")["score"].reindex(x.index)
        assert np.array_equal(x.to_numpy(), y.to_numpy()), name


def test_all_nan_feature_is_dropped(small):
    # No authorships: self_citation is NaN everywhere. broken: the feature stays as a rule of constant score and
    # dilutes the rank average with a fixed 0.5 part
    ev, split, labels = small["ev"], small["split"], small["labels"]
    frames, info = R.tier_scores(ev, small["works"], None, split, labels, with_xgboost=False)
    assert "self_citation" in info["dropped"] and "tier1_self_citation" not in frames
    feats = t1.compute_features(ev, small["works"], None)
    sp = split.set_index("event_id")["split"].reindex(feats["event_id"]).to_numpy()
    kept = [c for c in t1.FEATURES if c != "self_citation"]
    assert info["kept"] == kept
    parts = [t1.ecdf_mid(info["signs"][f"tier1_{c}"] * feats[c].to_numpy(),
                         info["signs"][f"tier1_{c}"] * feats.loc[sp == "train", c].to_numpy()) for c in kept]
    want = info["signs"]["tier1_rank_avg"] * np.mean(parts, axis=0)
    got = frames["tier1_rank_avg"].set_index("event_id")["score"].reindex(feats["event_id"]).to_numpy()
    assert np.allclose(got, want, atol=1e-12, rtol=0)


def test_tier_scores_fit_xgboost_on_train_rows(small):
    pytest.importorskip("xgboost")
    # broken: XGBoost reads val or test labels (flipping them would change the scores) or scores other rows
    ev, split, labels = small["ev"], small["split"], small["labels"]
    frames, info = R.tier_scores(ev, small["works"], small["embeddings"], split, labels)
    test_ids = split.loc[split["split"] == "test", "event_id"].to_numpy()
    xg = frames["xgboost"]
    assert sorted(xg["event_id"]) == sorted(test_ids) and np.isfinite(xg["score"]).all()
    flipped = labels.copy()
    m = flipped["event_id"].isin(split.loc[split["split"] != "train", "event_id"])
    flipped.loc[m, "label"] = 1 - flipped.loc[m, "label"]
    f2, _ = R.tier_scores(ev, small["works"], small["embeddings"], split, flipped)
    assert np.array_equal(xg["score"].to_numpy(), f2["xgboost"]["score"].to_numpy())
    assert info["booster"] is not None and info["booster_reused"] is False


def test_saved_booster_scores_like_a_fresh_fit(small, tmp_path):
    pytest.importorskip("xgboost")
    # broken: a reused booster scores differently from the fit that saved it, or one fitted on other feature
    # columns is accepted silently
    ev, split, labels = small["ev"], small["split"], small["labels"]
    path = tmp_path / "xgboost.json"
    a, ia = R.tier_scores(ev, small["works"], small["embeddings"], split, labels, booster_path=path)
    assert path.exists()
    b, ib = R.tier_scores(ev, small["works"], small["embeddings"], split, labels, booster=path)
    assert ib["booster_reused"] is True
    # atol, not equality: a JSON round trip of the model is not documented here as bit-exact
    assert np.allclose(a["xgboost"]["score"].to_numpy(), b["xgboost"]["score"].to_numpy(), rtol=0, atol=1e-6)
    assert a["xgboost"]["event_id"].tolist() == b["xgboost"]["event_id"].tolist()
    with pytest.raises(ValueError, match="feature"):
        R.tier_scores(ev, small["works"], None, split, labels, booster=path)  # emb_cosine all NaN: dropped


# ----------------------------------------------------------------------------- PyGOD


def test_pygod_memory_bound_matches_the_design_notes():
    # broken: the bound misses the dominant tensor (DOMINANT's dense N x N, GADNR's (N, 64, 64)), so a detector
    # that cannot fit is started at full size
    assert 29e9 < R.pygod_memory_bound("GADNR", 1_830_000, 172) < 32e9  # "about 30 GB at 1.83 million nodes"
    assert R.pygod_memory_bound("dominant", 300_000, 172) >= 4 * 300_000 ** 2  # ~360 GB (pygod_tier docstring)
    assert R.pygod_memory_bound("DOMINANT", 10_000, 172) == 4 * 10_000 ** 2 + 4 * 10_000 * 172
    assert R.pygod_memory_bound("CoLA", 1_830_000, 172) < R.pygod_memory_bound("GADNR", 1_830_000, 172)
    with pytest.raises(ValueError):
        R.pygod_memory_bound("SCAN", 10, 4)


def test_node_features_get_zero_rows_for_missing_vectors():
    # broken: a node without a vector raises, takes another node's row, or is not counted
    ids = np.array(["a", "b", "c"])
    vecs = np.arange(6, dtype=np.float32).reshape(3, 2) + 1
    x, n_missing = R.node_feature_matrix((ids, vecs), ["c", "z", "a", "y"])
    assert n_missing == 2
    assert np.array_equal(x, np.array([[5, 6], [0, 0], [1, 2], [0, 0]], dtype=np.float32))
    x2, n2 = R.node_feature_matrix(vecs, ["a", "b", "c"])
    assert n2 == 0 and np.array_equal(x2, vecs)
    with pytest.raises(ValueError):
        R.node_feature_matrix(vecs, ["a", "b"])


def _toy_subset(natural, n_pos=10):
    works, ev = natural
    scored = _scored(ev)
    pos = np.random.default_rng(11).choice(scored, size=n_pos, replace=False)
    sub = R.capped_subset(ev, {"real": pos}, scored, _split(ev), t_snap=CUTOFF, labelled_train=set(),
                          track="real", **{**CAP, "reserve": 0, "pos_cap": n_pos})
    rows = ev.set_index("event_id").loc[sub.event_ids].reset_index()
    return sub, rows


def test_child_entry_point_runs_one_job(natural, tmp_path, monkeypatch):
    # The job file carries only plain arrays and parquet (no pickle); the child sets up its heartbeat, scores one
    # detector and writes scores and a result. broken: the child scores another graph than the one written, drops
    # the missing-vector count, or leaves the heartbeat without its final phase
    sub, rows = _toy_subset(natural)
    seen = {}

    def fake(detector, node_features, edge_index, node_ids, events, *, seed=0, **kw):
        seen.update(detector=detector, edge_index=np.asarray(edge_index), node_ids=list(node_ids), kw=kw,
                    x=np.asarray(node_features))
        out = pd.DataFrame({"event_id": events["event_id"].to_numpy(), "score": np.arange(len(events), dtype=float)})
        return out

    monkeypatch.setattr(R, "pygod_scores", fake)
    from citecurv.eval import child

    monkeypatch.setattr(child, "_set_oom_adj", lambda *a, **k: False)  # in-process: never mark the test runner
    vec_ids = np.array(sub.node_ids[:-3], dtype=str)
    vecs = np.ones((len(vec_ids), 4), dtype=np.float32)
    job = R.write_pygod_job(tmp_path, "DOMINANT", node_ids=sub.node_ids, edge_index=sub.edge_index, events=rows,
                            node_features=(vec_ids, vecs), seed=0, kw={"epoch": 2})
    assert R.main([str(job)]) == 0
    spec = json.loads(job.read_text())
    res = json.loads(open(spec["result"]).read())  # write_pygod_job writes absolute paths
    assert res["status"] == "ok" and res["n_zero_feature_rows"] == 3 and res["n_events"] == len(rows)
    assert seen["detector"] == "DOMINANT" and seen["kw"] == {"epoch": 2}
    assert np.array_equal(seen["edge_index"], sub.edge_index) and seen["node_ids"] == list(sub.node_ids)
    assert np.array_equal(seen["x"][-3:], np.zeros((3, 4), dtype=np.float32))
    sc = pd.read_parquet(spec["scores"])
    assert sc["event_id"].tolist() == rows["event_id"].tolist()
    beat = json.loads(open(spec["heartbeat"]).read())
    assert beat["phase"] == "done"


def test_child_entry_point_needs_a_job_file():
    # `python -m citecurv.eval.baselines.run_s44` must be runnable as a module without torch (the __main__ guard)
    # and refuse to run without exactly one job file. broken: the module does nothing as a script, or crashes
    p = subprocess.run([sys.executable, "-m", "citecurv.eval.baselines.run_s44"], capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 2 and "usage" in p.stderr


def test_pygod_scores_on_a_capped_toy_graph(natural):
    pytest.importorskip("pygod")
    pytest.importorskip("torch_geometric")
    import torch

    torch.set_num_threads(1)
    # broken: the detector sees another edge list than the subset's, scores are not deterministic under the seed,
    # or nodes without a vector are not counted
    sub, rows = _toy_subset(natural)
    vec_ids = np.array(sub.node_ids[:-2], dtype=str)
    vecs = np.random.default_rng(0).normal(size=(len(vec_ids), 8)).astype(np.float32)
    for name in ("DOMINANT", "CoLA", "GADNR"):
        a = R.pygod_scores(name, (vec_ids, vecs), sub.edge_index, sub.node_ids, rows, seed=0, epoch=2)
        b = R.pygod_scores(name, (vec_ids, vecs), sub.edge_index, sub.node_ids, rows, seed=0, epoch=2)
        assert a["event_id"].tolist() == rows["event_id"].tolist() and np.isfinite(a["score"]).all(), name
        assert np.allclose(a["score"], b["score"], atol=1e-6), name
        assert a.attrs["n_zero_feature_rows"] == 2 and a.attrs["n_edges"] == sub.edge_index.shape[1]


def test_child_entry_point_with_pygod(natural, tmp_path):
    pytest.importorskip("pygod")
    pytest.importorskip("torch_geometric")
    # broken: the heartbeat's counter never moves during the fit, or the child's scores differ from pygod_scores
    sub, rows = _toy_subset(natural)
    vec_ids = np.array(sub.node_ids, dtype=str)
    vecs = np.random.default_rng(0).normal(size=(len(vec_ids), 8)).astype(np.float32)
    job = R.write_pygod_job(tmp_path, "DOMINANT", node_ids=sub.node_ids, edge_index=sub.edge_index, events=rows,
                            node_features=(vec_ids, vecs), seed=0, kw={"epoch": 2})
    p = subprocess.run([sys.executable, "-m", "citecurv.eval.baselines.run_s44", str(job)], capture_output=True,
                       text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    spec = json.loads(job.read_text())
    res = json.loads(open(spec["result"]).read())
    assert res["status"] == "ok"
    assert json.loads(open(spec["heartbeat"]).read())["phase"] == "done"
    if res["step_counter"] == "optimizer_post_hook":
        assert res["steps"] > 0
    direct = R.pygod_scores("DOMINANT", (vec_ids, vecs), sub.edge_index, sub.node_ids, rows, seed=0, epoch=2)
    assert np.allclose(pd.read_parquet(spec["scores"])["score"], direct["score"], atol=1e-6)


# ----------------------------------------------------------------------------- config


def test_cap_config_fits_the_node_bound():
    # broken: configs/default.yaml lacks the cap or the PyGOD feature source, or the worst case exceeds max_nodes
    cap = R.cap_settings()
    assert cap == {"max_nodes": 10000, "pos_cap": 200, "neg_ratio": 4, "nbr_quota": 3, "reserve": 250, "seed": 0}
    q = cap["nbr_quota"]
    worst = 2 * (cap["pos_cap"] + cap["neg_ratio"] * cap["pos_cap"]) * (1 + q) + 2 * cap["reserve"] * (1 + q)
    assert worst == 10_000 <= cap["max_nodes"]
    from citecurv.config import load_config

    assert load_config()["baselines"]["pygod"]["features"] == "pca_172"
