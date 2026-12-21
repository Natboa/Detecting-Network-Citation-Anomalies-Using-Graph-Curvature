"""Training rows, weights, fit, score and the per-citation block breakdown of the combined learner (plan 2026-12-15
idea 1, Task 4; section 5, section 6, rulings R15 and choice 5).

The fixture makes three learning streams r = 10, 11, 12 by hand, with the layout build_table gives (KEYS +
FEATURES): shared natural rows (training, validation and cold rows, some retraction-positive), and per stream nine
age-matched cartels (three per level) whose planted rows carry a separating signal on one feature.
"""

import numpy as np
import pandas as pd
import pytest

from citecurv.eval.learner import features as F
from citecurv.eval.learner import train as T
from citecurv.eval.metrics import ranking_metrics

B, C = 19254, 19446
STREAMS = (10, 11, 12)


def make_learning(n_nat=900, seed=0, signal="s_geom", shift=3.0, streams=STREAMS, n_real=60, n_cartels=3,
                  n_members=4):
    """{"tables", "truth", "cartels", "labels"} of hand-made learning streams (module docstring)."""
    rng = np.random.default_rng(seed)
    t = np.where(np.arange(n_nat) < n_nat // 3, rng.integers(B - 300, B + 1, n_nat), rng.integers(B + 1, C + 1, n_nat))
    nat = pd.DataFrame({"event_id": np.arange(n_nat, dtype=np.int64), "src_id": [f"N{i}" for i in range(n_nat)],
                        "dst_id": [f"D{i % 70}" for i in range(n_nat)], "t": t.astype(np.int64)})
    nat["split"] = np.where(nat["t"] > B, "val", "train")
    nat["cold_start"] = np.arange(n_nat) % 17 == 0
    nat["dst_in_slice"] = np.arange(n_nat) % 5 != 0  # every fifth natural row cites a work outside the slice
    nat_feats = rng.standard_normal((n_nat, len(F.FEATURES)))
    val_warm = np.flatnonzero((nat["split"] == "val").to_numpy() & ~nat["cold_start"].to_numpy())
    real_ids = rng.choice(val_warm, size=n_real, replace=False)
    labels = pd.DataFrame({"event_id": nat["event_id"], "label": np.isin(nat["event_id"], real_ids).astype(np.int64)})
    nat_feats[real_ids, F.FEATURES.index("venue_gini")] += 2.0
    tables, truth, cartels = {}, {}, {}
    for r in streams:
        rows, tr, cart = [], [], []
        eid = r * 10**7
        for li, level in enumerate(T.LEVELS):
            for c in range(n_cartels):
                cid = r * 10000 + li * 100 + c
                donors = [f"M{r}_{level}_{c}_d{k}" for k in range(n_members)]
                recips = [f"M{r}_{level}_{c}_r{k}" for k in range(2)]
                cart += [(w, cid, f"age_matched/{level}", "donor") for w in donors]
                cart += [(w, cid, f"age_matched/{level}", "recipient") for w in recips]
                for d in donors:
                    day = int(rng.integers(B + 1, C + 1))
                    for rcp in recips:
                        rows.append((eid, d, rcp, day))
                        tr.append((eid, f"age_matched/{level}", cid))
                        eid += 1
        planted = pd.DataFrame(rows, columns=["event_id", "src_id", "dst_id", "t"])
        planted["split"], planted["cold_start"], planted["dst_in_slice"] = "val", False, True
        pf = rng.standard_normal((len(planted), len(F.FEATURES)))
        pf[:, F.FEATURES.index(signal)] += shift
        tab = pd.concat([nat.assign(**dict(zip(F.FEATURES, nat_feats.T))),
                         planted.assign(**dict(zip(F.FEATURES, pf.T)))], ignore_index=True)
        tab = tab.sort_values(["t", "event_id"], kind="stable").reset_index(drop=True)
        tables[r] = tab[[*F.KEYS, *F.FEATURES]]
        truth[r] = pd.DataFrame(tr, columns=["event_id", "group", "cartel_id"])
        cartels[r] = pd.DataFrame(cart, columns=["work_id", "cartel_id", "group", "role"])
    # one natural validation row per stream cites a blatant recipient (the held-out level's context, R15)
    for r in streams:
        recip = cartels[r].loc[(cartels[r]["group"] == "age_matched/blatant") & (cartels[r]["role"] == "recipient"),
                               "work_id"].iloc[0]
        i = tables[r].index[(tables[r]["split"] == "val") & ~tables[r]["cold_start"]
                            & ~tables[r]["event_id"].isin(truth[r]["event_id"])
                            & ~tables[r]["event_id"].isin(real_ids)][0]
        tables[r].loc[i, "dst_id"] = recip
    return {"tables": tables, "truth": truth, "cartels": cartels, "labels": labels, "real_ids": set(real_ids.tolist()),
            "nat": nat}


@pytest.fixture(scope="module")
def L():
    return make_learning()


def frame(L, **kw):
    kw.setdefault("levels", T.LEVELS)
    return T.training_frame(L["tables"], L["truth"], L["labels"], cartels=L["cartels"], **kw)


def test_rows_are_validation_scored_only(L):
    f = frame(L)
    assert list(f.columns) == ["event_id", "r", "kind", "y", "w", *F.FEATURES]
    for r in STREAMS:
        tab = L["tables"][r].set_index("event_id")
        ids = f.loc[f["r"] == r, "event_id"].to_numpy()
        assert (tab.loc[ids, "split"] == "val").all() and not tab.loc[ids, "cold_start"].any()
        warm_val = tab[(tab["split"] == "val") & ~tab["cold_start"]]
        assert len(ids) <= len(warm_val) and len(ids) >= len(warm_val) - 2  # at most the context row dropped
    assert set(f["kind"]) == {"neg", "ring", "real"}
    assert (f["y"] == (f["kind"] != "neg").astype(int)).all()
    planted = set().union(*[set(L["truth"][r]["event_id"]) for r in STREAMS])
    assert set(f.loc[f["kind"] == "ring", "event_id"]) == planted
    assert set(f.loc[f["kind"] == "real", "event_id"]) == L["real_ids"]


def test_passing_a_test_stream_raises(L):
    tabs = dict(L["tables"])
    t = tabs[11].copy()
    t.loc[t["event_id"].isin(L["truth"][11]["event_id"]), "split"] = "test"
    tabs[11] = t
    with pytest.raises(ValueError, match="test stream"):
        T.training_frame(tabs, L["truth"], L["labels"], cartels=L["cartels"], levels=T.LEVELS)
    with pytest.raises(ValueError, match="no val"):
        T.training_frame({10: L["tables"][10][L["tables"][10]["split"] == "train"]}, L["truth"], L["labels"],
                         cartels=L["cartels"], levels=T.LEVELS)


def test_planted_row_with_a_retraction_label_raises(L):
    lab = L["labels"].copy()
    pid = int(L["truth"][10]["event_id"].iloc[0])
    lab = pd.concat([lab, pd.DataFrame({"event_id": [pid], "label": [1]})], ignore_index=True)
    with pytest.raises(ValueError, match="retraction"):
        T.training_frame(L["tables"], L["truth"], lab, cartels=L["cartels"], levels=T.LEVELS)


def test_held_out_level_is_dropped_not_negative(L):
    f = frame(L, levels=("moderate", "subtle"))
    blatant = set().union(*[set(L["truth"][r].loc[L["truth"][r]["group"] == "age_matched/blatant", "event_id"])
                            for r in STREAMS])
    assert blatant and not blatant & set(f["event_id"])
    kept = set().union(*[set(L["truth"][r].loc[L["truth"][r]["group"] != "age_matched/blatant", "event_id"])
                         for r in STREAMS])
    assert set(f.loc[f["kind"] == "ring", "event_id"]) == kept


def test_held_out_level_context_is_dropped(L):
    ctx = {}
    for r in STREAMS:
        rec = set(L["cartels"][r].loc[L["cartels"][r]["group"] == "age_matched/blatant", "work_id"])
        tab = L["tables"][r]
        nat = ~tab["event_id"].isin(L["truth"][r]["event_id"])
        ctx[r] = set(tab.loc[nat & (tab["dst_id"].isin(rec) | tab["src_id"].isin(rec)), "event_id"])
        assert len(ctx[r]) == 1
    held = frame(L, levels=("moderate", "subtle"))
    every = frame(L)
    for r in STREAMS:
        assert not ctx[r] & set(held.loc[held["r"] == r, "event_id"])
        assert ctx[r] <= set(every.loc[every["r"] == r, "event_id"])  # kept when its level is in the fit


def test_mask_drops_both_sides(L):
    tab = L["tables"][10]
    nat = tab[~tab["event_id"].isin(L["truth"][10]["event_id"]) & (tab["split"] == "val") & ~tab["cold_start"]]
    w_src, w_dst = nat["src_id"].iloc[3], nat["dst_id"].iloc[5]
    f = frame(L, mask_work_ids=frozenset({w_src, w_dst}))
    gone = set(nat.loc[nat["src_id"].isin({w_src, w_dst}) | nat["dst_id"].isin({w_src, w_dst}), "event_id"])
    assert gone and not gone & set(f.loc[f["r"] == 10, "event_id"])
    assert len(gone) >= 2


def test_weight_shares(L):
    f = frame(L)
    n = int((f["kind"] == "neg").sum())
    w = f.groupby("kind")["w"].sum()
    assert w["neg"] == pytest.approx(n) and w["ring"] == pytest.approx(n / 2) and w["real"] == pytest.approx(n / 2)
    assert (f.loc[f["kind"] == "neg", "w"] == 1.0).all()
    for target in ("ring", "real"):
        g = frame(L, targets=(target,))
        n1 = int((g["kind"] == "neg").sum())
        w1 = g.groupby("kind")["w"].sum()
        assert w1["neg"] == pytest.approx(n1) and w1[target] == pytest.approx(n1)


def test_single_target_frames(L):
    rings = frame(L, targets=("ring",))
    real = frame(L, targets=("real",))
    assert "real" not in set(rings["kind"]) and "ring" not in set(real["kind"])
    assert not L["real_ids"] & set(rings["event_id"])  # dropped, not labelled 0
    with pytest.raises(ValueError, match="no row"):
        T.training_frame(L["tables"], L["truth"], L["labels"].assign(label=0), cartels=L["cartels"],
                         levels=T.LEVELS, targets=("real",))


# ----------------------------------------------------------------------------- xgboost


def _auroc(scores, pos_ids, neg_ids):
    s = scores.set_index("event_id")["score"]
    ids = np.concatenate([list(pos_ids), list(neg_ids)])
    y = np.r_[np.ones(len(pos_ids)), np.zeros(len(neg_ids))]
    return ranking_metrics(s.reindex(ids).to_numpy(), y)["auroc"]


def _held_out(L, feats, *, shuffle=None):
    """Fit on streams 10 and 11 with the even-id natural rows, read stream 12's ring rows against its odd-id natural
    negatives (the streams share their natural rows, so a read row must be one the fit never saw)."""
    tabs = {}
    for r in (10, 11):
        t = L["tables"][r]
        tabs[r] = t[t["event_id"].isin(L["truth"][r]["event_id"]) | (t["event_id"] % 2 == 0)]
    f = T.training_frame(tabs, L["truth"], L["labels"], cartels=L["cartels"], levels=T.LEVELS, targets=("ring",))
    if shuffle:
        f[shuffle] = np.random.default_rng(1).permutation(f[shuffle].to_numpy())
    b = T.fit(f, feats, nthread=1, num_boost_round=60)
    tab = L["tables"][12]
    s = T.score(b, tab, feats, part="val")
    planted = set(L["truth"][12]["event_id"])
    neg = set(tab.loc[(tab["split"] == "val") & ~tab["cold_start"] & ~tab["event_id"].isin(planted)
                      & ~tab["event_id"].isin(L["real_ids"]) & (tab["event_id"] % 2 == 1), "event_id"])
    return _auroc(s, planted, neg)


def test_fit_is_deterministic_and_named(L):
    pytest.importorskip("xgboost")
    f = frame(L)
    a = T.fit(f, F.FEATURE_SETS["cheap"], num_boost_round=20)
    b = T.fit(f, F.FEATURE_SETS["cheap"], num_boost_round=20)
    assert a.feature_names == list(F.FEATURE_SETS["cheap"])
    sa = T.score(a, L["tables"][12], F.FEATURE_SETS["cheap"], part="val")
    sb = T.score(b, L["tables"][12], F.FEATURE_SETS["cheap"], part="val")
    pd.testing.assert_frame_equal(sa, sb)
    with pytest.raises(ValueError, match="not a feature"):
        T.fit(f, ("event_id", *F.CHEAP))
    with pytest.raises(ValueError, match="feature names"):
        T.score(a, L["tables"][12], F.FEATURE_SETS["full"], part="val")


def test_score_takes_scored_rows_of_the_part(L):
    pytest.importorskip("xgboost")
    b = T.fit(frame(L), F.FEATURES, num_boost_round=10)
    tab = L["tables"][10]
    s = T.score(b, tab, F.FEATURES, part="val")
    want = tab.loc[(tab["split"] == "val") & ~tab["cold_start"], "event_id"]
    assert list(s["event_id"]) == list(want) and list(s.columns) == ["event_id", "score"]
    assert T.score(b, tab, F.FEATURES, part="test").empty


def test_ids_do_not_matter(L):
    pytest.importorskip("xgboost")
    b = T.fit(frame(L), F.FEATURES, num_boost_round=30)
    tab = L["tables"][12]
    s = T.score(b, tab, F.FEATURES, part="val")
    renum = tab.assign(event_id=tab["event_id"].to_numpy()[::-1] * 7 + 3)  # other ids, same row order
    s2 = T.score(b, renum, F.FEATURES, part="val")
    np.testing.assert_allclose(s2["score"].to_numpy(), s["score"].to_numpy(), rtol=0, atol=1e-9)


def test_all_nan_row_scores_finite(L):
    pytest.importorskip("xgboost")
    b = T.fit(frame(L), F.FEATURES, num_boost_round=30)
    tab = L["tables"][12].copy()
    i = tab.index[(tab["split"] == "val") & ~tab["cold_start"]][0]
    tab.loc[i, list(F.FEATURES)] = np.nan
    s = T.score(b, tab, F.FEATURES, part="val")
    assert np.isfinite(s["score"]).all()


def test_learns_a_planted_signal(L):
    pytest.importorskip("xgboost")
    assert _held_out(L, F.FEATURES) > 0.9
    assert abs(_held_out(L, F.FEATURES, shuffle="s_geom") - 0.5) < 0.1


def test_block_contributions_sum_to_margin(L):
    xgb = pytest.importorskip("xgboost")
    f = frame(L)
    tab = L["tables"][12]
    for set_name in ("full", "cheap", "no_curv_core"):
        feats = F.FEATURE_SETS[set_name]
        b = T.fit(f, feats, num_boost_round=30)
        c = T.block_contributions(b, tab, feats, part="val")
        assert list(c.columns) == ["event_id", "margin", "bias", "c_tgn", "c_curvature", "c_curvdyn", "c_rate",
                                   "c_cheap"]
        rows = tab[(tab["split"] == "val") & ~tab["cold_start"]]
        assert list(c["event_id"]) == list(rows["event_id"])
        m = b.predict(xgb.DMatrix(rows[list(feats)].to_numpy(np.float32), feature_names=list(feats),
                                  missing=np.nan), output_margin=True)
        np.testing.assert_allclose(c["margin"].to_numpy(), m, atol=1e-5)
        parts = c[["bias", "c_tgn", "c_curvature", "c_curvdyn", "c_rate", "c_cheap"]].sum(axis=1).to_numpy()
        np.testing.assert_allclose(parts, c["margin"].to_numpy(), atol=1e-4)
        if set_name == "cheap":
            assert (c[["c_tgn", "c_curvature", "c_curvdyn", "c_rate"]] == 0.0).all().all()
        if set_name == "no_curv_core":
            assert (c["c_curvature"] == 0.0).all() and (c["c_curvdyn"] != 0.0).any()


def test_block_contributions_follow_the_signal(L):
    pytest.importorskip("xgboost")
    f = frame(L, targets=("ring",))
    b = T.fit(f, F.FEATURES, num_boost_round=60)
    tab = L["tables"][12]
    c = T.block_contributions(b, tab, F.FEATURES, part="val").set_index("event_id")
    planted = list(L["truth"][12]["event_id"])
    neg = [i for i in c.index if i not in set(planted) and i not in L["real_ids"]]
    assert c.loc[planted, "c_curvature"].mean() > c.loc[neg, "c_curvature"].mean()
    mean_abs = c.loc[planted + neg, ["c_tgn", "c_curvature", "c_curvdyn", "c_rate", "c_cheap"]].abs().mean()
    assert mean_abs.idxmax() == "c_curvature"
