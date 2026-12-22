"""The matched reading of the age-matched rings (stage T's replacement, rule v2 of 2026-12-22: four balanced
quadrants; decide.MATCHED_READING and the functions beside it; records_ring.matched_rows).

Known answers on made-up arrays: a score of the cosine alone and of the age alone reads exactly 0.5; a planted shift
reads as the shift; with one set holding every natural row the arithmetic is inject_run.clustered_auroc's; each gate
fails alone; uncovered rows are counted by their first reason; ties in age are left out of both sides; ties in cosine
are broken by event id; a negative age is matched like any other; a missing fresh reading raises nothing.
"""

import numpy as np
import pandas as pd
import pytest

from citecurv.eval.inject_run import clustered_auroc
from citecurv.eval.learner import decide as D

CFG = D.MATCHED_READING


def _world(seed=0, n=40_000, n_p=300):
    """Natural rows with untied cosines and ages, planted rows drawn from the same shapes."""
    rng = np.random.default_rng(seed)
    nc = rng.uniform(0.80, 0.95, n)
    na = rng.uniform(0.0, 3000.0, n)
    pc = rng.uniform(0.82, 0.93, n_p)
    pa = rng.uniform(200.0, 2800.0, n_p)
    return nc, na, np.arange(n, dtype=np.int64), pc, pa


def _sets(nc, na, ids, pc, pa, cfg=CFG):
    return D.matched_sets(nc, na, pc, pa, cfg, nat_ids=ids)


def test_cosine_alone_and_age_alone_read_exactly_one_half():
    nc, na, ids, pc, pa = _world()
    sets, reason = _sets(nc, na, ids, pc, pa)
    ok = sets[:, 0] >= 0
    assert ok.sum() > 200 and sets.shape[1] == 4 * CFG["quad"]
    assert np.all(D.matched_u(sets, -nc, -pc) == 0.5)
    assert np.all(D.matched_u(sets, -na, -pa) == 0.5)
    assert np.all(D.matched_u(sets, np.exp(-3 * nc), np.exp(-3 * pc)) == 0.5)  # any strictly monotone score


def test_quadrants_hold_younger_and_older_below_and_above():
    nc, na, ids, pc, pa = _world(1)
    sets, _ = _sets(nc, na, ids, pc, pa)
    q = CFG["quad"]
    for i in np.flatnonzero(sets[:, 0] >= 0)[:20]:
        s = sets[i]
        assert (na[s[:2 * q]] < pa[i]).all() and (na[s[2 * q:]] > pa[i]).all()
        for part, below in ((s[:q], True), (s[q:2 * q], False), (s[2 * q:3 * q], True), (s[3 * q:], False)):
            d = nc[part] - pc[i]
            assert ((d < 0) if below else (d >= 0)).all() and (np.abs(d) <= CFG["caliper"]).all()


def test_planted_shift_reads_as_the_shift():
    nc, na, ids, pc, pa = _world(2)
    sets, _ = _sets(nc, na, ids, pc, pa)
    rng = np.random.default_rng(3)
    nat = rng.standard_normal(len(nc))
    top, bottom = np.full(len(pc), 99.0), np.full(len(pc), -99.0)
    clusters = np.arange(len(pc)) % 30
    res = D.matched_delta(sets, nat, nat, top, bottom, clusters, CFG)
    assert res["point"] == 1.0 and res["lo"] == 1.0 and res["hi"] == 1.0
    assert res["n_rows"] == int((sets[:, 0] >= 0).sum()) and res["n_clusters"] == 30
    same = D.matched_delta(sets, nat, nat, top, top, clusters, CFG)
    assert same["point"] == 0.0


def test_arithmetic_is_clustered_auroc_when_a_set_holds_every_natural_row():
    rng = np.random.default_rng(4)
    n, n_p = 500, 60
    nat, plant = rng.standard_normal(n), rng.standard_normal(n_p) + 0.4
    nat[::37], plant[::11] = np.nan, np.nan                                  # NaN ranks last
    clusters = rng.integers(0, 12, n_p)
    sets = np.tile(np.arange(n), (n_p, 1))
    u = D.matched_u(sets, nat, plant)
    mean, se, _, _ = D.matched_mean(u, clusters, CFG)
    score = np.r_[nat, plant]
    pos = np.r_[np.zeros(n, bool), np.ones(n_p, bool)]
    want, want_se = clustered_auroc(score, pos, ~pos, clusters, n_boot=CFG["n_draws"], seed=CFG["seed"])
    assert mean == pytest.approx(want, abs=1e-12) and se == pytest.approx(want_se, abs=1e-12)


def test_uncovered_rows_take_their_first_reason():
    rng = np.random.default_rng(5)
    n = 4000
    nc = rng.uniform(0.80, 0.90, n)
    na = rng.uniform(100.0, 900.0, n)
    ids = np.arange(n, dtype=np.int64)
    pc = np.array([np.nan, 0.85, 0.85, 0.801, 0.899, 0.85, 0.85])
    pa = np.array([500.0, np.nan, 50.0, 500.0, 500.0, 950.0, 500.0])
    _, reason = _sets(nc, na, ids, pc, pa, {**CFG, "window_frac": 0.2})
    assert list(reason) == ["no_cosine", "no_age", "younger_below", "younger_below", "younger_above",
                            "older_below", "covered"]


def test_ties_in_age_are_left_out_of_both_sides():
    rng = np.random.default_rng(6)
    n = 4000
    nc = rng.uniform(0.80, 0.90, n)
    na = np.r_[rng.integers(100, 500, 2000), rng.integers(501, 900, 1700), np.full(300, 500)].astype(float)
    sets, reason = _sets(nc, na, np.arange(n, dtype=np.int64), np.array([0.85]), np.array([500.0]),
                         {**CFG, "window_frac": 0.2})
    assert reason[0] == "covered" and not (na[sets[0]] == 500).any()


def test_ties_in_cosine_are_broken_by_event_id():
    rng = np.random.default_rng(7)
    c = np.r_[np.full(60, 0.845), rng.uniform(0.846, 0.86, 200), rng.uniform(0.80, 0.84, 200)]
    nc = np.r_[c, c]
    na = np.r_[rng.permutation(460) + 10.0, rng.permutation(460) + 600.0]  # age order differs from event id order
    ids = rng.permutation(len(nc)).astype(np.int64) * 3
    cfg = {**CFG, "window_frac": 0.5}
    q = CFG["quad"]
    sets, reason = D.matched_sets(nc, na, np.array([0.8455]), np.array([500.0]), cfg, nat_ids=ids)
    young_tied = np.flatnonzero((na < 500) & (nc == 0.845))
    want = np.sort(young_tied[np.argsort(ids[young_tied])[-q:]])     # the 25 last in (cosine, event id) order
    assert reason[0] == "covered" and np.array_equal(np.sort(sets[0][:q]), want)
    flipped, _ = D.matched_sets(nc, na, np.array([0.8455]), np.array([500.0]), cfg, nat_ids=-ids)
    assert not np.array_equal(np.sort(flipped[0][:q]), want)


def test_a_negative_age_is_matched_and_not_turned_into_nan():
    rng = np.random.default_rng(8)
    n = 4000
    nc = rng.uniform(0.80, 0.90, n)
    na = rng.uniform(-400.0, 400.0, n)                                    # dst_age's own age may be negative
    sets, reason = _sets(nc, na, np.arange(n, dtype=np.int64), np.array([0.85]), np.array([-120.0]),
                         {**CFG, "window_frac": 0.2})
    assert reason[0] == "covered" and (na[sets[0]] < 0).sum() >= 50


def _level(cov=0.9, n_cov=300, n_cart=20, plus=(0.5, 0.005), minus=(0.5, 0.005)):
    return {"n_planted": round(n_cov / cov), "n_covered": n_cov, "coverage": cov, "n_cartels": n_cart,
            "age_u": 0.5, "mix_plus": {"mean_u": plus[0], "se": plus[1]},
            "mix_minus": {"mean_u": minus[0], "se": minus[1]}}


def test_each_gate_fails_alone():
    assert D.matched_gates(_level(), CFG) == (True, None)
    assert D.matched_gates(_level(cov=0.6), CFG) == (False, "coverage")
    assert D.matched_gates(_level(n_cov=39), CFG) == (False, "counts")
    assert D.matched_gates(_level(n_cart=4), CFG) == (False, "counts")
    assert D.matched_gates(_level(plus=(0.545, 0.005)), CFG) == (False, "age and text")
    assert D.matched_gates(_level(minus=(0.455, 0.005)), CFG) == (False, "age and text")
    assert D.matched_gates(_level(plus=(0.545, 0.02)), CFG) == (True, None)    # line max(0.04, 2.5 SE) = 0.05
    assert D.matched_gates(_level(cov=0.6, n_cov=10, plus=(0.9, 0.0)), CFG) == (False, "coverage")  # first gate


def _stream(seed, n=40_000, n_p=300, shift=0.0):
    nc, na, ids, pc, pa = _world(seed, n, n_p)
    sets, reason = _sets(nc, na, ids, pc, pa)
    return {"sets": sets, "reason": reason, "nat_cos": nc, "nat_age": na, "plant_cos": pc, "plant_age": pa + shift,
            "clusters": np.array([f"{seed}:{k}" for k in np.arange(n_p) % 12])}


def test_level_counts_reasons_and_reads_the_age_exactly():
    st = D.matched_level([_stream(10), _stream(11)], CFG)
    assert st["n_planted"] == 600 and st["n_covered"] + sum(st["reasons"].values()) == 600
    assert set(st["reasons"]) == set(D.MATCHED_REASONS) and st["age_u"] == 0.5
    assert st["n_cartels"] == 24 and st["gate"] == [True, None]
    assert abs(st["mix_plus"]["mean_u"] - 0.5) < 0.04 and abs(st["mix_minus"]["mean_u"] - 0.5) < 0.04


def test_level_stops_when_the_age_does_not_read_one_half():
    s = _stream(12, shift=0.0)
    s["plant_age"] = s["plant_age"] + 1e6                                  # sets built for other ages: a code fault
    with pytest.raises(ValueError, match="code fault"):
        D.matched_level([s], CFG)


def _iv(point, lo, hi):
    return {lv: {"point": point, "lo": lo, "hi": hi} for lv in ("blatant", "moderate", "subtle")}


def _reading(gates=(True, True, True), comp=(0.03, 0.01, 0.05)):
    levels = {lv: {**_level(), "gate": [g, None if g else "coverage"]}
              for lv, g in zip(("blatant", "moderate", "subtle"), gates)}
    claims = {"claim_1": {m: _iv(*comp) for m in D.COMPARISON_A}, "claim_2": {"learner_cheap": _iv(*comp)}}
    shares = {b: {"upper": _iv(0.0, -0.01, 0.01), "lower": _iv(0.0, -0.01, 0.01)} for b in ("curvature", "tgn")}
    return {"levels": levels, "claims": claims, "shares": shares}


def test_first_test_only_raises_nothing_and_says_so():
    res = D.matched_reading(_reading(), None, None, CFG)
    assert res["first"]["readable"] and res["first"]["claims"]["claim_1"]["outcome"] == "established"
    assert res["fresh"] == {"present": False, "readable": False, "why": "not computed"}
    assert res["label"] == D.MATCHED_FIRST_ONLY and res["evidence_against"] == []
    assert res["consistent"]["claim_1"] == "not checked: the fresh reading cannot be read"
    assert res["first"]["shares"]["curvature"] == "null"


def test_an_unreadable_level_makes_the_reading_unreadable():
    res = D.matched_reading(_reading(gates=(True, False, True)), None, None, CFG)
    assert not res["first"]["readable"] and res["first"]["why"] == "cannot be read: moderate: coverage"
    assert res["first"]["claims"]["claim_1"] == "cannot be read: moderate: coverage"
    assert res["consistent"]["claim_1"] is None


def test_evidence_against_comes_only_from_fresh_or_pooled():
    bad = _reading(comp=(-0.05, -0.08, -0.02))
    first_only = D.matched_reading(bad, None, None, CFG)
    assert first_only["first"]["claims"]["claim_1"]["outcome"] == "contradicted"
    assert first_only["evidence_against"] == []
    res = D.matched_reading(_reading(), bad, _reading(), CFG)
    assert "claim_1 (fresh)" in res["evidence_against"] and "claim_1 (pooled)" not in res["evidence_against"]
    assert res["consistent"]["claim_1"] is False and "label" not in res
    unread = D.matched_reading(bad, bad, _reading(gates=(False, True, True)), CFG)
    assert all("pooled" not in e for e in unread["evidence_against"])


def test_consistent_flag():
    res = D.matched_reading(_reading(), _reading(comp=(0.02, -0.01, 0.04)), _reading(), CFG)
    assert res["consistent"]["claim_1"] is True and res["breaking"]["claim_1"] == []
    neg = D.matched_reading(_reading(), _reading(comp=(-0.01, -0.03, 0.01)), _reading(), CFG)
    assert neg["consistent"]["claim_1"] is False and neg["breaking"]["claim_1"]
    off = D.matched_reading(_reading(), _reading(gates=(False, True, True)), _reading(), CFG)
    assert off["consistent"]["claim_1"] == "not checked: the fresh reading cannot be read"


def test_matched_rows_take_the_frames_values(tmp_path):
    from citecurv.eval.learner.records_ring import matched_rows

    n = 3000
    rng = np.random.default_rng(9)
    ids = np.arange(n, dtype=np.int64)
    run = pd.DataFrame({"event_id": ids, "split": np.where(ids < 2900, "test", "val"), "cold_start": ids % 97 == 0,
                        "src_id": [f"s{i}" for i in ids], "dst_id": [f"d{i % 50}" if i < 2800 else "x" for i in ids]})
    truth = pd.DataFrame({"event_id": ids[2000:2060], "group": "age_matched/blatant", "cartel_id": ids[2000:2060] % 7})
    labels = pd.DataFrame({"event_id": [5, 6], "label": [1, 1]})
    cos = pd.DataFrame({"event_id": ids, "score": -rng.uniform(0.8, 0.9, n)})
    age = pd.DataFrame({"event_id": ids, "score": -rng.uniform(-300, 3000, n)})
    slice_ids = {f"d{k}" for k in range(50)}
    out = matched_rows(run, truth, labels, cos, age, r=4, slice_ids=slice_ids, cfg={**CFG, "window_frac": 0.2})
    nat = out["nat"]
    assert not np.isin([5, 6, 0, 2950, 2850], nat["ids"]).any() and not np.isin(truth["event_id"], nat["ids"]).any()
    lv = out["levels"]["blatant"]
    a = age.set_index("event_id")["score"]
    assert np.array_equal(nat["age"], -a.reindex(nat["ids"]).to_numpy())          # negative ages kept as they are
    cs = cos.set_index("event_id")["score"]
    assert np.array_equal(nat["cos"], -cs.reindex(nat["ids"]).to_numpy())          # the cosine sign undone
    assert np.array_equal(lv["plant_cos"], -cs.reindex(lv["plant_ids"]).to_numpy())
    assert np.array_equal(lv["plant_age"], -a.reindex(lv["plant_ids"]).to_numpy())
    assert dict(zip(lv["plant_ids"].tolist(), lv["clusters"])) == {i: f"4:{i % 7}" for i in range(2000, 2060) if i % 97}
    assert out["levels"]["moderate"]["plant_ids"].size == 0


def test_matched_scores_read_total_by_event_id():
    from citecurv.eval.learner.records_ring import matched_scores

    frame = pd.DataFrame({"event_id": [5, 3, 9], "total": [0.5, -1.0, 2.0], "split": "test"})
    got = matched_scores(frame, [9, 4, 3])
    assert got[0] == 2.0 and np.isnan(got[1]) and got[2] == -1.0


# ----------------------------------------------------------------------------- known answers added after the review


def test_window_is_the_ceiling_of_five_percent_of_the_finite_rows():
    """1,010 finite natural rows (W = ceil(50.5) = 51) and 30 rows with no age. The younger side of p (age 500.5) holds
    ages 450 to 500 only when W is 51: 24 rows below p's cosine among ages 451 to 500 and age 450 below make the 25;
    with W 50 the side is short, and with W 52 or more age 449 (the nearest below) enters the set."""
    q = CFG["quad"]
    age = np.r_[np.arange(1.0, 1011.0), np.full(30, np.nan)]
    cos = np.full(len(age), np.nan)
    cos[:448] = 0.8496                                                 # ages 1 to 448: below, near
    cos[448] = 0.8499                                                  # age 449: nearest below
    cos[449] = 0.8490                                                  # age 450: below
    young = np.arange(450, 500)                                       # ages 451 to 500
    cos[young[:24]] = 0.8450 + np.arange(24) * 1e-5
    cos[young[24:]] = 0.8550 + np.arange(26) * 1e-5
    older = np.arange(500, 1010)                                      # ages 501 to 1010
    cos[older] = np.where(np.arange(len(older)) % 2 == 0, 0.8460, 0.8540) + np.arange(len(older)) * 1e-6
    cos[1010:] = 0.85
    ids = np.arange(len(age), dtype=np.int64)
    sets, reason = D.matched_sets(cos, age, np.array([0.85]), np.array([500.5]), CFG, nat_ids=ids)
    assert reason[0] == "covered"
    below = np.sort(sets[0][:q])
    assert np.array_equal(below, np.sort(np.r_[449, young[:24]]))   # index 449 is the row of age 450
    assert not np.isin(448, sets[0])


def test_interval_is_the_2_5_and_97_5_percentiles_of_the_cluster_draws():
    rng = np.random.default_rng(13)
    v, cl = rng.random(200), rng.integers(0, 17, 200)
    mean, se, lo, hi = D.matched_mean(v, cl, CFG)
    labs, inv = np.unique(cl, return_inverse=True)
    s, k = np.bincount(inv, weights=v), np.bincount(inv).astype(float)
    idx = np.random.default_rng(CFG["seed"]).integers(0, len(labs), size=(CFG["n_draws"], len(labs)))
    b = s[idx].sum(1) / k[idx].sum(1)
    want_lo, want_hi = np.percentile(b, [2.5, 97.5])
    assert (lo, hi) == (want_lo, want_hi) and se == b.std(ddof=1) and mean == v.mean()


def test_cluster_labels_follow_the_covered_rows():
    nc, na, ids, pc, pa = _world(14, n_p=40)
    pc[[0, 2, 5]] = np.nan                                             # three uncovered rows
    sets, _ = _sets(nc, na, ids, pc, pa)
    ok = sets[:, 0] >= 0
    labels = np.array([f"u{i}" if not ok[i] else ("a" if i % 2 else "b") for i in range(len(pc))])
    res = D.matched_delta(sets, nc, nc, pc, pc, labels, CFG)
    assert res["n_clusters"] == 2 and res["n_rows"] == int(ok.sum())
    st = D.matched_level([{"sets": sets, "reason": _sets(nc, na, ids, pc, pa)[1], "nat_cos": nc, "nat_age": na,
                           "plant_cos": pc, "plant_age": pa, "clusters": labels}], CFG)
    assert st["n_cartels"] == 2


def test_caliper_holds_on_the_upper_side():
    rng = np.random.default_rng(15)
    n = 2000
    age = rng.permutation(n).astype(float)
    cos = np.where(np.arange(n) % 2 == 0, rng.uniform(0.840, 0.8499, n), rng.uniform(0.8611, 0.90, n))
    ids = np.arange(n, dtype=np.int64)
    _, reason = D.matched_sets(cos, age, np.array([0.85]), np.array([1000.5]), {**CFG, "window_frac": 0.3},
                               nat_ids=ids)
    assert reason[0] == "younger_above"                               # rows above exist, none within 0.01


def test_no_cosine_comes_before_no_age():
    nc, na, ids, _, _ = _world(16, n_p=3)
    _, reason = _sets(nc, na, ids, np.array([np.nan, np.nan, 0.85]), np.array([np.nan, 500.0, np.nan]))
    assert list(reason) == ["no_cosine", "no_cosine", "no_age"]
