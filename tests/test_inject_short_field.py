"""A field whose recipient pool is too small is skipped (K1's stop of 2026-12-22, amendment approved by Maor the same
day: "yes, with the additions"). inject_cartel used to pick a field by its donors alone and raise "not enough eligible older
papers" when the field's remaining papers were fewer than the recipients; it now tries the next field, exactly where
the old code raised, so every planting that finished before is unchanged (pinned below, taken at 24796ef before the
change). Also: the error when every field is short, the per-cartel diagnostics and the ring report of K1."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from citecurv.eval import inject as INJ
from citecurv.eval import inject_run as IR

import test_inject_period as TP
import test_inject_run as TIR

T_LO, T_HI = 19255, 19446  # 2022-09-20 .. 2023-03-30, the learning period's days
stream = TIR.stream

# taken at 24796ef with the injector before the change (scratch pin, 2026-12-22)
OK_SEEDS = [0, 1, 2, 7, 9, 14, 15, 17, 18, 22, 27, 29, 31, 33, 37, 39]
OK_SEEDS_SHA = "f6b6011b6bd0f9b991d57d848940593a8f99c2b0ce551c550988291eaf968561"
AGED_TEST_PERIOD_R1 = "86931a6a6d5cf75f42467288abec56cbdd812fca1ef8c8131fc93d739169827b"
AGED_IN_PERIOD_R10 = "b5ca850844edcddda431abdc6b1ac63102bf81d7c2512f27098b13ba5006c430"


def short_world(tiny_fields=("TINY",), big=True):
    """One large field (3,000 papers, 2018 to 2023) and small fields of 6 papers each, all inside one 60-day window
    in the period and none older: a small field fits 5 donors but not 3 more recipients."""
    rng = np.random.default_rng(0)
    rows = []
    if big:
        for i in range(3000):
            rows.append((f"B{i}", 17532 + int(rng.integers(0, 6 * 365)), "BIG"))
    for name in tiny_fields:
        for i in range(6):
            rows.append((f"{name}{i}", 19266 + 10 * i, name))
    works = pd.DataFrame(rows, columns=["work_id", "t", "field"])
    works["pub_date"] = (pd.Timestamp("1970-01-01") + pd.to_timedelta(works.pop("t"), unit="D")).dt.strftime("%Y-%m-%d")
    works["is_retracted_oa"] = False
    pub = INJ._pub_days(works).to_numpy()
    ids = works["work_id"].to_numpy()
    pool = np.flatnonzero(works["field"].to_numpy() == "BIG") if big else np.arange(len(works))
    src, dst, t = [], [], []
    for _ in range(20000):
        a, b = rng.choice(pool, 2, replace=False)
        if pub[a] > pub[b]:
            src.append(ids[a])
            dst.append(ids[b])
            t.append(int(pub[a]))
    ev = pd.DataFrame({"event_id": np.arange(len(src), dtype=np.int64), "src_id": src, "dst_id": dst,
                       "t": np.array(t, dtype=np.int64)}).sort_values(["t", "event_id"]).reset_index(drop=True)
    return ev, works[INJ._pub_days(works) <= T_HI].reset_index(drop=True)


def cartel(ev, wk, seed, **kw):
    kw.setdefault("size_range", (8, 8))  # 3 recipients, 5 donors
    return INJ.inject_cartel(ev, wk, 1, window_days=96, t_min=T_LO, age_matched=True, recipient_pool=wk,
                             age_ref_days=365, seed=seed, **kw)


def out_sha(res):
    kw = {"index": False, "lineterminator": "\n"}
    rows = res.events[res.events["event_id"].isin(res.truth_event_ids)]
    return hashlib.sha256((rows.to_csv(**kw) + res.cartels.to_csv(**kw)).encode()).hexdigest()


@pytest.fixture(scope="module")
def world():
    return short_world()


def test_a_short_field_is_skipped_for_the_next_one(world):
    # broken (K1, 2026-12-22): the injector stops on a field that fits the donors but not the recipients instead of
    # trying the next field (24 of these 40 seeds stopped before the change)
    ev, wk = world
    moved = [seed for seed in range(40) if seed not in OK_SEEDS]
    assert len(moved) == 24
    for seed in moved:
        assert set(cartel(ev, wk, seed).cartels["field"]) == {"BIG"}


def test_every_planting_that_finished_before_is_unchanged(world, stream):
    # broken: a skip rule that also moves a planting the old injector completed (stored streams would change)
    ev, wk = world
    shas = [out_sha(cartel(ev, wk, seed)) for seed in OK_SEEDS]
    assert hashlib.sha256("".join(shas).encode()).hexdigest() == OK_SEEDS_SHA
    assert TP._sha(TP._plant(stream)) == TP.GOLDEN
    assert TP._sha(TP._plant(stream, r=1, groups=TP.AGED)) == AGED_TEST_PERIOD_R1
    assert TP._sha(TP._plant(stream, r=10, period=TP.PERIOD, groups=TP.AGED)) == AGED_IN_PERIOD_R10


def test_a_forced_short_field_raises_with_the_pool_message(world):
    # broken: the old "not enough eligible older papers" (the pool may hold newer papers too) or "no window holds"
    ev, wk = world
    with pytest.raises(ValueError, match=r"cartel 0: every field with a donor window of 96 days has fewer than 3 "
                                         r"eligible recipient papers left \(1 skipped: TINY; field=TINY\)"):
        cartel(ev, wk, 0, field="TINY")


def test_all_fields_short_raises_with_the_pool_message():
    ev, wk = short_world(("TINY", "SMALL"), big=False)
    with pytest.raises(ValueError, match=r"fewer than 3 eligible recipient papers left \(2 skipped: (SMALL, TINY|"
                                         r"TINY, SMALL); field=None\)"):
        cartel(ev, wk, 0)


def test_no_donor_window_keeps_its_own_message(world):
    ev, wk = world
    with pytest.raises(ValueError, match="no window of 96 days holds 50 eligible papers of one field"):
        cartel(ev, wk, 0, field="TINY", size_range=(50, 50))


def test_diag_records_the_pick_and_changes_nothing(world):
    # broken: diagnostics that draw from the generator (the planting would move) or miss the skipped field
    ev, wk = world
    for seed in (0, 3):
        diag = []
        res = cartel(ev, wk, seed, diag=diag)
        assert out_sha(res) == out_sha(cartel(ev, wk, seed))
        (d,) = diag
        assert d["field"] == res.cartels["field"].iloc[0] and d["n_rec"] == 3 and d["pool"] >= 3
        assert d["skipped_short"] == ([] if seed in OK_SEEDS else ["TINY"])
        assert np.isfinite(d["drawn_age_median"]) and d["drawn_age_median"] > 0


def test_plant_groups_passes_diag_with_group_and_batch(stream):
    diag = []
    p = TP._plant(stream, r=10, period=TP.PERIOD, groups=TP.AGED, diag=diag)
    assert TP._sha(p) == AGED_IN_PERIOD_R10
    assert sorted(d["cartel_id"] for d in diag) == sorted(p.cartels["cartel_id"].unique())
    assert {d["group"] for d in diag} == {f"age_matched/{lv}" for _, lv in TP.AGED}
    assert all(d["batch"] >= 0 for d in diag)


def test_ring_report_per_cartel(stream):
    diag = []
    p = TP._plant(stream, r=10, period=TP.PERIOD, groups=TP.AGED, diag=diag)
    rows = TP._rows(p)
    rep = IR.ring_report(p.cartels, rows, p.truth, stream["works"], diag=diag)
    assert list(rep.columns) == list(IR.RING_COLUMNS)
    assert len(rep) == p.cartels["cartel_id"].nunique()
    assert rep["n_events"].sum() == len(p.truth)
    assert rep["share_rec_before_first_donor"].between(0, 1).all()
    assert (rep["median_cited_age"].dropna() > 0).all()
    assert (rep["pool_at_pick"] >= rep["n_recipients"]).all()
    # the stored test streams have no diagnostics: those columns are empty, the rest are computed the same way
    bare = IR.ring_report(p.cartels, rows, p.truth, stream["works"])
    assert bare[list(IR.DIAG_ONLY)].isna().all().all()
    pd.testing.assert_frame_equal(bare.drop(columns=list(IR.DIAG_ONLY)), rep.drop(columns=list(IR.DIAG_ONLY)))


def test_ring_comparison_lines_up_learning_and_test(stream):
    learn, test = [], []
    for r in (10, 11):
        diag = []
        p = TP._plant(stream, r=r, period=TP.PERIOD, groups=TP.AGED, diag=diag)
        learn.append(IR.ring_report(p.cartels, TP._rows(p), p.truth, stream["works"], diag=diag))
    p = TP._plant(stream, r=0)
    test.append(IR.ring_report(p.cartels, TP._rows(p), p.truth, stream["works"]))
    cmp_ = IR.ring_comparison(pd.concat(learn), pd.concat(test))
    assert set(cmp_["group"]) == {f"age_matched/{lv}" for _, lv in TP.AGED}  # plain test groups left out
    assert set(cmp_["side"]) == {"learning", "test"}
    assert cmp_.loc[cmp_["side"] == "test", "pool_at_pick_median"].isna().all()
    assert (cmp_["n_rings"] > 0).all()


def test_skipped_summary_per_group_and_batch():
    diag = [{"group": "age_matched/subtle", "batch": 0, "skipped_short": ["A"]},
            {"group": "age_matched/subtle", "batch": 0, "skipped_short": []},
            {"group": "age_matched/subtle", "batch": 1, "skipped_short": ["B", "C"]}]
    assert IR.skipped_summary(diag) == {"age_matched/subtle": {"0": 1, "1": 2}}
