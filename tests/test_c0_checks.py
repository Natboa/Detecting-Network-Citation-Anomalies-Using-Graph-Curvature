"""Idea 1 preparation, checks C0-a and C0-b (research-improvements.md, section C0; Maor 2026-12-14): the planted rings
scored by the static text cosine alone and by the no_temporal cell, and paired cartel-clustered intervals of full
against tier1_venue_gini, tier1_rank_avg, no_temporal and text_cosine (citecurv.eval.c0_checks, plus a fixed sign
and a group choice in citecurv.eval.report_s45).

Each test names, in a comment, the broken implementation it catches. The fixtures are the hand-made realisations of
tests/test_report_s45.py (natural rows 0..399, planted rows after them, cartels of three members).
"""

import json

import numpy as np
import pandas as pd
import pytest

from citecurv.eval import ablation as A
from citecurv.eval import c0_checks as C
from citecurv.eval import report_s45 as R45
from citecurv.eval.metrics import ranking_metrics
from test_report_s45 import scored_ids, toy, write_run

AGE = ("plain/moderate",)  # the "chosen groups" of these toy tests (toy() plants plain/blatant and plain/moderate)


# ----------------------------------------------------------------------------- report_s45: fixed sign, chosen groups


def test_injection_record_takes_a_fixed_sign(tmp_path):
    # broken: the sign argument ignored (the validation sign, -1 for this control, used anyway), or applied twice
    x = toy()
    d = write_run(tmp_path, "full_0", x["full"], method="full")
    kw = dict(injection_seed=0, snapshot="stream (causal)")
    val = R45.injection_record("ctl", "control", x["control"], x["truth"], x["labels"], d, **kw)
    fixed = R45.injection_record("ctl", "control", x["control"], x["truth"], x["labels"], d, sign=1, **kw)
    assert val["direction"] == -1 and fixed["direction"] == 1
    for g in ("plain/blatant", "plain/moderate"):
        a = val["groups"][g]["views"]["all"]["test"]["auroc"]
        b = fixed["groups"][g]["views"]["all"]["test"]["auroc"]
        assert a + b == pytest.approx(1.0)  # continuous scores, no NaN: the flipped ranking
    with pytest.raises(ValueError, match="sign"):
        R45.injection_record("ctl", "control", x["control"], x["truth"], x["labels"], d, sign=2, **kw)


def test_cartel_delta_on_chosen_groups_equals_the_full_result():
    # broken: the groups argument ignored (every group computed), or the other groups' planted rows dropped from the
    # truth so they enter the chosen group's view as negatives (the delta then differs from the full run's)
    xs = [toy(r) for r in range(2)]
    pairs = {x["r"]: (x["full"], x["nocurv"]) for x in xs}
    args = (pairs, {x["r"]: x["truth"] for x in xs}, {x["r"]: x["cartels"] for x in xs}, xs[0]["labels"])
    ev = {x["r"]: x["events"] for x in xs}
    every = R45.cartel_delta(*args, events_by_r=ev, n_draws=30, seed=3)
    some = R45.cartel_delta(*args, events_by_r=ev, n_draws=30, seed=3, groups=AGE)
    assert set(some) == set(AGE) and set(every) == {"plain/blatant", "plain/moderate"}
    assert json.dumps(some[AGE[0]], sort_keys=True) == json.dumps(every[AGE[0]], sort_keys=True)
    with pytest.raises(ValueError, match="no planted group"):
        R45.cartel_delta(*args, events_by_r=ev, n_draws=5, groups=("age_matched/blatant",))


# ----------------------------------------------------------------------------- c0_checks: small parts


def test_text_cosine_frame_ranks_low_cosine_first():
    # broken: the cosine passed as is (high = suspicious), NaN turned into a number, or rows lost
    cos = pd.DataFrame({"event_id": [3, 1, 2, 9], "cosine": [0.9, 0.1, np.nan, 0.5]})
    f = C.text_cosine_frame(cos)
    assert list(f.columns) == ["event_id", "score"]
    assert f["event_id"].tolist() == [3, 1, 2, 9]
    assert f["score"].iloc[[0, 1, 3]].tolist() == [-0.9, -0.1, -0.5] and np.isnan(f["score"].iloc[2])
    with pytest.raises(ValueError, match="duplicate"):
        C.text_cosine_frame(pd.concat([cos, cos.iloc[:1]]))


def test_same_scored_rows_gate(tmp_path):
    # broken: the gate compares row counts only, or reads every row instead of the scored test rows
    x = toy()
    a = write_run(tmp_path, "full_0", x["full"], method="full")
    b = write_run(tmp_path / "b", "no_temporal_0", x["nocurv"], method="no_temporal")
    assert C.same_scored_rows(b, a)["status"] == "PASS"
    moved = x["nocurv"].copy()
    i = moved.index[(moved["split"] == "test") & ~moved["cold_start"]][0]
    j = moved.index[moved["cold_start"]][0]
    moved.loc[[i, j], "cold_start"] = [True, False]  # same count, other rows
    c = write_run(tmp_path / "c", "no_temporal_0", moved, method="no_temporal")
    g = C.same_scored_rows(c, a)
    assert g["status"] == "FAIL" and g["value"]["only_in_a"] == 1 and g["value"]["only_in_b"] == 1


def test_same_overlap_gate():
    # broken: compared without sorting by event id, NaN != NaN counted as a difference, or extra rows ignored
    a = pd.DataFrame({"event_id": [1, 2, 3], "overlap": [0.5, np.nan, 0.2], "n_shared": [1, 0, 2]})
    b = pd.DataFrame({"event_id": [3, 1, 2], "overlap": [0.2, 0.5, np.nan]})
    assert C.same_overlap(a, b)["status"] == "PASS"
    assert C.same_overlap(a, b.assign(overlap=[0.2, 0.5, 0.0]))["status"] == "FAIL"
    assert C.same_overlap(a, b.iloc[:2])["status"] == "FAIL"


# ----------------------------------------------------------------------------- the runner


def c0_folder(root, x, *, nt_scores=None):
    """One realisation laid out as on Drive: planted truth and the D3 cells under s45/inj<r>/, the no_temporal cell
    and the text cosine frame under c0/inj<r>/."""
    r = x["r"]
    s45 = root / "s45" / f"inj{r}"
    s45.mkdir(parents=True, exist_ok=True)
    x["truth"].to_parquet(s45 / "truth.parquet")
    x["cartels"].to_parquet(s45 / "cartels.parquet")
    full = write_run(s45, "full_0", x["full"], method="full", level=f"inj{r}", r=r)
    c0 = root / "c0" / f"inj{r}"
    nt = write_run(c0, "no_temporal_0", x["nocurv"] if nt_scores is None else nt_scores, method="no_temporal",
                   level=f"inj{r}", r=r)
    rng = np.random.default_rng(50 + r)
    ids = x["events"]["event_id"].to_numpy()
    cos = rng.uniform(size=len(ids))
    cos[ids >= 100000] -= 0.5  # planted pairs look unrelated: low cosine
    cos[::11] = np.nan
    (c0 / "scores").mkdir(parents=True, exist_ok=True)
    C.text_cosine_frame(pd.DataFrame({"event_id": ids, "cosine": cos})).to_parquet(c0 / "scores" / "text_cosine.parquet")
    tier = x["control"].assign(score=-x["control"]["score"])
    tier.to_parquet(s45 / "tier1_venue_gini.parquet")
    return {"r": r, "planted": str(s45), "cells": {"full": str(full), "no_temporal": str(nt)},
            "frames": {"text_cosine": {"path": str(c0 / "scores" / "text_cosine.parquet"), "family": "control",
                                       "sign": 1, "snapshot": "stream (causal)"},
                       "tier1_venue_gini": {"path": str(s45 / "tier1_venue_gini.parquet"), "family": "tier1",
                                            "neutral": 0.0, "snapshot": "stream (causal)"}}}


def c0_spec(tmp_path, xs, **kw):
    xs[0]["labels"].to_parquet(tmp_path / "labels.parquet")
    return {"out": str(tmp_path / "c0"), "labels": str(tmp_path / "labels.parquet"), "n_draws": 12, "seed": 0,
            "realisations": [c0_folder(tmp_path, x) for x in xs], "record_cells": ["no_temporal"],
            "record_frames": ["text_cosine"], "delta_groups": list(AGE),
            "deltas": [["full", "tier1_venue_gini"], ["full", "no_temporal"], ["full", "text_cosine"]], **kw}


def test_run_c0_writes_records_and_deltas(tmp_path):
    # broken: records missing for a realisation, the text cosine ranked by the validation sign instead of the fixed
    # one, deltas over every group, or nothing written under out/runs/
    xs = [toy(r, n_cartels=10) for r in range(2)]
    spec = c0_spec(tmp_path, xs)
    recs = C.run_c0(spec)
    inj = {(r["method"], r["tags"]["injection_seed"]) for r in recs if r["kind"] == "injection"}
    assert inj == {(m, r) for m in ("no_temporal", "text_cosine") for r in (0, 1)}
    tc = [r for r in recs if r["kind"] == "injection" and r["method"] == "text_cosine"]
    assert all(r["direction"] == 1 and r["validation_direction"] in (1, -1) for r in tc)
    deltas = [r for r in recs if r["tags"]["group"] == "injection_delta"]
    assert sorted(r["method"] for r in deltas) == ["full - no_temporal", "full - text_cosine",
                                                    "full - tier1_venue_gini"]
    assert all(set(r["groups"]) == set(AGE) and r["realisations"] == [0, 1] for r in deltas)
    for name in ("no_temporal_inj0", "text_cosine_inj1", "report_injection_delta_full__no_temporal__scored"):
        assert (tmp_path / "c0" / "runs" / name / "metrics.json").is_file()
    # the text cosine's interval uses the fixed sign: equal to cartel_delta on the sign-1 frame
    full = {x["r"]: x["full"] for x in xs}
    tcf = {x["r"]: pd.read_parquet(spec["realisations"][i]["frames"]["text_cosine"]["path"]) for i, x in enumerate(xs)}
    pairs = {r: (full[r], R45.as_scores_frame(full[r], tcf[r], sign=1, nan_rule="last")) for r in full}
    want = R45.cartel_delta(pairs, {x["r"]: x["truth"] for x in xs}, {x["r"]: x["cartels"] for x in xs},
                            xs[0]["labels"], events_by_r={x["r"]: x["events"] for x in xs}, n_draws=12, seed=0,
                            groups=AGE)
    got = next(r for r in deltas if r["method"] == "full - text_cosine")["groups"]
    assert got[AGE[0]]["all"]["auroc"]["delta"] == pytest.approx(want[AGE[0]]["all"]["auroc"]["delta"])


def test_run_c0_reuses_its_records_on_rerun(tmp_path, monkeypatch):
    # broken: a second call (the notebook calls run_c0 twice, the second with more methods) recomputes everything
    xs = [toy(r, n_cartels=10) for r in range(2)]
    spec = c0_spec(tmp_path, xs)
    first = C.run_c0({**spec, "record_cells": [], "deltas": spec["deltas"][::2]})
    assert {r["method"] for r in first} == {"text_cosine", "full - tier1_venue_gini", "full - text_cosine"}
    calls = []
    real_ir, real_cd = R45.injection_record, R45.cartel_delta
    monkeypatch.setattr(C, "injection_record", lambda *a, **k: calls.append(a[0]) or real_ir(*a, **k))
    monkeypatch.setattr(C, "cartel_delta", lambda *a, **k: calls.append("delta") or real_cd(*a, **k))
    again = C.run_c0(spec)
    assert calls == ["no_temporal", "no_temporal", "delta"]  # only what the first call had not made
    assert len(again) == len(first) + 3


def test_run_c0_refuses_a_cell_whose_rows_differ_from_full(tmp_path):
    # broken: a no_temporal run with other scored rows than full (another cold-start rule, another stream) is read
    # anyway, so its AUROC is not on the rows of injection_main.csv
    xs = [toy(0, n_cartels=10)]
    spec = c0_spec(tmp_path, xs)
    moved = xs[0]["nocurv"].copy()
    i = moved.index[(moved["split"] == "test") & ~moved["cold_start"]][:3]
    moved.loc[i, "cold_start"] = True
    spec["realisations"] = [c0_folder(tmp_path, xs[0], nt_scores=moved)]
    with pytest.raises(ValueError, match="scored rows"):
        C.run_c0(spec)


def test_c0_tables_hold_the_new_methods(tmp_path):
    # broken: the tables of the new records raise, lose a method, or leave out the intervals
    xs = [toy(r, n_cartels=10) for r in range(2)]
    recs = C.run_c0(c0_spec(tmp_path, xs))
    t = C.c0_tables(recs)
    im, idl = t["injection_main"], t["injection_delta"]
    assert set(im["method"]) == {"no_temporal", "text_cosine"}
    assert set(im.loc[im["method"] == "text_cosine", "direction"]) == {"1"}
    assert set(idl["comparison"]) == {"full - tier1_venue_gini", "full - no_temporal", "full - text_cosine"}
    assert set(idl["cartel group"]) == set(AGE) and set(idl["metric"]) == {"AUROC", "AP"}
    paths = C.write_c0_tables(t, tmp_path / "tables")
    assert {p.name for p in paths} == {"injection_main_c0.csv", "injection_delta_c0.csv"}
    back = pd.read_csv(tmp_path / "tables" / "injection_delta_c0.csv")
    assert len(back) == len(idl)


# ----------------------------------------------------------------------------- no_temporal on an injected stream


from test_inject_cells import _coupling, cfg_small, fake_tgn, setup  # noqa: E402,F401  (setup is a fixture)
from citecurv.eval import inject_run as IR  # noqa: E402


def test_no_temporal_runs_on_an_injected_stream_without_tgn_outputs(setup, tmp_path):
    # broken: the no_temporal cell needs the TGN arrays (the C0 cell passes none, to keep the run cheap), its
    # injected run fits other objects than its base run, it scores other rows than full, or the TGN arrays it is
    # said to ignore change its scores
    host = {"cpu": "test-cpu"}
    kw = dict(context=setup["ctx"], cfg=cfg_small(), tags={"commit": "t", "host": host})
    nat, ps = setup["natural"], setup["planted"]
    base = IR.run_base_cells({**setup["data"], "events": nat}, {}, tmp_path / "base",
                             coupling=_coupling(nat, setup["ctx"]), cells=("no_temporal",), **kw)
    cp = _coupling(ps.events, setup["ctx"])
    IR.run_injected_cells(ps, setup["data"], {}, tmp_path / "c0", coupling=cp, cells=("no_temporal",), **kw)
    IR.run_injected_cells(ps, setup["data"], fake_tgn(ps.events), tmp_path / "s45", coupling=cp,
                          cells=("full", "no_temporal"), **kw)
    nt = tmp_path / "c0" / "inj0" / "runs" / "no_temporal_0"
    assert IR.injected_calibration(nt, base / "runs" / "no_temporal_0")["status"] == "PASS"
    assert C.same_scored_rows(nt, tmp_path / "s45" / "inj0" / "runs" / "full_0")["status"] == "PASS"
    a = pd.read_parquet(nt / "scores.parquet")
    b = pd.read_parquet(tmp_path / "s45" / "inj0" / "runs" / "no_temporal_0" / "scores.parquet")
    pd.testing.assert_frame_equal(a, b)
    s = a.set_index("event_id")
    assert np.isfinite(s.loc[ps.truth["event_id"], "total"].dropna()).all()


def test_side_by_side_puts_new_rows_beside_the_old_table():
    # broken: the old and new rows mixed up, another view or row part read, or a group column missing
    def row(m, g, view, rows, auroc):
        return {"method": m, "cartel group": g, "view": view, "rows": rows, "AUROC": auroc, "AP": "0.001 ± 0.000"}

    old = pd.DataFrame([row("full", "age_matched/blatant", "primary", "scored", "0.780 ± 0.080"),
                        row("full", "age_matched/blatant", "all", "scored", "0.700 ± 0.010"),
                        row("full", "age_matched/subtle", "primary", "scored", "0.831 ± 0.009"),
                        row("xgboost", "age_matched/blatant", "primary", "scored", "0.620 ± 0.043"),
                        row("full", "age_matched/blatant", "primary", "cold", "0.300 ± 0.010")])
    new = pd.DataFrame([row("text_cosine", "age_matched/blatant", "primary", "scored", "0.790 ± 0.020"),
                        row("text_cosine", "age_matched/subtle", "primary", "scored", "0.700 ± 0.020")])
    t = C.side_by_side(old, new, methods=["full", "text_cosine"], groups=["age_matched/blatant", "age_matched/subtle"])
    assert list(t.columns) == ["method", "source", "age_matched/blatant", "age_matched/subtle"]
    assert t["method"].tolist() == ["full", "text_cosine"]
    assert t["source"].tolist() == ["results/s44_s45_2026-11", "C0 run"]
    assert t.iloc[0, 2] == "0.780 ± 0.080" and t.iloc[1, 3] == "0.700 ± 0.020"
    ap = C.side_by_side(old, new, methods=["xgboost"], groups=["age_matched/blatant"], metric="AP")
    assert ap.iloc[0, 2] == "0.001 ± 0.000"


# ----------------------------------------------------------------------------- review fixes (Fable, 2026-12-14)


def test_same_scored_rows_gate_also_holds_the_cold_test_rows(tmp_path):
    # broken: only the scored rows compared, so a run with other cold test rows (its "cold" line then ranks other
    # rows than full's) passes
    x = toy()
    a = write_run(tmp_path, "full_0", x["full"], method="full")
    other = x["nocurv"].copy()
    j = other.index[(other["split"] == "test") & other["cold_start"]][0]
    other.loc[j, "split"] = "val"  # the scored test rows stay the same; one cold test row leaves the test part
    b = write_run(tmp_path / "b", "no_temporal_0", other, method="no_temporal")
    g = C.same_scored_rows(b, a)
    assert g["status"] == "FAIL" and g["value"]["only_in_a"] == 0 and g["value"]["only_in_b"] == 0
    assert g["value"]["cold_only_in_a"] == 0 and g["value"]["cold_only_in_b"] == 1


def test_run_c0_recomputes_a_record_made_with_other_settings(tmp_path, monkeypatch):
    # broken: a record left by an earlier call with other draws, seed or groups is reused under the same name
    xs = [toy(r, n_cartels=10) for r in range(2)]
    spec = c0_spec(tmp_path, xs)
    first = C.run_c0(spec)
    calls = []
    real_ir, real_cd = R45.injection_record, R45.cartel_delta
    monkeypatch.setattr(C, "injection_record", lambda *a, **k: calls.append(a[0]) or real_ir(*a, **k))
    monkeypatch.setattr(C, "cartel_delta", lambda *a, **k: calls.append(k["n_draws"]) or real_cd(*a, **k))
    again = C.run_c0({**spec, "n_draws": 7})
    assert calls == [7, 7, 7]                      # the three intervals again; the injection records are kept
    d0 = next(r for r in first if r["method"] == "full - no_temporal")
    d1 = next(r for r in again if r["method"] == "full - no_temporal")
    assert d0["params"]["n_draws"] == 12 and d1["params"]["n_draws"] == 7
    assert d1["groups"][AGE[0]]["all"]["n_draws"] == 7
    calls.clear()
    C.run_c0({**spec, "n_draws": 7, "delta_groups": None})
    assert calls == [7, 7, 7]                      # other groups: made again
    calls.clear()
    C.run_c0({**spec, "n_draws": 7, "delta_groups": None})
    assert calls == []                             # same settings: reused


def test_c0_table_shows_the_direction_the_validation_rows_would_have_chosen(tmp_path):
    # broken: the unused validation sign of the text cosine stays in a file on Drive and never reaches the table
    xs = [toy(r, n_cartels=10) for r in range(2)]
    recs = C.run_c0(c0_spec(tmp_path, xs))
    im = C.c0_tables(recs)["injection_main"]
    col = "validation direction (not used)"
    want = ", ".join(sorted({str(r["validation_direction"]) for r in recs if r["method"] == "text_cosine"}))
    assert set(im.loc[im["method"] == "text_cosine", col]) == {want} and want
    assert set(im.loc[im["method"] == "no_temporal", col]) == {""}


def test_run_report_refuses_a_fixed_sign(tmp_path):
    # broken: run_report (D4) takes a frame spec with a fixed sign and gives the record the validation sign and
    # the interval the fixed one, two directions for one method
    from test_report_s45 import report_spec

    xs = [toy(r, n_cartels=10) for r in range(2)]
    spec = report_spec(tmp_path, xs)
    spec["realisations"][0]["frames"]["dst_age"]["sign"] = 1
    with pytest.raises(ValueError, match="fixed sign"):
        R45.run_report(spec)


def test_anchor_check_compares_the_known_rows_with_d4s_tables(tmp_path):
    # broken: the anchor passes although a known number differs (the C0 run's rows, views or draws are then not
    # D4's), compares nothing and still passes, or misses a row that D4's table has
    xs = [toy(r, n_cartels=10) for r in range(2)]
    spec = c0_spec(tmp_path, xs, record_cells=["full"], deltas=[["full", "tier1_venue_gini"]])
    new = C.c0_tables(C.run_c0(spec))
    d4 = C.c0_tables(C.run_c0({**spec, "out": str(tmp_path / "d4"), "delta_groups": None}))  # D4: every group
    C.write_c0_tables(d4, tmp_path / "old")
    old_main = pd.read_csv(tmp_path / "old" / "injection_main_c0.csv")
    old_delta = pd.read_csv(tmp_path / "old" / "injection_delta_c0.csv")
    kw = dict(groups=AGE, comparison="full - tier1_venue_gini")
    g = C.anchor_check(old_main, old_delta, new, **kw)
    assert g["status"] == "PASS" and g["value"]["differs"] == []
    assert g["value"]["main_rows"] == len(old_main[old_main["method"] == "full"]) > 0
    assert g["value"]["delta_rows"] == 2          # AUROC and AP of the one group, view "all"
    bad = old_delta.copy()
    i = bad.index[(bad["cartel group"] == AGE[0]) & (bad["metric"] == "AUROC")][0]
    bad.loc[i, "lo"] += 1e-6
    g = C.anchor_check(old_main, bad, new, **kw)
    assert g["status"] == "FAIL" and len(g["value"]["differs"]) == 1 and "lo" in g["value"]["differs"][0]
    bad = old_main.copy()
    j = bad.index[bad["method"] == "full"][0]
    bad.loc[j, "AUROC"] = "0.999 ± 0.000"
    g = C.anchor_check(bad, old_delta, new, **kw)
    assert g["status"] == "FAIL" and "AUROC" in g["value"]["differs"][0]
    assert C.anchor_check(old_main[old_main["method"] != "full"], old_delta, new, **kw)["status"] == "FAIL"
    assert C.anchor_check(old_main, old_delta[old_delta["comparison"] != kw["comparison"]], new, **kw)["status"] == "FAIL"
    fewer = {"injection_main": new["injection_main"].iloc[1:], "injection_delta": new["injection_delta"]}
    g = C.anchor_check(old_main, old_delta, fewer, **kw)
    assert g["status"] == "FAIL" and "missing" in g["value"]["differs"][0]
