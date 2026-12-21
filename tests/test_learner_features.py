"""The combined learner's feature table (plan 2026-12-15 idea 1, Task 3; rulings R3, R5, R14, R18, R26).

The mini fixture (tests/fixtures/mini_stream) with one row added: a citation of a work made before that work's own
first reference row, so cited_age_days must be NaN there (ruling R5). run_scores come from one run_pipeline of the
`full` cell in static mode (closed-form orc_dir, static embeddings), as in tests/test_pipeline_integration.py.
"""

import numpy as np
import pandas as pd
import pytest

from citecurv.curvature.overlap import reference_overlap
from citecurv.curvature.screen import forman_screen
from citecurv.data.synthetic import load_fixture
from citecurv.eval.baselines import tier1_stats as t1
from citecurv.eval.baselines import tier2_xgb as t2
from citecurv.eval.controls import counting_controls
from citecurv.eval.learner import features as F
from citecurv.pipeline import _canonical_events, run_pipeline

from test_pipeline_integration import FakeORC, cfg_small

EARLY_ID = 10_000  # the added row's event id


def _early_events(fx):
    """The fixture's events plus one row X -> W at a day before W's first reference row."""
    ev = fx["events"]
    first = ev.groupby("src_id")["t"].min()
    w = first[first > first.min() + 60].index[0]  # a citing work whose first reference day is not the earliest
    t_w = int(first[w])
    x = ev.loc[(ev["t"] < t_w - 10) & (ev["src_id"] != w), "src_id"].iloc[-1]
    t_x = int(ev.loc[ev["src_id"] == x, "t"].iloc[0])
    row = pd.DataFrame({"event_id": [EARLY_ID], "src_id": [x], "dst_id": [w], "t": [t_x]})
    return _canonical_events(pd.concat([ev, row], ignore_index=True)), t_x


def _run(events, fx, cutoff):
    return run_pipeline(events, fx["works"], embeddings=fx["embeddings"], event_labels=fx["event_labels"],
                        cutoff=cutoff, variant="full", seed=0, cfg=cfg_small(), orc_fn=FakeORC()).scores


@pytest.fixture(scope="module")
def fx():
    return load_fixture()


@pytest.fixture(scope="module")
def setup(fx):
    ev, t_early = _early_events(fx)
    cutoff = int(fx["meta"]["t_min"]) - 1
    scores = _run(ev, fx, cutoff)
    coupling = reference_overlap(ev, context=None)
    table = F.build_table(ev, fx["works"], scores, context=None, coupling=coupling, embeddings=fx["embeddings"])
    return {"events": ev, "scores": scores, "coupling": coupling, "table": table, "cutoff": cutoff,
            "t_early": t_early}


def test_columns_and_order(setup):
    tab, ev = setup["table"], setup["events"]
    assert list(tab.columns) == [*F.KEYS, *F.FEATURES]
    assert len(F.FEATURES) == 17 and len(set(F.FEATURES)) == 17
    assert list(tab["event_id"]) == list(ev.sort_values(["t", "event_id"])["event_id"])
    sizes = {k: len(v) for k, v in F.FEATURE_SETS.items()}
    assert sizes == {"full": 17, "cheap": 11, "tier2": 8, "no_curv": 13, "no_curv_core": 14, "no_tgn": 15,
                     "no_tgn_core": 16}
    for name, feats in F.FEATURE_SETS.items():
        assert set(feats) <= set(F.FEATURES), name
        assert list(feats) == [f for f in F.FEATURES if f in feats] or name == "tier2", name


def test_ablation_sets_by_source():
    src = F.FEATURE_SOURCES
    assert set(src) == set(F.FEATURES)
    assert not any("tgn" in src[f] for f in F.FEATURE_SETS["no_tgn"])
    assert not any("curvature" in src[f] for f in F.FEATURE_SETS["no_curv"])
    assert {"tgn", "curvature"} <= src["s_curvdyn"]
    assert set(F.FEATURE_SETS["no_curv_core"]) == set(F.FEATURE_SETS["no_curv"]) | {"s_curvdyn"}
    assert set(F.FEATURE_SETS["no_tgn_core"]) == set(F.FEATURE_SETS["no_tgn"]) | {"s_curvdyn"}
    assert set(F.FEATURE_SETS["cheap"]) == set(F.CHEAP)
    assert set(F.TIER2) <= set(F.CHEAP)


def test_each_feature_equals_its_source(fx, setup):
    tab, ev, sc = setup["table"].set_index("event_id"), setup["events"], setup["scores"].set_index("event_id")
    ids = ev["event_id"].to_numpy()

    def same(col, want):
        np.testing.assert_array_equal(tab.loc[ids, col].to_numpy(dtype=float), np.asarray(want, dtype=float), col)

    for c in ("s_embed", "s_geom", "s_curvdyn", "s_temp"):
        same(c, sc.loc[ids, c])
    assert (tab.loc[ids, "split"].to_numpy() == sc.loc[ids, "split"].to_numpy()).all()
    assert (tab.loc[ids, "cold_start"].to_numpy() == sc.loc[ids, "cold_start"].to_numpy()).all()
    in_slice = ev["dst_id"].isin(set(fx["works"]["work_id"])).to_numpy()
    assert (tab.loc[ids, "dst_in_slice"].to_numpy() == in_slice).all()
    assert tab["dst_in_slice"].dtype == bool
    ctl = {k: v.set_index("event_id")["score"] for k, v in counting_controls(ev, None, setup["coupling"]).items()}
    same("overlap_share", -ctl["coupling_share"].loc[ids])
    same("cited_ref_count", ctl["cited_ref_count"].loc[ids])
    same("citing_ref_count", ctl["citing_ref_count"].loc[ids])
    age = -ctl["dst_age"].loc[ids].to_numpy()
    nonneg = ~(age < 0)
    np.testing.assert_array_equal(tab.loc[ids, "cited_age_days"].to_numpy()[nonneg], age[nonneg])
    deg = t2.degree_features(ev)
    for c in t2.DEGREE_FEATURES:
        same(c, deg[c])
    t1f = t1.compute_features(ev, fx["works"], None)
    for c in ("venue_gini", "burst_z", "ref_overlap"):
        same(c, t1f[c])
    same("emb_cosine", t2.embedding_cosine(ev, fx["embeddings"]))
    scr = forman_screen(ev, unknown_without_refs=True, context=None).set_index("event_id")
    same("forman_f", scr.loc[ids, "forman"])
    # forman_f = 2 - in-degree of the citing work - reference count of the cited work, where known
    scr_d = forman_screen(ev, context=None, return_degrees=True).set_index("event_id")
    known = np.isfinite(tab.loc[ids, "forman_f"].to_numpy())
    np.testing.assert_array_equal(tab.loc[ids, "forman_f"].to_numpy()[known],
                                  (2 - scr_d.loc[ids, "in_deg_src"] - tab.loc[ids, "cited_ref_count"]).to_numpy()[known])


def test_age_before_first_day_is_nan(setup):
    tab = setup["table"].set_index("event_id")
    assert np.isnan(tab.loc[EARLY_ID, "cited_age_days"])
    ctl = counting_controls(setup["events"], None, setup["coupling"])["dst_age"].set_index("event_id")["score"]
    assert -ctl.loc[EARLY_ID] < 0  # the stored control keeps its negative age (it is not changed)
    assert (tab["cited_age_days"].dropna() >= 0).all()


def test_table_is_causal(fx, setup):
    ev, tab, cutoff = setup["events"], setup["table"], setup["cutoff"]
    days = np.sort(ev.loc[ev["t"] > cutoff, "t"].unique())
    T = int(days[len(days) // 2])
    assert setup["t_early"] <= T  # the cut stream still holds the row cited before its cited work's first day
    cut = ev[ev["t"] <= T].reset_index(drop=True)
    sc = _run(cut, fx, cutoff)
    tab_cut = F.build_table(cut, fx["works"], sc, context=None, coupling=reference_overlap(cut, context=None),
                            embeddings=fx["embeddings"])
    want = tab[tab["t"] <= T].reset_index(drop=True)
    assert len(want) == len(tab_cut) < len(tab)
    pd.testing.assert_frame_equal(tab_cut, want, check_exact=False, rtol=0, atol=1e-12)


def test_missing_text_or_venue_raises(fx, setup):
    kw = dict(context=None, coupling=setup["coupling"])
    with pytest.raises(ValueError, match="embeddings"):
        F.build_table(setup["events"], fx["works"], setup["scores"], **kw)
    with pytest.raises(ValueError, match="venue_id"):
        F.build_table(setup["events"], fx["works"].drop(columns="venue_id"), setup["scores"],
                      embeddings=fx["embeddings"], **kw)
    cos = pd.DataFrame({"event_id": setup["events"]["event_id"], "cosine": 0.25})
    t = F.build_table(setup["events"], fx["works"], setup["scores"], cosine=cos, **kw)
    assert (t["emb_cosine"] == 0.25).all()
    with pytest.raises(ValueError, match="cosine"):
        F.build_table(setup["events"], fx["works"], setup["scores"], cosine=cos.iloc[1:], **kw)


def test_mismatched_inputs_raise(fx, setup):
    ev = setup["events"]
    kw = dict(context=None, embeddings=fx["embeddings"])
    other = reference_overlap(ev.iloc[:-5], context=None)
    with pytest.raises(ValueError, match="coupling"):
        F.build_table(ev, fx["works"], setup["scores"], coupling=other, **kw)
    with pytest.raises(ValueError, match="run_scores"):
        F.build_table(ev, fx["works"], setup["scores"].iloc[1:], coupling=setup["coupling"], **kw)


def test_same_as_stored_can_fail(setup):
    tab, ev = setup["table"], setup["events"]
    ctl = counting_controls(ev, None, setup["coupling"])
    cos = pd.DataFrame({"event_id": tab["event_id"], "cosine": tab["emb_cosine"]})
    stored = {k: ctl[k] for k in ("dst_age", "cited_ref_count", "citing_ref_count")}
    g = F.same_as_stored(tab, coupling=setup["coupling"], cosine=cos, controls=stored)
    assert g["status"] == "PASS", g["value"]
    assert g["value"]["n_cited_age_nan"] >= 1
    moved = setup["coupling"].copy()
    i = int(np.flatnonzero(np.isfinite(moved["overlap"].to_numpy()))[0])
    moved.loc[moved.index[i], "overlap"] += 1e-6
    assert F.same_as_stored(tab, coupling=moved)["status"] == "FAIL"
    one_nan = setup["coupling"].copy()
    one_nan.loc[one_nan.index[i], "overlap"] = np.nan  # a NaN on one side only is a difference
    g = F.same_as_stored(tab, coupling=one_nan)
    assert g["status"] == "FAIL" and g["value"]["overlap_share"]["n_differ"] == 1
    c2 = cos.copy()
    c2.loc[c2.index[np.flatnonzero(np.isfinite(c2["cosine"].to_numpy()))[0]], "cosine"] += 1e-6
    assert F.same_as_stored(tab, cosine=c2)["status"] == "FAIL"
    for name in stored:
        s2 = stored[name].copy()
        j = int(np.flatnonzero(np.isfinite(s2["score"].to_numpy()) & (s2["event_id"] != EARLY_ID).to_numpy())[0])
        s2.loc[s2.index[j], "score"] += 1e-6
        assert F.same_as_stored(tab, controls={name: s2})["status"] == "FAIL", name
    with pytest.raises(ValueError):
        F.same_as_stored(tab)  # nothing to compare


def test_nan_features_stay_nan(setup):
    tab = setup["table"]
    no_refs = tab["cited_ref_count"].isna()
    assert no_refs.any()
    assert tab.loc[no_refs, "overlap_share"].isna().all() and tab.loc[no_refs, "forman_f"].isna().all()
    assert len(tab) == len(setup["events"])


def test_val_rows_holds_no_other_split(setup):
    v = F.val_rows(setup["table"])
    assert len(v) and (v["split"] == "val").all()
    assert len(v) == int((setup["table"]["split"] == "val").sum())


def test_code_record_names_seven_files(tmp_path):
    import shutil
    from pathlib import Path

    repo = Path(F.__file__).resolve().parents[4]
    rec = F.code_record(repo)
    assert set(rec) == set(F.CODE_FILES) and len(rec) == 7
    assert all(len(v) == 64 for v in rec.values())
    for rel in F.CODE_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(repo / rel, tmp_path / rel)
    assert F.code_record(tmp_path) == rec
    p = tmp_path / F.CODE_FILES[3]
    p.write_text(p.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    changed = F.code_record(tmp_path)
    assert [k for k in rec if rec[k] != changed[k]] == [F.CODE_FILES[3]]
