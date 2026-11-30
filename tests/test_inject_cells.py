"""Model cells on an injected stream (citecurv.eval.inject_run; plan 2026-11-29 S4.4/S4.5, Task 6).

The mini fixture with a few planted rows after its cutoff, a context frame and fake TGN outputs that depend only on
each event's id, so the natural rows get the same outputs in the base and the injected run (as the pre-cutoff
merge of injected_tgn_outputs guarantees on the real run).
"""

import json

import numpy as np
import pandas as pd
import pytest

from citecurv.config import load_config
from citecurv.curvature.overlap import reference_overlap
from citecurv.data.synthetic import load_fixture
from citecurv.eval import ablation as A
from citecurv.eval import inject_run as IR
from citecurv.pipeline import _canonical_events, resolve_config, run_config_hash

CELLS = ("full", "no_curvature", "full_cold2", "no_curvature_cold2")  # full_learned needs sklearn (below)


def cfg_small():
    cfg = load_config()
    cfg["scoring"]["components"]["min_cell"] = 5
    cfg["pipeline"] = {"screen_percentile_low": 0.1, "screen_percentile_high": 0.9}
    return cfg


def fake_tgn(events, d=4):
    ids = events["event_id"].to_numpy(dtype=np.int64)
    p = ((ids * 2654435761) % 1000) / 1000.0 * 0.9 + 0.05
    k = np.arange(1, d + 1)
    z_src = np.sin(np.outer(ids + 1, k) * 0.37).astype(np.float32)
    z_dst = np.cos(np.outer(ids + 2, k) * 0.53).astype(np.float32)
    return {"tgn_scores": pd.DataFrame({"event_id": ids, "p_link": p, "neg_p_link": 1 - p}),
            "tgn_embeddings": {"event_id": ids, "z_src": z_src, "z_dst": z_dst}}


@pytest.fixture(scope="module")
def setup():
    fx = load_fixture()
    ev = fx["events"][["event_id", "src_id", "dst_id", "t"]]
    cutoff = int(fx["meta"]["t_min"]) - 1
    ctx = pd.DataFrame({"src_id": ["CX0", "CX1", "CX2"], "dst_id": ev["dst_id"].iloc[:3].to_numpy(),
                        "t": [cutoff - 500, cutoff - 400, cutoff - 300]})
    ctx.insert(0, "event_id", np.arange(3) + int(ev["event_id"].max()) + 1)
    late = ev[ev["t"] > cutoff + 30].drop_duplicates("src_id").iloc[:3]
    old = ev.loc[ev["t"] < cutoff - 200, "dst_id"].drop_duplicates()
    existing = set(zip(ev["src_id"], ev["dst_id"]))
    rows = []
    for s, t in zip(late["src_id"], late["t"]):
        dst = next(d for d in old if (s, d) not in existing and d != s)
        rows.append((s, dst, t))
    base_id = int(ctx["event_id"].max()) + 1
    planted = pd.DataFrame({"event_id": base_id + np.arange(len(rows)), "src_id": [r[0] for r in rows],
                            "dst_id": [r[1] for r in rows], "t": [r[2] for r in rows]})
    events = pd.concat([ev, planted], ignore_index=True).sort_values(["t", "event_id"]).reset_index(drop=True)
    truth = pd.DataFrame({"event_id": planted["event_id"], "group": "plain/blatant", "cartel_id": 1})
    ps = IR.PlantedStream(events=events, truth=truth, cartels=pd.DataFrame(), members=frozenset(planted["src_id"]),
                          meta={"r": 0, "cutoff": cutoff})
    data = {"works": fx["works"], "embeddings": fx["embeddings"], "event_labels": fx["event_labels"],
            "cutoff": cutoff}
    return {"fx": fx, "natural": ev, "planted": ps, "ctx": ctx, "data": data, "cutoff": cutoff}


def _coupling(events, ctx):
    return reference_overlap(_canonical_events(events), context=ctx)


@pytest.fixture(scope="module")
def runs(setup, tmp_path_factory):
    root = tmp_path_factory.mktemp("inj")
    host = {"cpu": "test-cpu"}
    base = IR.run_base_cells({**setup["data"], "events": setup["natural"]}, fake_tgn(setup["natural"]),
                             root / "base", context=setup["ctx"], coupling=_coupling(setup["natural"], setup["ctx"]),
                             cfg=cfg_small(), tags={"commit": "t", "host": host}, cells=CELLS)
    inj = IR.run_injected_cells(setup["planted"], setup["data"], fake_tgn(setup["planted"].events), root,
                                context=setup["ctx"], coupling=_coupling(setup["planted"].events, setup["ctx"]),
                                cfg=cfg_small(), tags={"commit": "t", "host": host}, cells=CELLS)
    return {"root": root, "base": base, "inj": inj, "host": host}


def test_cold2_cells_resolve_their_own_cold_components():
    full = resolve_config(cfg_small(), variant="full")
    c2 = resolve_config(cfg_small(), variant="full_cold2")
    n2 = resolve_config(cfg_small(), variant="no_curvature_cold2")
    assert full["scoring"]["cold_start_components"] == ["s_geom"]
    assert c2["scoring"]["cold_start_components"] == ["s_embed", "s_geom"]
    assert n2["scoring"]["cold_start_components"] == ["s_embed"]
    # the S4.3 cells keep their identity: the new spec field is outside the run hash
    assert A.VARIANTS["full"].cold_start_components is None
    assert run_config_hash(full) != run_config_hash(c2)
    spec_free = dict(full)
    spec_free["variant_spec"] = {**full["variant_spec"], "cold_start_components": "anything"}
    assert run_config_hash(spec_free) == run_config_hash(full)
    assert set(A.VARIANTS) == set(A.ABLATION_VARIANTS) | set(A.EXTRA_CELLS) | set(A.RECORD_CELLS)


def test_injected_run_calibrates_like_the_base_run(runs):
    for cell in CELLS:
        g = IR.injected_calibration(runs["root"] / "inj0" / "runs" / f"{cell}_0", runs["base"] / "runs" / f"{cell}_0")
        assert g["status"] == "PASS", (cell, g["value"])


def test_injected_run_scores_every_planted_event(setup, runs):
    s = pd.read_parquet(runs["root"] / "inj0" / "runs" / "full_0" / "scores.parquet")
    assert set(setup["planted"].truth["event_id"]) <= set(s["event_id"])
    m = json.loads((runs["root"] / "inj0" / "runs" / "full_0" / "metrics.json").read_text())
    assert m["tags"]["group"] == "injection" and m["tags"]["level"] == "inj0" and m["tags"]["injection_seed"] == 0
    b = json.loads((runs["base"] / "runs" / "full_0" / "metrics.json").read_text())
    assert b["tags"]["group"] == "injection_base"


def test_cold2_cells_give_a_cold_curvature_delta(runs):
    d = runs["root"] / "inj0" / "runs"
    a = pd.read_parquet(d / "full_cold2_0" / "scores.parquet").set_index("event_id")
    b = pd.read_parquet(d / "no_curvature_cold2_0" / "scores.parquet").set_index("event_id")
    cold = a["cold_start"].to_numpy(dtype=bool)
    fin = np.isfinite(a["total_cold"].to_numpy()) & cold
    assert fin.any()
    assert np.isfinite(b.loc[a.index[fin], "total_cold"].to_numpy()).all()
    plain = pd.read_parquet(d / "no_curvature_0" / "scores.parquet")
    assert not np.isfinite(plain["total_cold"].to_numpy()).any()  # the S4.3 default gives no cold delta


def test_injected_calibration_fails_on_a_pre_cutoff_planted_event(setup, runs, tmp_path):
    ev = setup["planted"].events.copy()
    pid = setup["planted"].truth["event_id"].iloc[0]
    ev.loc[ev["event_id"] == pid, "t"] = setup["cutoff"] - 5  # leaks into the training period
    ev = ev.sort_values(["t", "event_id"]).reset_index(drop=True)
    bad = IR.PlantedStream(events=ev, truth=setup["planted"].truth, cartels=pd.DataFrame(),
                           members=setup["planted"].members, meta={"r": 7, "cutoff": setup["cutoff"]})
    IR.run_injected_cells(bad, setup["data"], fake_tgn(ev), tmp_path, context=setup["ctx"],
                          coupling=_coupling(ev, setup["ctx"]), cfg=cfg_small(),
                          tags={"commit": "t", "host": runs["host"]}, cells=("full",))
    g = IR.injected_calibration(tmp_path / "inj7" / "runs" / "full_0", runs["base"] / "runs" / "full_0")
    assert g["status"] == "FAIL"


def test_injected_cells_refuse_a_natural_coupling(setup, tmp_path):
    with pytest.raises(ValueError, match="coupling"):
        IR.run_injected_cells(setup["planted"], setup["data"], fake_tgn(setup["planted"].events), tmp_path,
                              context=setup["ctx"], coupling=_coupling(setup["natural"], setup["ctx"]),
                              cfg=cfg_small(), tags={"commit": "t", "host": {"cpu": "x"}}, cells=("no_curvature",))


def test_injected_cells_rerun_a_run_from_another_host(setup, tmp_path):
    kw = dict(context=setup["ctx"], coupling=_coupling(setup["planted"].events, setup["ctx"]), cfg=cfg_small(),
              cells=("no_curvature",))
    tgn = fake_tgn(setup["planted"].events)
    IR.run_injected_cells(setup["planted"], setup["data"], tgn, tmp_path, tags={"commit": "t", "host": {"cpu": "A"}},
                          **kw)
    IR.run_injected_cells(setup["planted"], setup["data"], tgn, tmp_path, tags={"commit": "t", "host": {"cpu": "B"}},
                          **kw)
    m = json.loads((tmp_path / "inj0" / "runs" / "no_curvature_0" / "metrics.json").read_text())
    assert m["tags"]["host"] == {"cpu": "B"}
    moved = list((tmp_path / "inj0" / "runs").glob("no_curvature_0.otherhost.*"))
    assert len(moved) == 1


def test_full_learned_calibrates_like_the_base_run(setup, tmp_path):
    pytest.importorskip("sklearn")
    host = {"cpu": "test-cpu"}
    base = IR.run_base_cells({**setup["data"], "events": setup["natural"]}, fake_tgn(setup["natural"]),
                             tmp_path / "base", context=setup["ctx"],
                             coupling=_coupling(setup["natural"], setup["ctx"]), cfg=cfg_small(),
                             tags={"commit": "t", "host": host}, cells=("full_learned",))
    IR.run_injected_cells(setup["planted"], setup["data"], fake_tgn(setup["planted"].events), tmp_path,
                          context=setup["ctx"], coupling=_coupling(setup["planted"].events, setup["ctx"]),
                          cfg=cfg_small(), tags={"commit": "t", "host": host}, cells=("full_learned",))
    g = IR.injected_calibration(tmp_path / "inj0" / "runs" / "full_learned_0", base / "runs" / "full_learned_0")
    assert g["status"] == "PASS", g["value"]


def test_injected_calibration_fails_on_a_missing_component_column(runs, tmp_path):
    # broken (final review M3, graded up): the gate compares only the columns both runs have, so a component column
    # missing on one side passes unchecked
    import shutil

    inj = tmp_path / "full_0"
    shutil.copytree(runs["root"] / "inj0" / "runs" / "full_0", inj)
    s = pd.read_parquet(inj / "scores.parquet")
    col = next(c for c in IR.COMPONENT_COLUMNS if c in s.columns)
    s.drop(columns=[col]).to_parquet(inj / "scores.parquet", index=False)
    g = IR.injected_calibration(inj, runs["base"] / "runs" / "full_0")
    assert g["status"] == "FAIL" and col in str(g["value"]["differs"])
