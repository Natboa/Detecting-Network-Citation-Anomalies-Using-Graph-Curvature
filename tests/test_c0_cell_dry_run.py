"""The C0 idea 1 cell of notebooks/50_eval.ipynb run end to end on the mini fixture: no Colab, no Drive, no network.

The cell's own text is executed. Around it: the D helpers cell (cell 24) as it is, `tags_for` of cell 4 and
`coupling` / `free_inputs` of cell 5 taken from the notebook, and stand-ins for what only Colab has (the Drive mount,
the memory log, the watchdog, the runtime release, the input loader). The world on disk is laid out as D3.0 and
D3 CPU left it: three planted realisations with their truth files, a complete `full_0` run folder each, the stored
cosine, coupling, tier-1 and dst_age frames, the two manifests, and D4's tables in the repository's results folder
(the anchor's known rows). The two outside services answer from a fake.

Why: a mistake in the cell (a wrong keyword, a path D3 never wrote, a column that is not there) would otherwise show
only on the paid runtime. Each test names the broken behaviour it catches.
"""

import ast
import hashlib
import json
import types

import numpy as np
import pandas as pd
import pytest

from citecurv.eval import c0_checks as C0
from citecurv.eval import inject_run as IR
from citecurv.eval import source_check as SC
from citecurv.pipeline import _canonical_events, data_hash
from test_eval_notebook import _Shell, _helpers, c0_cell, indexed_code_cells, runnable
from test_inject_cells import _coupling, cfg_small, fake_tgn, setup  # noqa: F401  (setup is a fixture)

HOST = {"cpu": "dry-run-cpu"}
GROUP = "age_matched/blatant"


def notebook_functions(index, names, g):
    """Define in g the named top-level functions of notebook cell `index`, from the notebook's own text."""
    tree = ast.parse(runnable(dict(indexed_code_cells())[index]))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in keep} == set(names), (index, names)
    exec(compile(ast.Module(body=keep, type_ignores=[]), f"50_eval cell {index}", "exec"), g)


def build_world(setup, tmp_path, *, tamper_coupling_of=None):
    """Globals for the cell and the files D3.0 / D3 CPU would have left; returns (g, released)."""
    released, inputs = [], {}
    fx, nat, ctx = setup["fx"], setup["natural"], setup["ctx"]

    class Mem:
        peaks = {"start": 1.0}

        @staticmethod
        def rss_gb():
            return 1.0

        @staticmethod
        def set(phase):
            pass

    def load_inputs():
        inputs.update(events=nat, works=fx["works"], labels=fx["event_labels"], embeddings=fx["embeddings"],
                      context=ctx, cfg=cfg_small(), data=dict(setup["data"], events=nat))
        return inputs

    g = _helpers(tmp_path, get_ipython=lambda: _Shell(), release=released.append, MemLog=Mem, MEM=Mem,
                 start_watchdog=lambda hours: types.SimpleNamespace(cancel=lambda: None),
                 host_fingerprint=lambda: dict(HOST), load_inputs=load_inputs, INPUTS=inputs, np=np, pd=pd,
                 _canonical_events=_canonical_events, data_hash=data_hash)
    import gc

    g["gc"] = gc
    g["shutil"] = types.SimpleNamespace(disk_usage=lambda p: types.SimpleNamespace(free=100e9))
    notebook_functions(4, {"tags_for"}, g)
    notebook_functions(5, {"coupling", "free_inputs"}, g)
    drive, s45 = g["DRIVE"], g["S45"]
    drive.mkdir(parents=True, exist_ok=True)
    # the run's own files (10_data's layout): slice works with DOIs and OpenAlex's flag, events, labels
    works = fx["works"].copy()
    works["doi_norm"] = [f"10.1/{w.lower()}" if i % 7 else None for i, w in enumerate(works["work_id"])]
    works["is_retracted_oa"] = [i % 9 == 0 for i in range(len(works))]
    works.to_parquet(drive / "works.parquet")
    nat.to_parquet(drive / "events.parquet")
    fx["event_labels"].to_parquet(drive / "event_labels.parquet")
    dois = works["doi_norm"].dropna().tolist()
    pd.DataFrame({"doi_norm": dois[:5] + ["10.9/outside", None]}).to_parquet(drive / "labels.parquet")
    (drive.parent / "labels").mkdir(exist_ok=True)
    rw_dois = dois[:5] + [dois[8], dois[17]]
    pd.DataFrame({"RetractionDOI": [f"10.2/r{i}" for i in range(7)], "OriginalPaperDOI": rw_dois,
                  "Reason": "+Concerns/Issues about Referencing/Attributions;", "RetractionDate": "1/1/2024 0:00",
                  "RetractionNature": ["Retraction"] * 6 + ["Correction"]}).to_csv(
        drive.parent / "labels" / "rwdb_2026-07-06.csv", index=False)
    (drive / "tgn" / "runs" / "TGN_full_seed0").mkdir(parents=True)
    (drive / "tgn" / "runs" / "TGN_full_seed0" / "metrics.json").write_text(json.dumps({"best_epoch": 3}))
    # three realisations as D3.0 and D3 CPU left them
    ps0 = setup["planted"]
    truth = ps0.truth.assign(group=GROUP)
    rows = ps0.events[ps0.events["event_id"].isin(truth["event_id"])]
    members = sorted(set(rows["src_id"]) | set(rows["dst_id"]))
    cartels = pd.DataFrame({"work_id": members, "cartel_id": 1, "group": GROUP, "role": "donor"})
    rng = np.random.default_rng(3)
    planted_files = []
    for r in (0, 1, 2):
        inj = s45 / f"inj{r}"
        ps = IR.PlantedStream(events=ps0.events, truth=truth, cartels=cartels, members=frozenset(members),
                              meta={"r": r, "cutoff": setup["cutoff"]})
        info = IR.save_planted(ps, inj)
        (inj / "checks.json").write_text(json.dumps({"planted_sha256": info["planted_sha256"]}))
        cp = _coupling(ps.events, ctx)
        IR.run_injected_cells(ps, setup["data"], fake_tgn(ps.events), s45, context=ctx, coupling=cp, cfg=cfg_small(),
                              tags={"commit": "t", "host": dict(HOST)}, cells=("full",))
        ids = ps.events["event_id"].to_numpy()
        (inj / "scores").mkdir(exist_ok=True)
        fr = {}
        for m, family, neutral in (("tier1_venue_gini", "tier1", 0.0), ("tier1_rank_avg", "tier1", None),
                                   ("dst_age", "control", None)):
            p = inj / "scores" / f"{m}.parquet"
            pd.DataFrame({"event_id": ids, "score": rng.normal(size=len(ids))}).to_parquet(p)
            fr[m] = {"path": str(p), "family": family, "neutral": neutral, "snapshot": "stream (causal)",
                     "route": "full"}
        (inj / "scores" / "frames.json").write_text(json.dumps(fr))
        cos = rng.uniform(size=len(ids))
        cos[::13] = np.nan
        pd.DataFrame({"event_id": ids, "cosine": cos}).to_parquet(inj / "cosine.parquet")
        stored = cp[["event_id", "overlap"]].copy()
        if r == tamper_coupling_of:
            stored.loc[stored.index[0], "overlap"] = 0.123456
        stored.to_parquet(inj / "coupling.parquet")
        g["write_manifest"](inj / "manifest_D3cpu.json",
                            [inj / "scores" / "tier1_venue_gini.parquet", inj / "scores" / "tier1_rank_avg.parquet",
                             inj / "scores" / "dst_age.parquet", inj / "scores" / "frames.json",
                             inj / "coupling.parquet", inj / "cosine.parquet"])
        planted_files += [inj / name for name in IR.FILES]
    g["write_manifest"](s45 / "manifest_D3.0.json", planted_files)
    # D4's tables as the repository holds them: `full` and full - dst_age over every planted group
    d4 = C0.c0_tables(C0.run_c0({
        "out": str(tmp_path / "d4"), "labels": str(drive / "event_labels.parquet"),
        "slice_works": str(drive / "works.parquet"), "n_draws": 1000, "seed": 0, "delta_groups": None,
        "record_cells": ["full"], "deltas": [["full", "dst_age"]],
        "realisations": [{"r": r, "planted": str(s45 / f"inj{r}"),
                          "cells": {"full": str(s45 / f"inj{r}" / "runs" / "full_0")},
                          "frames": {"dst_age": {"path": str(s45 / f"inj{r}" / "scores" / "dst_age.parquet"),
                                                 "family": "control"}}} for r in (0, 1, 2)]}))
    old = tmp_path / "repo" / "results" / "s44_s45_2026-11"
    old.mkdir(parents=True)
    d4["injection_main"].to_csv(old / "injection_main.csv", index=False)
    d4["injection_delta"].to_csv(old / "injection_delta.csv", index=False)
    g["REPO_DIR"] = str(tmp_path / "repo")
    return g, released


def fake_services(works_path, events_path):
    """get_json stand-in: OpenCitations answers with the work's own reference list plus one entry without an
    OpenAlex id; Crossref answers a publisher retraction for every DOI but the unknown one."""
    w = pd.read_parquet(works_path).dropna(subset=["doi_norm"])
    ev = pd.read_parquet(events_path)
    refs = ev.groupby("src_id")["dst_id"].agg(list).to_dict()
    by_doi = dict(zip(w["doi_norm"], w["work_id"]))
    seen = []

    def get_json(url, **kw):
        seen.append(url)
        if "opencitations" in url:
            wid = by_doi[url.split("doi:", 1)[1]]
            rows = [{"cited": f"omid:br/{i} openalex:{d}"} for i, d in enumerate(refs.get(wid, []))]
            return 200, rows + [{"cited": "omid:br/x doi:10.8/none"}]
        if url.endswith("10.9/outside"):
            return 404, None
        return 200, {"message": {"updated-by": [{"type": "retraction", "source": "publisher"}]}}
    return get_json, seen


def snapshot(folder):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(folder.rglob("*")) if p.is_file()}


def test_c0_cell_runs_end_to_end_on_the_fixture(setup, tmp_path, monkeypatch, capsys):  # noqa: F811
    # broken: any name, keyword, path or column in the cell that the earlier cells, the library or D3's files do not
    # have; a gate that fails on a healthy run; a write under eval/s45/; results that never reach the output
    g, released = build_world(setup, tmp_path)
    get_json, seen = fake_services(g["DRIVE"] / "works.parquet", g["DRIVE"] / "events.parquet")
    monkeypatch.setattr(SC, "get_json", get_json)
    monkeypatch.setattr(SC, "PAUSE_S", 0)
    before = snapshot(g["S45"])
    exec(compile(runnable(c0_cell()[1]), "50_eval C0 idea 1", "exec"), g)
    out = capsys.readouterr().out
    c0 = g["C0_ROOT"]
    assert released == ["C0 idea 1 finished"]
    assert snapshot(g["S45"]) == before, "the cell changed a file under eval/s45/"
    gates = json.loads((c0 / "runs" / "gates_c0" / "metrics.json").read_text())["gates"]
    assert len(gates) == 10 and {v["status"] for v in gates.values()} == {"PASS"}, gates
    assert gates["anchor_equals_d4"]["value"]["main_rows"] > 0 and gates["anchor_equals_d4"]["value"]["delta_rows"] > 0
    main = pd.read_csv(c0 / "tables" / "injection_main_c0.csv")
    delta = pd.read_csv(c0 / "tables" / "injection_delta_c0.csv")
    assert set(main["method"]) == {"full", "no_temporal", "text_cosine"} and set(main["realisations"]) == {3}
    assert set(main.loc[main["method"] == "text_cosine", "direction"].astype(float)) == {1.0}  # the fixed sign
    assert set(delta["comparison"]) == {"full - dst_age", "full - tier1_venue_gini", "full - tier1_rank_avg",
                                        "full - text_cosine", "full - no_temporal"}
    assert set(delta["cartel group"]) == {GROUP} and set(delta["view"]) == {"primary", "all"}
    assert set(delta["realisations"]) == {"0,1,2"}
    for r in (0, 1, 2):  # the no_temporal run carries no TGN folder in its tags and sits on full's rows
        m = json.loads((c0 / f"inj{r}" / "runs" / "no_temporal_0" / "metrics.json").read_text())
        assert m["method"] == "no_temporal" and m["tags"]["tgn_infer"] is None and m["tags"]["best_epoch"] is None
    assert not (c0 / "source_check" / "error.txt").exists(), (c0 / "source_check" / "error.txt").read_text()
    s = json.loads((c0 / "source_check" / "summary.json").read_text())
    assert s["notes"] == [] and s["references"]["n_ok"] == s["references"]["n_sampled"] > 0
    assert s["references"]["matched_works"]["missing_in_ours"] == 0
    assert s["references"]["matched_works"]["share_of_oc_in_ours"] == 1.0
    assert s["labels"]["positives"]["pool_size"] == 5        # the labelled DOIs whose work is in the events
    assert s["labels"]["positives"]["publisher_retraction"] == s["labels"]["positives"]["n_ok"] == 5
    assert s["rwdb_retractions"] == 6 and s["openalex_flag_stored"] is True   # the Correction row is not a retraction
    assert not any(u.endswith("10.9/outside") for u in seen)
    assert pd.read_parquet(c0 / "source_check" / "rows.parquet")["part"].nunique() >= 3
    for name in ("injection_main_c0.csv", "injection_delta_c0.csv", "summary.json"):
        folder = c0 / ("source_check" if name == "summary.json" else "tables")
        sha = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        assert f"=== FILE {name} sha256 {sha}" in out and f"=== END {name}" in out
    block = out.split("=== FILE injection_delta_c0.csv", 2)[2].split("\n", 1)[1].split("=== END", 1)[0]
    assert block == (c0 / "tables" / "injection_delta_c0.csv").read_text(encoding="utf-8")
    assert json.loads((c0 / "manifest_C0.json").read_text())["gates"] == {k: "PASS" for k in gates}


def test_c0_cell_stops_at_a_failed_gate_before_paying_for_the_next_cell(setup, tmp_path, monkeypatch, capsys):  # noqa: F811
    # broken: a coupling that differs from D3's is noticed only after the cell was run (or after all three), or the
    # stop loses what the earlier parts wrote
    g, released = build_world(setup, tmp_path, tamper_coupling_of=1)
    monkeypatch.setattr(SC, "get_json", fake_services(g["DRIVE"] / "works.parquet", g["DRIVE"] / "events.parquet")[0])
    monkeypatch.setattr(SC, "PAUSE_S", 0)
    with pytest.raises(RuntimeError, match="STOP: inj1: the injected stream's coupling differs"):
        exec(compile(runnable(c0_cell()[1]), "50_eval C0 idea 1", "exec"), g)
    c0 = g["C0_ROOT"]
    assert len(released) == 1 and released[0].startswith("stopped:")
    assert (c0 / "inj0" / "runs" / "no_temporal_0" / "metrics.json").exists()
    assert not (c0 / "inj1" / "runs").exists() and not (c0 / "inj2" / "runs").exists()
    gates = json.loads((c0 / "runs" / "gates_c0" / "metrics.json").read_text())["gates"]
    assert gates["inj1_same_coupling_as_d3"]["status"] == "FAIL" and gates["inj0_injected_calibration"]["status"] == "PASS"
    assert gates["anchor_equals_d4"]["status"] == "PASS"
    assert (c0 / "tables_part1" / "injection_delta_c0.csv").exists() and (c0 / "source_check" / "summary.json").exists()
    assert len(list((c0 / "errors").glob("error_C0-idea-1_*.txt"))) == 1
    assert "=== FILE injection_delta_c0.csv" in capsys.readouterr().out
