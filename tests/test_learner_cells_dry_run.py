"""The combined learner's notebook cells run end to end on a fake Drive (plan 2026-12-15 idea 1, Task 7): no Colab, no
GPU, no network.

Each cell's own text is executed (after cells 4 and 5's helpers, the D helpers cell and the L helpers cell), with the
constants the plan names overridable by the test (presets, MIN_SCORED, the count gate, the age band of the synthetic
stream, the number of bootstrap draws, the clean-tree check of a repository that is no git tree). Around the cells:
a fake Drive laid out as D3.0, D3 CPU, D1, C6 and C0 left it, on the 9,000-work synthetic stream of
tests/test_inject_run.py (the 60-work mini fixture cannot hold one cartel), a fake TGN whose outputs depend only on the
event id and the TGN seed (so the unchanged prefix of an injected stream gets the stored outputs, as on the real run),
a fake torch for the L4 cells, a fake PyGOD child, and a fake repository with the pinned files (its yaml sets the
synthetic stream's period, few boosting rounds and shuffles, and alarm thresholds no healthy run reaches). One
scored test row of the natural run has a citing work retitled as a retraction notice about the work it cites, so
K3b's notice count on this world is 1 row and 0 positives (NOTICE_WORLD).

Why: a mistake in a cell (a wrong keyword, a path no earlier step wrote, a column that is not there, a write into a
stored root) would otherwise show only on the paid runtime. Each test names the broken behaviour it catches.
"""

import json
import re
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from citecurv.config import load_config
from citecurv.curvature.overlap import reference_overlap
from citecurv.data.synthetic import generate_citation_stream
from citecurv.eval import c0_checks as C0X
from citecurv.eval import inject_run as IR
from citecurv.eval.baselines import run_s44 as RS44
from citecurv.eval.baselines.tier2_xgb import embedding_cosine
from citecurv.eval.controls import counting_controls
from citecurv.eval.learner import decide as LD
from citecurv.pipeline import _canonical_events, data_hash, resolve_config
from citecurv.tgn import infer as TI
from citecurv.tgn.convert import inject_dyglib_dataset, to_jodie

from test_c0_cell_dry_run import notebook_functions
from test_eval_notebook import _Shell, _helpers, l_cells, runnable
from test_inject_cells import cfg_small
from test_learner_report import fake_repo_full

pytest.importorskip("xgboost")

CUTOFF = int((pd.Timestamp("2023-03-30") - pd.Timestamp("1970-01-01")).days)
HOST = {"cpu": "dry-run-cpu"}
N_DRAWS = 20
D = 4  # fake TGN embedding width
AGE_GROUPS = ["age_matched/blatant", "age_matched/moderate", "age_matched/subtle"]
PLANT_TEST = {"n_cartels": 2, "min_scored": 0}  # the test streams of the fake Drive (D3.0's call with these)
K1_CONST = {"N_CARTELS, MIN_SCORED, MAX_CARTELS": "2, 0, 4", "COUNT_GATE": "20",
            "AGE_BAND, AGE_BACKSTOP": "(0.0, 1.0), (0.0, 1.0)"}
U0_CONST = {"REALISATIONS": "[3, 4]", "PLANT_KW": repr(PLANT_TEST), "AGE_BAND, AGE_BACKSTOP": "(0.0, 1.0), (0.0, 1.0)"}


# ----------------------------------------------------------------------------- fakes


def fake_outputs(ids, seed):
    """TGN outputs that depend only on the event id and the TGN seed."""
    ids = np.asarray(ids, dtype=np.int64)
    p = ((ids * 2654435761 + 7919 * seed) % 1000) / 1000.0 * 0.9 + 0.05
    k = np.arange(1, D + 1)
    z_src = np.sin(np.outer(ids + 1 + seed, k) * 0.37).astype(np.float32)
    z_dst = np.cos(np.outer(ids + 2 + seed, k) * 0.53).astype(np.float32)
    return pd.DataFrame({"event_id": ids, "p_link": p, "neg_p_link": 1 - p}), {"event_id": ids, "z_src": z_src,
                                                                               "z_dst": z_dst}


def fake_infer_tgn(run_dir, data_dir, name, out_dir=None, **kw):
    """infer_tgn's stand-in: every event of ml_<name> in file order, outputs from fake_outputs with the run's seed."""
    seed = int(re.search(r"seed(\d+)", Path(run_dir).name).group(1))
    with np.load(Path(data_dir) / f"ml_{name}_idmap.npz", allow_pickle=False) as z:
        ids = z["event_id"].astype(np.int64)
    scores, emb = fake_outputs(ids, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / "tgn_event_scores.parquet", index=False)
    np.savez(out / "tgn_event_embeddings.npz", **emb)
    return scores, out / "tgn_event_embeddings.npz"


def fake_torch():
    m = types.ModuleType("torch")
    m.__version__ = "2.14.1+cu130"
    m.version = types.SimpleNamespace(cuda="13.0")
    m.cuda = types.SimpleNamespace(get_device_name=lambda i: "NVIDIA L4")
    return m


def fake_run_pygod(job_path, *, wall_s, stale_s=900):
    """run_pygod's stand-in: a score per event of the job, written where the job says."""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    ev = pd.read_parquet(job["events"])
    rng = np.random.default_rng(0)
    pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "score": rng.standard_normal(len(ev))}).to_parquet(
        job["scores"], index=False)
    return {"status": "ok", "scores": job["scores"], "detector": job["detector"], "fit_s": 0.1}


class Mem:
    peaks = {"start": 1.0}

    @staticmethod
    def rss_gb():
        return 1.0

    @staticmethod
    def set(phase):
        pass


# ----------------------------------------------------------------------------- the stream and the stored world


def stream():
    s = generate_citation_stream(n_works=9000, n_fields=3, years=(2015, 2023), refs_mean=8, emb_dim=8, seed=11)
    works, events = s["works"].copy(), s["events"][["event_id", "src_id", "dst_id", "t"]].copy()
    # retraction-style labels: every reference of three citing papers of the training period and of six of the
    # learning period (xgboost of D1 needs training positives, the learner validation positives)
    citing = np.r_[events.loc[(events["t"] > CUTOFF - 400) & (events["t"] < CUTOFF - 310), "src_id"].unique()[:3],
                   events.loc[(events["t"] > CUTOFF - 280) & (events["t"] < CUTOFF - 20), "src_id"].unique()[:6]]
    lab = events["src_id"].isin(citing).astype(np.int64)
    labels = pd.DataFrame({"event_id": events["event_id"], "label": lab, "via_src": lab, "via_dst": 0})
    # a few works OpenAlex flags as retracted while the label list does not name them (choice 3's mask)
    works["is_retracted_oa"] = False
    flagged = works.index[works["doi_norm"].notna()][:7]
    works.loc[flagged, "is_retracted_oa"] = True
    rng = np.random.default_rng(3)
    some = events["dst_id"].drop_duplicates().sample(60, random_state=1).to_numpy()
    ctx = pd.DataFrame({"src_id": [f"CX{i}" for i in range(60)], "dst_id": some,
                        "t": rng.integers(CUTOFF - 3000, CUTOFF - 1000, 60)})
    ctx.insert(0, "event_id", np.arange(len(ctx)) + int(events["event_id"].max()) + 1)
    return {"works": works, "events": events, "labels": labels, "context": ctx, "embeddings": s["embeddings"],
            "label_dois": works.loc[works.index[works["doi_norm"].notna()][7:12], "doi_norm"].tolist()}


def make_g(root: Path, st: dict, released: list) -> dict:
    """Globals of a Colab session on the fake Drive under root: cells 4 and 5's helpers, the D and L helpers cells."""
    inputs = {}

    def load_inputs():
        cfg = cfg_small()
        inputs.update(events=st["events"], works=st["works"], labels=st["labels"], embeddings=st["embeddings"],
                      context=st["context"], cfg=cfg, rcfg=resolve_config(cfg),
                      data=dict(events=st["events"], works=st["works"], embeddings=st["embeddings"],
                                event_labels=st["labels"], cutoff=CUTOFF))
        return inputs

    import gc
    import os
    import time

    g = _helpers(root, REPO_DIR=str(root / "repo"), CUTOFF=CUTOFF, get_ipython=lambda: _Shell(),
                 release=released.append, MemLog=Mem, MEM=Mem,
                 start_watchdog=lambda hours: types.SimpleNamespace(cancel=lambda: None),
                 host_fingerprint=lambda: dict(HOST), load_inputs=load_inputs, INPUTS=inputs, np=np, pd=pd,
                 _canonical_events=_canonical_events, data_hash=data_hash, gc=gc, os=os, time=time, sys=sys,
                 run_child=None, load_event_scores=TI.load_event_scores)
    g["shutil"] = types.SimpleNamespace(disk_usage=lambda p: types.SimpleNamespace(free=500e9, total=2000e9))
    notebook_functions(4, {"tags_for"}, g)
    notebook_functions(5, {"coupling", "free_inputs", "tgn_inputs"}, g)
    exec(compile(runnable(l_cells()["L helpers"][1]), "50_eval L helpers", "exec"), g)
    g["shutil"] = types.SimpleNamespace(disk_usage=lambda p: types.SimpleNamespace(free=500e9, total=2000e9))
    g["run_pygod"] = fake_run_pygod
    return g


def with_constants(src: str, consts: dict) -> str:
    for name, value in consts.items():
        pat = re.compile(rf"^{re.escape(name)} = .*$", re.M)
        assert len(pat.findall(src)) == 1, f"constant {name} not found once"
        src = pat.sub(lambda m, name=name, value=value: f"{name} = {value}", src)
    return src


def run_cell(g, step, consts=None):
    src = with_constants(l_cells()[step][1], consts or {})
    exec(compile(runnable(src), f"50_eval {step}", "exec"), g)


def put(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def set_yaml(repo: Path, **changes):
    p = repo / "configs" / "learner.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    for dotted, v in changes.items():
        node = cfg
        keys = dotted.split("__")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = v
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def build_world(root: Path, st: dict) -> dict:
    """The fake Drive and repository before K1 (module docstring)."""
    released = []
    root.mkdir(parents=True, exist_ok=True)
    fake_repo_full(root / "repo")
    g = make_g(root, st, released)

    def manifest(path, files, **extra):  # write_manifest's form, written here directly (no cell writes these)
        m = {"files": {g["_rel"](f): g["sha_file"](f) for f in files}, "commit": "test", **extra}
        Path(path).write_text(json.dumps(m, indent=1), encoding="utf-8")
    drive, ev_, works = g["DRIVE"], st["events"], st["works"]
    drive.mkdir(parents=True, exist_ok=True)
    put(drive / "events.parquet", ev_)
    put(drive / "works.parquet", works)
    put(drive / "event_labels.parquet", st["labels"])
    put(drive / "labels.parquet", pd.DataFrame({"doi_norm": st["label_dois"] + [None]}))
    put(drive / "cited_joint.parquet", works[["work_id", "pub_date", "title"]])
    # the DyGLib dataset, the checkpoints and the stored natural TGN outputs of seeds 0 and 1
    can = _canonical_events(ev_)
    to_jodie(can, (np.asarray(st["embeddings"][0]), np.asarray(st["embeddings"][1])), drive / "tgn" / "data", "full")
    for k in (0, 1, 2):
        run = drive / "tgn" / "runs" / f"TGN_full_seed{k}"
        (run / "checkpoint").mkdir(parents=True)
        (run / "checkpoint" / "best.pkl").write_bytes(b"ckpt%d" % k)
        (run / "metrics.json").write_text(json.dumps({"best_epoch": 3}))
    for k in (0, 1):
        fake_infer_tgn(drive / "tgn" / "runs" / f"TGN_full_seed{k}", drive / "tgn" / "data", "full",
                       out_dir=drive / "tgn" / "infer" / f"TGN_full_seed{k}")
    cfg = cfg_small()
    data = dict(events=ev_, works=works, embeddings=st["embeddings"], event_labels=st["labels"], cutoff=CUTOFF)
    nat_tgn = g["tgn_inputs"](0)
    nat_cp = reference_overlap(can, context=st["context"])
    # S4.3's natural matrix runs and one D3 CPU base folder of another host: the stored natural full runs
    tmp = root / "build"
    base = IR.run_base_cells(data, nat_tgn, tmp, context=st["context"], coupling=nat_cp, cfg=cfg,
                             tags={"commit": "t", "host": {"cpu": "stored-host"}},
                             cells=("full", "no_curvature", "full_learned"))
    matrix = g["EVAL"] / "matrix" / "real_orcdir" / "runs"
    for c in ("full", "no_curvature", "full_learned"):
        shutil.copytree(base / "runs" / f"{c}_0", matrix / f"{c}_0")
    shutil.copytree(base / "runs" / "full_0", g["EVAL"] / "s45" / "base" / "host_0stored" / "runs" / "full_0")
    # one retraction notice: the citing work of the first scored test row of the natural run is retitled as a notice
    # about the work that row cites (works.parquet and cited_joint.parquet, as on Drive)
    sc_ = pd.read_parquet(matrix / "full_0" / "scores.parquet", columns=["event_id", "split", "cold_start"])
    first = sc_.loc[(sc_["split"] == "test") & ~sc_["cold_start"].to_numpy(dtype=bool), "event_id"].min()
    e = ev_.loc[ev_["event_id"] == first].iloc[0]
    titled = works.copy()
    titled.loc[titled["work_id"] == e["src_id"], "title"] = ("Retraction Note: "
                                                             + titled.set_index("work_id")["title"][e["dst_id"]])
    put(drive / "works.parquet", titled)
    put(drive / "cited_joint.parquet", titled[["work_id", "pub_date", "title"]])
    # D1: the natural xgboost frame and booster, the PyGOD routes, C6's controls and the batch map
    s44 = g["EVAL"] / "s44"
    split = pd.read_parquet(matrix / "full_0" / "scores.parquet", columns=["event_id", "split", "cold_start"])
    frames, _ = RS44.tier_scores(ev_, works, st["embeddings"], split, st["labels"], seed=0,
                                 booster_path=s44 / "xgboost.json", settings=cfg.get("baselines"))
    xpath = put(s44 / "scores" / "xgboost.parquet", frames["xgboost"])
    (s44 / "scores" / "frames.json").write_text(json.dumps({"xgboost": {"path": str(xpath), "family": "baseline",
                                                                         "neutral": None, "route": "full"}}))
    manifest(s44 / "manifest_D1.json", [s44 / "xgboost.json"], step="D1")
    (s44 / "pygod").mkdir(parents=True)
    (s44 / "pygod" / "summary.json").write_text(json.dumps({d: {"route": "full"} for d in ("dominant", "gadnr",
                                                                                            "cola")}))
    ctl = counting_controls(can, st["context"], nat_cp)
    rio = g["EVAL"] / "report_inputs_orcdir"
    dpath = put(rio / "controls" / "dst_age.parquet", ctl["dst_age"])
    pos = st["labels"].loc[st["labels"]["label"] == 1, "event_id"]
    citing = sorted(set(ev_.loc[ev_["event_id"].isin(pos), "src_id"]))
    (rio / "paper_batch.json").write_text(json.dumps({w: f"b{i % 2}" for i, w in enumerate(citing)}))
    (rio / "spec.json").write_text(json.dumps({"controls": {"dst_age": str(dpath)},
                                               "batches": str(rio / "paper_batch.json")}))
    # D3.0, D3 L4 and D3 CPU's first test realisations, and C0's no_temporal cells and text cosine
    s45, c0 = g["EVAL"] / "s45", g["EVAL"] / "c0_idea1"
    node_ids = set(ev_["src_id"]) | set(ev_["dst_id"])
    excl = set(ev_.loc[ev_["event_id"].isin(pos), "src_id"]) | set(ev_.loc[ev_["event_id"].isin(pos), "dst_id"])
    d30, c0_files, members_before = [], [], set()
    rng = np.random.default_rng(5)
    for r in (0, 1, 2):
        ps = IR.plant_groups(ev_, works, CUTOFF, r, node_ids=node_ids, exclude_ids=excl | members_before,
                             context_max_id=int(st["context"]["event_id"].max()), k=3, **PLANT_TEST)
        members_before |= set(ps.members)
        inj = s45 / f"inj{r}"
        saved = IR.save_planted(ps, inj)
        (inj / "checks.json").write_text(json.dumps({"r": r, "stop_reasons": [], "noted": [], **saved}))
        rows = ps.events[ps.events["event_id"].isin(ps.truth["event_id"])]
        meta = inject_dyglib_dataset(drive / "tgn" / "data", "full", rows, drive / "tgn" / f"data_inj{r}",
                                     f"full_inj{r}", cutoff=CUTOFF, planted_sha256=saved["planted_sha256"],
                                     batch_size=200, max_batch_size=None)
        d30 += [inj / n for n in (*saved["files"], "meta.json", "checks.json")]
        d30 += [drive / "tgn" / f"data_inj{r}" / n for n in meta["files"].values()]
        scores, emb = fake_outputs(ps.events["event_id"].to_numpy(), 0)
        cp = reference_overlap(_canonical_events(ps.events), context=st["context"])
        IR.run_injected_cells(ps, data, {"tgn_scores": scores, "tgn_embeddings": emb}, s45, context=st["context"],
                              coupling=cp, cfg=cfg, tags={"commit": "t", "host": {"cpu": "stored-host"}},
                              cells=("full", "no_curvature", "full_learned"))
        IR.run_injected_cells(ps, data, {}, c0, context=st["context"], coupling=cp, cfg=cfg,
                              tags={"commit": "t", "host": {"cpu": "stored-host"}, "tgn_infer": None},
                              cells=("no_temporal",))
        can_r = _canonical_events(ps.events)
        fr = {}
        for name, f in counting_controls(can_r, st["context"], cp).items():
            fr[name] = {"path": str(put(inj / "scores" / f"{name}.parquet", f)), "family": "control",
                        "neutral": None, "route": "full"}
        for m in ("xgboost", "cola", "tier1_venue_gini", "tier1_rank_avg", "tier1_burst_z", "tier1_ref_overlap"):
            fr[m] = {"path": str(put(inj / "scores" / f"{m}.parquet",
                                     pd.DataFrame({"event_id": can_r["event_id"].to_numpy(),
                                                   "score": rng.standard_normal(len(can_r))}))),
                     "family": "baseline" if m in ("xgboost", "cola") else "tier1", "neutral": None, "route": "full"}
        (inj / "scores" / "frames.json").write_text(json.dumps(fr))
        put(inj / "coupling.parquet", cp[["event_id", "overlap"]])
        cos = pd.DataFrame({"event_id": can_r["event_id"].to_numpy(),
                            "cosine": embedding_cosine(can_r, st["embeddings"])})
        put(inj / "cosine.parquet", cos)
        manifest(inj / "manifest_D3cpu.json", [Path(f["path"]) for f in fr.values()]
                            + [inj / "scores" / "frames.json", inj / "coupling.parquet", inj / "cosine.parquet"])
        c0_files.append(put(c0 / f"inj{r}" / "scores" / "text_cosine.parquet", C0X.text_cosine_frame(cos)))
    manifest(s45 / "manifest_D3.0.json", d30, step="D3.0")
    manifest(c0 / "manifest_C0.json", c0_files, step="C0 idea 1")
    (s45 / "d4_projection.json").write_text(json.dumps({"cartel_delta_s_one_realisation": 1.0}))
    (s45 / "gpu_stack.json").write_text(json.dumps({"same_stack": True, "drift_tol": {"p_link": 1e-12}}))
    (c0 / "source_check").mkdir(parents=True)
    (c0 / "source_check" / "summary.json").write_text(json.dumps({"notes": []}))
    # D4's anchor tables in the repository: `full` and full - dst_age, with this world's draws
    d4 = C0X.c0_tables(C0X.run_c0({
        "out": str(tmp / "d4"), "labels": str(drive / "event_labels.parquet"), "slice_works": str(drive / "works.parquet"),
        "n_draws": N_DRAWS, "seed": 0, "delta_groups": None, "record_cells": ["full"],
        "deltas": [["full", "dst_age"]],
        "realisations": [{"r": r, "planted": str(s45 / f"inj{r}"),
                          "cells": {"full": str(s45 / f"inj{r}" / "runs" / "full_0")},
                          "frames": {"dst_age": {"path": str(s45 / f"inj{r}" / "scores" / "dst_age.parquet"),
                                                 "family": "control"}}} for r in (0, 1, 2)]}))
    old = root / "repo" / "results" / "s44_s45_2026-11"
    old.mkdir(parents=True)
    d4["injection_main"].to_csv(old / "injection_main.csv", index=False)
    d4["injection_delta"].to_csv(old / "injection_delta.csv", index=False)
    shutil.rmtree(tmp)
    # the fake repository's yaml: the synthetic stream's period, few rounds and shuffles, no alarm on a healthy run
    split_t = pd.read_parquet(matrix / "full_0" / "scores.parquet", columns=["t", "split"])
    mask = LD.make_mask(works, pd.read_parquet(drive / "labels.parquet"))
    set_yaml(root / "repo", periods__B=int(split_t.loc[split_t["split"] == "train", "t"].max()), periods__C=CUTOFF,
             fit__num_boost_round=8, rehearsal__n_shuffles=4, mask_expected_count=int(len(mask)),
             alarms__a__above=1.01, alarms__b__below=-1.0, alarms__c__n_se=1e9)
    return {"root": root, "st": st}


def copy_world(w: dict, new: Path) -> dict:
    shutil.copytree(w["root"], new)
    return {"root": new, "st": w["st"]}


def session(w: dict, monkeypatch) -> tuple:
    """A fresh Colab session (globals) on world w, with the fake TGN and torch; returns (g, released)."""
    released = []
    monkeypatch.setattr(TI, "infer_tgn", fake_infer_tgn)
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    monkeypatch.setenv("CITECURV_PYGOD", "1")
    return make_g(w["root"], w["st"], released), released


def snapshot(*folders):
    """{path below the world's drive/ folder: sha256} of every file under the folders."""
    import hashlib

    out = {}
    for folder in folders:
        for p in sorted(Path(folder).rglob("*")):
            if p.is_file():
                parts = p.parts
                key = "/".join(parts[len(parts) - parts[::-1].index("drive"):])
                out[key] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def learn(w) -> Path:
    return w["root"] / "drive" / "eval" / "learner"


def stored_roots(w):
    e = w["root"] / "drive" / "eval"
    return [e / "s44", e / "s45", e / "c0_idea1", e / "matrix"]


class _Done:
    def __init__(self, stdout):
        self.stdout, self.stderr, self.returncode = stdout, "", 0


def run_steps(w, steps, monkeypatch, *, host=None):
    """Run the named cells in one session each (a Colab session per step, as the runbook orders them); returns the
    printed output and the release lines."""
    import contextlib
    import io
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done("PASSED tests/x.py::t\n1 passed in 1.0s\n"))
    out, released = io.StringIO(), []
    for step, consts in steps:
        g, rel = session(w, monkeypatch)
        if host is not None:
            g["host_fingerprint"] = lambda: dict(host)
        with contextlib.redirect_stdout(out):
            run_cell(g, step, consts)
        released += rel
    return out.getvalue(), released


# ----------------------------------------------------------------------------- fixtures: the healthy chain


@pytest.fixture(scope="module")
def st():
    return stream()


@pytest.fixture(scope="module")
def world0(st, tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("learner_cells") / "w", st)


@pytest.fixture(scope="module")
def after_k3a(world0, tmp_path_factory):
    w = copy_world(world0, tmp_path_factory.mktemp("k3a") / "w")
    w["before"] = snapshot(*stored_roots(w))
    with pytest.MonkeyPatch.context() as mp:
        w["out"], w["released"] = run_steps(w, [("K0", None), ("K1", K1_CONST), ("K2", None), ("K3a", None)], mp)
    return w


NOTICE_WORLD = '{"main": {"rows": 1, "positives": 0}, "unseen": {"positives": 0}}'  # K3b's notice count here


@pytest.fixture(scope="module")
def after_k3b(after_k3a, tmp_path_factory):
    w = copy_world(after_k3a, tmp_path_factory.mktemp("k3b") / "w")
    w["before"] = after_k3a["before"]
    set_yaml(w["root"] / "repo", stage_t__status="deferred")  # set after K3a, as the plan orders it (ruling R33)
    with pytest.MonkeyPatch.context() as mp:
        out, rel = run_steps(w, [("K3f", {"ALLOW_DIRTY_TREE": "True"}),
                                 ("K3b", {"N_DRAWS": str(N_DRAWS), "NOTICE_EXPECTED": NOTICE_WORLD})], mp)
    w["out"], w["released"] = after_k3a["out"] + out, after_k3a["released"] + rel
    return w


def fresh(w, tmp_path):
    new = copy_world(w, tmp_path / "w")
    new["before"] = w.get("before")
    return new


K0_PYALEX = ("_____ test_check_key_reports_calls_not_counted _____\n>   import pyalex\n"
             "E   ModuleNotFoundError: No module named 'pyalex'\n")
K0_OTHER = "_____ test_default_period_is_unchanged _____\nE   AssertionError: assert 'a' == 'b'\n"


def run_k0(w, monkeypatch, sections, lines):
    """K0 alone on world w, with the suite's output made of the given failure sections and FAILED lines."""
    import contextlib
    import io
    import subprocess

    text = ("=" * 10 + " FAILURES " + "=" * 10 + "\n" + "".join(sections) + "=" * 10 + " short test summary info "
            + "=" * 10 + "\nPASSED tests/x.py::t\n" + "".join(f"FAILED {t}\n" for t in lines)
            + f"{len(lines)} failed, 1 passed in 1.0s\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done(text))
    g, released = session(w, monkeypatch)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run_cell(g, "K0")
    assert released == ["K0 finished"]
    return out.getvalue()


# ----------------------------------------------------------------------------- K0 to K3b


def test_k0_allows_only_the_pyalex_failures(world0, tmp_path, monkeypatch):
    # broken: K0 failing on the pyalex tests the eval install cannot run (the K0 run of 2026-12-22), or an allowance
    # that also lets a failure with another cause through
    pyalex_id = "tests/test_openalex.py::test_check_key_reports_calls_not_counted"
    other_id = "tests/test_inject_period.py::test_default_period_is_unchanged"
    out = run_k0(fresh(world0, tmp_path / "a"), monkeypatch, [K0_PYALEX], [pyalex_id])
    assert "K0 PASS" in out and "failures not allowed: none" in out and pyalex_id in out
    out = run_k0(fresh(world0, tmp_path / "b"), monkeypatch, [K0_PYALEX, K0_OTHER], [pyalex_id, other_id])
    assert "K0 FAIL: report to Maor" in out and "K0 PASS" not in out
    assert f"failures not allowed: ['{other_id}']" in out
    # the same file with another cause than the missing pyalex is not allowed either
    other_cause = K0_PYALEX.replace("ModuleNotFoundError: No module named 'pyalex'", "AssertionError: 500 != 429")
    out = run_k0(fresh(world0, tmp_path / "c"), monkeypatch, [other_cause], [pyalex_id])
    assert "K0 FAIL: report to Maor" in out


def test_healthy_run_k0_to_k3b(after_k3b):
    # broken: any name, keyword, path or column of a cell that the earlier cells, the library or the stored steps do
    # not have; a gate that fails on a healthy run; a write under a stored root; results that never reach the output
    w = after_k3b
    L = learn(w)
    assert w["released"] == ["K0 finished", "K1 finished", "K2 finished", "K3a finished", "K3f finished",
                             "K3b finished"]
    assert snapshot(*stored_roots(w)) == w["before"], "a cell changed a file under a stored root"
    k1 = json.loads((L / "manifest_K1.json").read_text())
    assert k1["realisations"] == [10, 11, 12] and min(k1["counts"].values()) >= 20
    # K1's ring report (amendment of 2026-12-22): per ring in checks.json, and beside the stored test rings
    for r in (10, 11, 12):
        chk = json.loads((L / f"inj{r}" / "checks.json").read_text())
        assert chk["rings"] and all(np.isfinite(x["pool_at_pick"]) for x in chk["rings"]) and "skipped_short" in chk
    cmp_ = json.loads((L / "ring_comparison_K1.json").read_text())
    assert {x["side"] for x in cmp_["rows"]} == {"learning", "test"} and cmp_["test"] == [0, 1, 2]
    assert any(k.endswith("ring_comparison_K1.json") for k in k1["files"])
    assert "not computable for the stored test rings" in w["out"]
    drive = w["root"] / "drive"
    for r in (10, 11, 12):
        assert (drive / "tgn" / f"data_inj{r}" / f"ml_full_inj{r}.csv").exists()
        assert json.loads((drive / "tgn" / "infer" / f"TGN_full_seed0_inj{r}" / "done.json").read_text())[
            "p_link_check"]["status"] == "PASS"
        t = pd.read_parquet(L / f"inj{r}" / "table_val.parquet")
        assert set(t["split"]) == {"val"} and LD.code_record_path(L / f"inj{r}" / "table_val.parquet").exists()
        gates = json.loads((L / f"inj{r}" / "gates_K3a.json").read_text())
        assert {v["status"] for v in gates.values()} == {"PASS"}
    assert not (drive / "tgn" / "infer" / "TGN_full_seed0_inj0").exists()  # no stored realisation re-scored
    assert json.loads((L / "drive_budget.json").read_text())["need_gb"]["K2"] >= 20
    probes = json.loads((L / "probes.json").read_text())
    assert {"fit_s", "contribs_s", "tier1_s", "table_s"} <= set(probes)
    cross = list(L.glob("cross_host_*.json"))
    assert len(cross) == 1 and json.loads(cross[0].read_text())["status"] == "PASS"
    fr = json.loads((L / "freeze.json").read_text())
    assert len(fr["boosters"]) == 9 * 4 + 4 * 3 and fr["stage_t"]["status"] == "deferred"
    assert (L / "opened.json").exists() and (L / "manifest_K3.json").exists()
    summary = json.loads((L / "records" / "summary.json").read_text())
    assert {"claim_1", "claim_2", "claim_3"} <= set(summary["claims"]) and summary["lines"]
    # the notice rule: counted by the cell before the opening, and left out of the report's real-case views
    assert "retraction notices leaving (rows, positives): {'main': {'rows': 1, 'positives': 0}" in w["out"]
    assert summary["notices"]["main"] == {"rows": 1, "positives": 0}
    assert any(ln.startswith("retraction notices left out") for ln in summary["lines"])
    spec = json.loads((L / "spec_K3b.json").read_text())
    assert set(spec["natural"]["titles"]) == {"works", "cited_joint"}
    assert json.loads((L / "records" / "anchor.json").read_text())["status"] == "PASS"
    assert json.loads((L / "same_as_stored_inj0.json").read_text())["status"] == "PASS"
    for name in ("freeze.json", "summary.json", "rehearsal.json", "probes.json"):
        assert f"=== FILE {name} sha256 " in w["out"] and f"=== END {name}" in w["out"]


def test_k3b_without_freeze_stops(after_k3a, tmp_path, monkeypatch):
    # broken: the opening runs on boosters nobody froze, or the stop comes after a table was built
    w = fresh(after_k3a, tmp_path)
    with pytest.raises(RuntimeError, match="STOP: K3b: eval/learner/freeze.json does not exist"):
        run_steps(w, [("K3b", {"N_DRAWS": str(N_DRAWS)})], monkeypatch)
    assert not (learn(w) / "opened.json").exists() and not (learn(w) / "tables").exists()
    assert len(list((learn(w) / "errors").glob("error_K3b_*.txt"))) == 1


def test_k3b_stops_on_a_wrong_notice_count(after_k3a, tmp_path, monkeypatch):
    # broken: the opening goes ahead when the notice rule's count differs from the count of 2026-12-22 (the cell's
    # own expected count, 39 rows and 19 positives, is not this world's 1 row)
    w = fresh(after_k3a, tmp_path)
    set_yaml(w["root"] / "repo", stage_t__status="deferred")
    with pytest.raises(RuntimeError, match="STOP: K3b: the retraction-notice count differs from the count of "
                                           "2026-12-22: main rows: 1 instead of 39; main positives: 0 instead of 19"):
        run_steps(w, [("K3f", {"ALLOW_DIRTY_TREE": "True"}), ("K3b", {"N_DRAWS": str(N_DRAWS)})], monkeypatch)
    assert not (learn(w) / "opened.json").exists() and not (learn(w) / "records" / "summary.json").exists()


def test_k3f_needs_an_acknowledged_alarm(after_k3a, tmp_path, monkeypatch):
    # broken: K3f freezes over an alarm Maor never acknowledged, or pays for 48 fits before refusing
    w = fresh(after_k3a, tmp_path)
    L = learn(w)
    set_yaml(w["root"] / "repo", stage_t__status="deferred")
    alarm = [{"name": "a", "row": "learner_cheap", "level": "blatant", "value": 0.999}]
    (L / "alarm.json").write_text(json.dumps(alarm))
    with pytest.raises(RuntimeError, match="STOP: K3f: an alarm has no entry"):
        run_steps(w, [("K3f", {"ALLOW_DIRTY_TREE": "True"})], monkeypatch)
    assert not (L / "freeze.json").exists() and not (L / "boosters").exists()
    (L / "alarm_ack.json").write_text(json.dumps([{"name": "a", "level": "blatant", "date": "2026-12-21",
                                                   "words": "the blatant level is easy, not broken",
                                                   "reason": "the synthetic rings are easy"}]))
    run_steps(w, [("K3f", {"ALLOW_DIRTY_TREE": "True"})], monkeypatch)
    assert json.loads((L / "freeze.json").read_text())["alarm_ack"][0]["words"].startswith("the blatant")


def test_k3f_refuses_unrehearsed_code_until_k3r(after_k3a, tmp_path, monkeypatch):
    # broken: a pinned file changed after K3a's rehearsal is frozen unrehearsed, or K3r does not make K3f pass, or a
    # stale learning table survives K3r
    w = fresh(after_k3a, tmp_path)
    L, repo = learn(w), w["root"] / "repo"
    set_yaml(repo, stage_t__status="deferred")  # set after K3a: not a reason to refuse (ruling R33)
    dec = repo / "src" / "citecurv" / "eval" / "learner" / "decide.py"
    dec.write_text(dec.read_text(encoding="utf-8") + "\n# a fix between K3a and K3f\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="STOP: K3f: the rehearsal ran on other pinned code"):
        run_steps(w, [("K3f", {"ALLOW_DIRTY_TREE": "True"})], monkeypatch)
    rec = LD.code_record_path(L / "inj11" / "table_val.parquet")
    old_table = pd.read_parquet(L / "inj11" / "table_val.parquet")
    stale = json.loads(rec.read_text())
    stale[next(iter(stale))] = "0" * 64
    rec.write_text(json.dumps(stale))
    import citecurv.eval.inject_run as IRm

    monkeypatch.setattr(IRm, "run_base_cells", lambda *a, **k: pytest.fail("K3r ran a base cell"))
    monkeypatch.setattr(IRm, "run_injected_cells", lambda *a, **k: pytest.fail("K3r ran an injected cell"))
    out, rel = run_steps(w, [("K3r", None)], monkeypatch)
    assert rel == ["K3r finished"] and "inj11: table rebuilt" in out and "inj10: table rebuilt" not in out
    pd.testing.assert_frame_equal(pd.read_parquet(L / "inj11" / "table_val.parquet"), old_table)
    run_steps(w, [("K3f", {"ALLOW_DIRTY_TREE": "True"})], monkeypatch)
    assert (L / "freeze.json").exists()


def _rewrite_done(d: Path):
    done = json.loads((d / "done.json").read_text())
    from citecurv.eval.baselines.curvgad_io import file_sha256

    done["scores_sha256"] = file_sha256(d / "tgn_event_scores.parquet")
    (d / "done.json").write_text(json.dumps(done))


def test_k3a_stops_on_a_tampered_pre_boundary_tgn_score(after_k3a, tmp_path, monkeypatch):
    # broken: a learning stream's TGN outputs on t <= B differ from the stored seed-0 outputs and K3a fits anyway
    w = fresh(after_k3a, tmp_path)
    d = w["root"] / "drive" / "tgn" / "infer" / "TGN_full_seed0_inj10"
    s = pd.read_parquet(d / "tgn_event_scores.parquet")
    s.loc[s.index[5], "p_link"] += 0.01  # an early row: t <= B
    s.to_parquet(d / "tgn_event_scores.parquet", index=False)
    _rewrite_done(d)
    with pytest.raises(RuntimeError, match="STOP: inj10: the TGN outputs of rows with t <= B differ"):
        run_steps(w, [("K3a", None)], monkeypatch)


def test_k3a_cross_host_check_stops(after_k3a, tmp_path, monkeypatch):
    # broken: this host's components differ from the stored runs by more than the stored runs' own spread and K3a
    # goes on; or a spread is "measured" from a single stored run
    w = fresh(after_k3a, tmp_path)
    e = w["root"] / "drive" / "eval"
    for p in (e / "matrix" / "real_orcdir" / "runs" / "full_0", e / "s45" / "base" / "host_0stored" / "runs" / "full_0"):
        f = pd.read_parquet(p / "scores.parquet")
        i = int(np.flatnonzero(np.isfinite(f["s_geom"].to_numpy()))[0])
        f.loc[f.index[i], "s_geom"] += 1e-3  # the same change in both stored runs: their spread stays 0
        f.to_parquet(p / "scores.parquet", index=False)
    with pytest.raises(RuntimeError, match="STOP: cross-host check: this host's components differ"):
        run_steps(w, [("K3a", None)], monkeypatch)
    w2 = fresh(after_k3a, tmp_path / "one")
    shutil.rmtree(w2["root"] / "drive" / "eval" / "s45" / "base")
    with pytest.raises(RuntimeError, match="STOP: cross-host check: 1 stored natural full run"):
        run_steps(w2, [("K3a", None)], monkeypatch)


# ----------------------------------------------------------------------------- stage S


def test_stage_s_runs_after_k3b(after_k3b, tmp_path, monkeypatch):
    # broken: S2 runs without the first result or without S2f; a seed-k cell before the cross-host check; S2f on a
    # second host without its own seed-0 base cell, or a write of seed 0's files from a seed-k cell
    w = fresh(after_k3b, tmp_path)
    L = learn(w)
    k3 = (L / "manifest_K3.json").read_bytes()
    with pytest.raises(RuntimeError, match="STOP: S2: freeze_seed_1.json does not exist"):
        run_steps(w, [("S2", {"N_DRAWS": str(N_DRAWS)})], monkeypatch)
    (L / "manifest_K3.json").unlink()
    with pytest.raises(RuntimeError, match="STOP: S2: the first result"):
        run_steps(w, [("S2", {"N_DRAWS": str(N_DRAWS)})], monkeypatch)
    (L / "manifest_K3.json").write_bytes(k3)
    seed0 = snapshot(*(L / f"inj{r}" for r in (10, 11, 12)), L / "boosters")
    out, rel = run_steps(w, [("S1", None)], monkeypatch)
    second = {"cpu": "second-host"}
    out2, rel2 = run_steps(w, [("S2f", None), ("S2", {"N_DRAWS": str(N_DRAWS)})], monkeypatch, host=second)
    assert rel + rel2 == ["S1 seed 1 finished", "S2f seed 1 finished", "S2 seed 1 finished"]
    hk = IR.host_key(second)
    assert (L / "base" / f"host_{hk}" / "runs" / "full_0" / "metrics.json").exists()  # made by S2f on this host
    assert (L / "seed_1" / "base" / f"host_{hk}" / "runs" / "no_curvature_0" / "metrics.json").exists()
    assert json.loads((L / "seed_1" / f"cross_host_{hk}.json").read_text())["status"] == "PASS"
    fs = json.loads((L / "freeze_seed_1.json").read_text())
    assert len(fs["boosters"]) == 36
    assert (L / "seed_1" / "manifest_S_1.json").exists()
    assert list((L / "seed_1" / "records").rglob("seed_points.csv"))
    assert snapshot(*(L / f"inj{r}" for r in (10, 11, 12)), L / "boosters") == seed0
    assert snapshot(*stored_roots(w)) == w["before"]
    for r in (10, 11, 12, 0, 1, 2):
        assert (w["root"] / "drive" / "tgn" / "infer" / f"TGN_full_seed1_inj{r}" / "done.json").exists()


# ----------------------------------------------------------------------------- stage U and the X cells


def members(path):
    return set(pd.read_parquet(path)["work_id"].astype(str))


def test_stage_u_runs_after_k3b(after_k3b, tmp_path, monkeypatch):
    # broken: U0 starting from an empty exclusion set, a stored manifest or stack file rewritten, an X cell writing
    # outside eval/learner/u/, a later-stage run without its pooled reading, X2 on a second host without base cells
    w = fresh(after_k3b, tmp_path)
    L, e = learn(w), w["root"] / "drive" / "eval"
    stored = {p: (e / p).read_bytes() for p in ("s45/manifest_D3.0.json", "s45/gpu_stack.json",
                                                "c0_idea1/manifest_C0.json", "c0_idea1/source_check/summary.json")}
    n_d30 = len(json.loads((e / "s45" / "manifest_D3.0.json").read_text())["files"])
    out, rel = run_steps(w, [("U0", U0_CONST), ("X1", None), ("X2", {"RS": "[3]"})], monkeypatch)  # two fresh streams: the stream holds no more
    second = {"cpu": "second-host"}
    out2, rel2 = run_steps(w, [("X2", {"RS": "[4]"}), ("X3", {"N_DRAWS": str(N_DRAWS)})], monkeypatch,
                           host=second)
    assert rel + rel2 == ["U0 finished", "X1 stage U finished", "X2 stage U [3] finished",
                          "X2 stage U [4] finished", "X3 stage U finished"]
    assert {p: (e / p).read_bytes() for p in stored} == stored
    assert snapshot(*stored_roots(w)) == w["before"]
    g, _ = session(w, monkeypatch)
    g["learner_scope"]("check", family="K")
    assert len(g["verify_manifest"](e / "s45" / "manifest_D3.0.json")["files"]) == n_d30
    earlier = set()
    for p in [*(e / "s45").glob("inj*/members.parquet"), *L.glob("inj*/members.parquet")]:
        earlier |= members(p)
    fresh_m = [members(L / "u" / f"inj{r}" / "members.parquet") for r in (3, 4)]
    assert all(not (m & earlier) for m in fresh_m) and not (fresh_m[0] & fresh_m[1])
    assert json.loads((L / "u" / "known_answer_r0.json").read_text()) == {"planted_rows": True, "truth": True,
                                                                           "cartels": True}
    for host in (HOST, second):
        assert (L / "base" / f"host_{IR.host_key(host)}" / "runs" / "no_temporal_0" / "metrics.json").exists()
    summary = json.loads((L / "u" / "records" / "summary.json").read_text())
    assert summary["stage"] == "U" and set(summary["stage_u"]) == {"claim_1", "claim_2"}
    assert (L / "u" / "manifest_X3.json").exists()
    assert "=== FILE summary.json" in out2


def test_u0_stops_when_the_injector_changed(after_k3b, tmp_path, monkeypatch):
    # broken (ruling R29): the injector plants r = 0 differently from the stored inj0 and U0 plants inj3 to 5 anyway
    w = fresh(after_k3b, tmp_path)
    inj0 = w["root"] / "drive" / "eval" / "s45" / "inj0"
    rows = pd.read_parquet(inj0 / "planted_events.parquet")
    rows.loc[rows.index[0], "t"] += 1
    rows.to_parquet(inj0 / "planted_events.parquet", index=False)
    from citecurv.eval.baselines.curvgad_io import file_sha256

    meta = json.loads((inj0 / "meta.json").read_text())
    meta["files"]["planted_events.parquet"] = file_sha256(inj0 / "planted_events.parquet")
    (inj0 / "meta.json").write_text(json.dumps(meta))
    man = inj0.parent / "manifest_D3.0.json"
    m = json.loads(man.read_text())
    for k in ("eval/s45/inj0/planted_events.parquet", "eval/s45/inj0/meta.json"):
        m["files"][k] = file_sha256(w["root"] / "drive" / k)
    man.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="STOP: U0: the injector plants r = 0 differently"):
        run_steps(w, [("U0", U0_CONST)], monkeypatch)
    assert not (learn(w) / "u" / "inj3").exists()


def test_x3_stage_t_stops_on_its_status_and_its_pin(after_k3a, after_k3b, tmp_path, monkeypatch):
    # broken: stage T scored with its status "withdrawn", or with a manifest_T0.json other than the pinned one
    w = fresh(after_k3b, tmp_path / "a")
    L = learn(w)
    (L / "t").mkdir()
    (L / "t" / "manifest_T0.json").write_text(json.dumps({"realisations": [20]}))
    set_yaml(w["root"] / "repo", stage_t__status="withdrawn")
    with pytest.raises(RuntimeError, match="STOP: X3: stage T runs only with stage_t.status frozen or deferred"):
        run_steps(w, [("X3", {"STAGE": '"T"', "N_DRAWS": str(N_DRAWS)})], monkeypatch)
    w2 = fresh(after_k3a, tmp_path / "b")
    L2, repo = learn(w2), w2["root"] / "repo"
    gen = repo / "src" / "citecurv" / "eval" / "stage_t_generator.py"
    gen.write_text("# the stage T generator (a stand-in for the addendum's module)\n", encoding="utf-8")
    set_yaml(repo, stage_t__status="frozen", stage_t__generator="src/citecurv/eval/stage_t_generator.py")
    (L2 / "t").mkdir()
    (L2 / "t" / "manifest_T0.json").write_text(json.dumps({"realisations": [20]}))
    run_steps(w2, [("K3f", {"ALLOW_DIRTY_TREE": "True"})], monkeypatch)
    assert json.loads((L2 / "freeze.json").read_text())["stage_t"]["status"] == "frozen"
    (L2 / "manifest_K3.json").write_text("{}")
    (L2 / "t" / "manifest_T0.json").write_text(json.dumps({"realisations": [20], "changed": True}))
    with pytest.raises(RuntimeError, match="STOP: X3: the freeze or stage T's pin refused"):
        run_steps(w2, [("X3", {"STAGE": '"T"', "N_DRAWS": str(N_DRAWS)})], monkeypatch)


def test_k3r_stops_after_a_pipeline_change(after_k3a, tmp_path, monkeypatch):
    # broken (review L1): after a fix to pipeline.py, K3r re-stamped tables with the old run's components under the
    # new pipeline.py hash; only K3a's pipeline cells can rebuild them
    w = fresh(after_k3a, tmp_path)
    rec = LD.code_record_path(learn(w) / "inj10" / "table_val.parquet")
    r = json.loads(rec.read_text())
    r["src/citecurv/pipeline.py"] = "0" * 64
    rec.write_text(json.dumps(r))
    with pytest.raises(RuntimeError, match="STOP: K3r: .*pipeline.py.*run K3a again"):
        run_steps(w, [("K3r", None)], monkeypatch)
