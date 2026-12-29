"""Offline tests of the three stage U helper cells: u_heartbeat_cell.py, x2_continue_cell.py, x3_finish_cell.py.
Refusals on made-up folders, the good cases, a runtime lost in the middle and the rerun after it. Stubs stand in for
the notebook's setup cells and for citecurv; nothing here imports the real package or touches the repository or Drive.
Usage: python -I test_u_cells.py <u_cells dir>"""
import hashlib
import io
import json
import os
import shutil as _shutil
import sys
import tempfile
import threading
import time
import types
from contextlib import redirect_stdout
from pathlib import Path

import subprocess

import numpy as np
import pandas as pd

U = Path(sys.argv[1])
POPEN_CALLS = []  # heartbeat v2 starts a watcher process; here it is recorded, never started (test_hb_v2.py runs it)
subprocess.Popen = lambda args, **kw: POPEN_CALLS.append((list(args), kw))
HBC = (U / "u_heartbeat_cell.py").read_text(encoding="utf-8")
X2C = (U / "x2_continue_cell.py").read_text(encoding="utf-8")
X3F = (U / "x3_finish_cell.py").read_text(encoding="utf-8")
FP_LOST = {"cpu": "lost-cpu", "vcpus": 8}
FP_HERE = {"cpu": "here-cpu", "vcpus": 8}
FP_OTHER = {"cpu": "other-cpu", "vcpus": 8}
SENTINEL = 0.4242123  # every made-up score; it must never appear in a cell's output
COMMIT = "996dc3529fa70fd87a7902238384716d044d0eb3"
METHODS = ("full", "no_curvature", "no_temporal", "full_learned", "xgboost", "cola", "tier1_venue_gini",
           "tier1_rank_avg", "tier1_burst_z", "tier1_ref_overlap", "dst_age", "coupling_share", "cited_ref_count",
           "citing_ref_count", "text_cosine")
BASE_CELLS = ["full", "no_curvature", "full_learned", "no_temporal"]


def host_key(host):
    return hashlib.sha256(json.dumps(host, sort_keys=True, default=str).encode()).hexdigest()[:8]


HK = host_key(FP_LOST)
STATE = {}


def code_record_path(p):
    p = Path(p)
    return p.with_name(p.name.split(".")[0] + ".code.json")


def scores_frame(n=4):
    return pd.DataFrame({"event_id": np.arange(n), "score": np.full(n, SENTINEL)})


def install_fake_modules():
    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
        return m

    def _finished(run_dir):
        mp = Path(run_dir) / "metrics.json"
        return json.loads(mp.read_text()) if mp.is_file() else None

    def check_freeze(learn, repo):
        if STATE.get("freeze_bad"):
            raise ValueError("freeze changed")

    def run_learner(spec):
        STATE["run_learner_calls"] = STATE.get("run_learner_calls", 0) + 1
        STATE["spec_seen"] = spec
        learn = Path(spec["out_dir"])
        op = learn / "opened.json"
        rec = json.loads(op.read_text()) if op.exists() else {"openings": []}
        rec["openings"].append({"stage": spec["stage"], "commit": spec["commit"], "at": "t"})
        op.write_text(json.dumps(rec))
        if STATE.get("lose_in_reading"):
            raise SystemExit("runtime lost inside run_learner")
        out = learn / "u" / "records"
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps({"lines": [f"claim_1 {SENTINEL}"]}))
        (out / "delta_main_a.json").write_text("{}")
        (learn / "u" / "report_tables").mkdir(parents=True, exist_ok=True)
        (learn / "u" / "report_tables" / "tables.md").write_text(str(SENTINEL))
        return [1, 2, 3, 4]

    def tripwire(*a, **k):
        raise AssertionError("a skipped step was called")

    for n in ("citecurv", "citecurv.curvature", "citecurv.eval", "citecurv.eval.learner", "citecurv.eval.baselines"):
        mod(n)
    mod("citecurv.curvature.overlap",
        reference_overlap=lambda ev, context=None: pd.DataFrame({"event_id": [0, 1], "overlap": [SENTINEL] * 2}))
    abl = mod("citecurv.eval.ablation", _finished=_finished)
    c0x = mod("citecurv.eval.c0_checks", text_cosine_frame=lambda cos: scores_frame())
    b = mod("citecurv.eval.baselines.run_s44",
            tier_scores=lambda *a, **k: ({m: scores_frame() for m in ("xgboost", "tier1_venue_gini", "tier1_rank_avg",
                                                                      "tier1_burst_z", "tier1_ref_overlap")},
                                         {"neutral": {}}),
            snapshot_time=lambda track, cutoff, ev: 99, write_pygod_job=lambda d, det, **k: Path(d) / "job.json")
    mod("citecurv.eval.baselines.pygod_tier", snapshot_edges=lambda ev, t, ids, undirected=True: (None, None, None))
    mod("citecurv.eval.baselines.tier2_xgb", embedding_cosine=lambda ev, emb: np.full(len(ev), SENTINEL))
    mod("citecurv.eval.controls",
        counting_controls=lambda ev, ctx, cp: {m: scores_frame() for m in ("dst_age", "coupling_share",
                                                                             "cited_ref_count", "citing_ref_count")})
    mod("citecurv.eval.inject_run", host_key=host_key, load_planted=lambda d, ev: types.SimpleNamespace(events=ev),
        run_base_cells=tripwire, run_injected_cells=tripwire, injected_calibration=tripwire)
    dec = mod("citecurv.eval.learner.decide", check_freeze=check_freeze, COMPARISON_A=METHODS,
              COMPARISON_T=tuple(m for m in METHODS if m not in ("no_temporal", "full_learned", "cola")),
              code_record_path=code_record_path)
    mod("citecurv.eval.learner.report", run_learner=run_learner)
    sys.modules["citecurv.eval"].ablation = abl
    sys.modules["citecurv.eval"].c0_checks = c0x
    sys.modules["citecurv.eval.baselines"].run_s44 = b
    sys.modules["citecurv.eval.learner"].decide = dec


class FakeMem:
    def __init__(self):
        self.phase, self.peaks = "start", {"start": 1.5}

    def set(self, p):
        self.phase = p
        self.peaks.setdefault(p, 2.0)


def make_globals(tmp, full, learn, fp=FP_HERE):
    g = {"__name__": "__cellrun__"}
    ev = full / "eval"

    def W(p):
        p = Path(os.path.normpath(str(p)))
        scope = STATE.get("scope")
        if scope is None:
            raise RuntimeError(f"refused: no scope, not writing {p}")
        if str(p).startswith(str(tmp / "local")) or str(p).startswith(str(learn / "base")):
            return p
        if not str(p).startswith(str(scope["root"])):
            raise RuntimeError(f"refused write {p} outside {scope['root']}")
        return p

    def learner_scope(step, *, family, k=0, root=None, realisations=()):
        if family in ("U", "X") and (root is None or not str(root).startswith(str(learn / "u"))):
            raise ValueError(f"bad root {root}")
        STATE["scope"] = {"step": step, "family": family, "root": Path(root), "realisations": list(realisations)}
        STATE.setdefault("scopes", []).append((step, family))
        print(f"{step}: writes under [{root}]", flush=True)

    def put_json(path, obj):
        p = W(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, default=str))
        return p

    def put_frame(path, frame):
        p = W(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)
        return p

    def write_manifest(path, files, **extra):
        missing = [str(f) for f in files if not Path(f).exists()]
        if missing:
            raise AssertionError(f"manifest lists missing files {missing}")
        m = {"files": {str(f): "sha" for f in files}, **extra}
        put_json(path, m)
        return m

    def stop(why):
        print("STOP:", why, flush=True)
        raise RuntimeError(f"STOP: {why}")

    class _Dog:
        def cancel(self):
            STATE["dog_cancelled"] = True

    class _Sh:
        @staticmethod
        def disk_usage(p):
            return _shutil.disk_usage(str(tmp) if str(p) == "/content" else p)

    def load_inputs():
        g["INPUTS"].update(events=pd.DataFrame({"event_id": [0, 1], "src_id": ["a", "b"], "dst_id": ["c", "d"],
                                                "t": [1, 2]}), context=None, works=None, embeddings=None,
                           labels=None, cfg={"baselines": {}})

    def budget_check(step):
        if STATE.get("budget_bad"):
            stop(f"0.0 GB free on Drive, {step} needs 42.9 GB")

    def verify_manifest(p, prefix=None):
        if STATE.get("verify_bad") and STATE["verify_bad"] in str(p):
            stop(f"manifest {p} does not verify")
        return {}

    def run_pygod(job, *, wall_s, stale_s=900):
        if STATE.get("lose_in_cola"):
            raise SystemExit("runtime lost inside CoLA")
        sp = tmp / "local" / "cola_scores.parquet"
        sp.parent.mkdir(parents=True, exist_ok=True)
        scores_frame().to_parquet(sp)
        return {"status": STATE.get("cola_status", "ok"), "scores": str(sp), "fit_s": 1.0}

    g.update(
        Path=Path, json=json, time=time, os=os, shutil=_Sh, gc=__import__("gc"), pd=pd, np=np,
        LEARN=learn, LEARN_BASE=learn / "base", EVAL=ev, DRIVE=full, LOCAL=tmp / "local", REPO_DIR=str(tmp / "repo"),
        COMMIT=COMMIT, CUTOFF=19446, INPUTS={}, MEM=FakeMem(),
        learner_cfg=lambda: {}, learner_scope=learner_scope, W=W, put_json=put_json, put_frame=put_frame,
        write_manifest=write_manifest, stop=stop, start_watchdog=lambda h, why="": _Dog(),
        release_on_error=lambda s: None, release=lambda why: STATE.setdefault("released", []).append(why),
        budget_check=budget_check, verify_manifest=verify_manifest, load_inputs=load_inputs,
        free_inputs=lambda: g["INPUTS"].clear(), host_fingerprint=lambda: dict(fp), _canonical_events=lambda e: e,
        node_features=lambda: ([None, "a", "b"],), feature_files=lambda folder: {},
        pygod_kw=lambda cfg: {}, run_pygod=run_pygod,
        pygod_routes=lambda: {"cola": {"route": STATE.get("cola_route", "full")}},
        elapsed_h=lambda t0: (time.time() - t0) / 3600, table_files=lambda p: [Path(p), code_record_path(p)],
        learning_streams=lambda: [10, 11, 12], show_file=lambda p: STATE.setdefault("shown", []).append(str(p)),
    )
    return g


def run_cell(src, call, g):
    src = src.rsplit("try:\n", 1)[0] + f"try:\n    {call}\nfinally:\n    pass\n"
    buf = io.StringIO()
    err = None
    with redirect_stdout(buf):
        try:
            exec(compile(src, "<cell>", "exec"), g)
        except (RuntimeError, SystemExit, AssertionError, ValueError, OSError, KeyError, TypeError) as e:
            err = f"{type(e).__name__}: {e}"
    return err, buf.getvalue()


# ----------------------------------------------------------------------------- made-up Drive of stage U


def build(tmp: Path):
    full = tmp / "full"
    learn = full / "eval" / "learner"
    u = learn / "u"
    for p in (learn / "manifest_K3.json", u / "manifest_U0.json"):
        p.parent.mkdir(parents=True, exist_ok=True)
    (learn / "manifest_K3.json").write_text("{}")
    (u / "manifest_U0.json").write_text(json.dumps({"realisations": [3, 4, 5]}))
    for r in (3, 4, 5):
        d = u / f"inj{r}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "checks.json").write_text(json.dumps({"planted_sha256": "x"}))
        (d / "manifest_X2.json").write_text("{}")  # X2 done for every realisation (the X3 tests)
        for c in BASE_CELLS:
            rd = d / "runs" / f"{c}_0"
            rd.mkdir(parents=True, exist_ok=True)
            (rd / "metrics.json").write_text(json.dumps({"tags": {"host": FP_LOST}}))
            pd.DataFrame({"event_id": [0, 1], "split": ["test", "test"], "cold_start": [False, False],
                          "total": [SENTINEL] * 2}).to_parquet(rd / "scores.parquet", index=False)
    for c in BASE_CELLS:
        rd = learn / "base" / f"host_{HK}" / "runs" / f"{c}_0"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "metrics.json").write_text(json.dumps({"tags": {"host": FP_LOST}}))
    # X2 continue on inj4: its model cells and gates are there, its manifest is not
    d4 = u / "inj4"
    (d4 / "manifest_X2.json").unlink()
    gates = {f"injected_calibration_{c}": {"status": "PASS", "rule": "x",
                                           "value": {"differs": [], "inj": str(d4 / "runs" / f"{c}_0"),
                                                     "base": str(learn / "base" / f"host_{HK}" / "runs" / f"{c}_0")}}
             for c in BASE_CELLS}
    gates["tgn_drift"] = {"status": "PASS", "value": {"p_link": 0.0}, "rule": "x"}
    (d4 / "gates_X2.json").write_text(json.dumps(gates))
    (u / f"cross_host_{HK}.json").write_text(json.dumps({"status": "PASS", "host": HK, "tolerance": {}}))
    # X3 finish: spec_X3.json as cell 70 writes it, the tables, same_as_stored, the first test's spec
    for r in (10, 11, 12):
        (learn / f"inj{r}").mkdir(parents=True, exist_ok=True)
        (learn / f"inj{r}" / "table_val.parquet").write_text("x")
        (learn / f"inj{r}" / "truth.parquet").write_text("x")
    for name in ("event_labels.parquet",):
        (full / name).write_text("x")
    (learn / "slice_works.parquet").write_text("x")
    reals = []
    for r in (3, 4, 5):
        d = u / f"inj{r}"
        t = u / "tables" / f"inj{r}.parquet"
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text("x")
        code_record_path(t).write_text("{}")
        fpath = d / "scores" / "xgboost.parquet"
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text("x")
        reals.append({"r": r, "planted": str(d), "table": str(t),
                      "cells": {c: str(d / "runs" / f"{c}_0") for c in ("full", "no_curvature", "full_learned",
                                                                        "no_temporal")},
                      "frames": {"xgboost": {"path": str(fpath), "family": "baseline"}}})
    pooled = []
    for r in (0, 1, 2):
        pd_ = full / "eval" / "s45" / f"inj{r}"
        (pd_ / "runs" / "full_0").mkdir(parents=True, exist_ok=True)
        tt = learn / "tables" / f"inj{r}.parquet"
        tt.parent.mkdir(parents=True, exist_ok=True)
        tt.write_text("x")
        pooled.append({"r": r, "planted": str(pd_), "table": str(tt), "cells": {"full": str(pd_ / "runs" / "full_0")},
                       "frames": {}})
    (learn / "spec_K3b.json").write_text(json.dumps({"realisations": pooled}))
    spec = {"phase": "final", "stage": "U", "out_dir": str(learn), "repo_root": str(tmp / "repo"), "commit": COMMIT,
            "tgn_seed": 0, "labels": str(full / "event_labels.parquet"), "slice_works": str(learn / "slice_works.parquet"),
            "learning_tables": {r: str(learn / f"inj{r}" / "table_val.parquet") for r in (10, 11, 12)},
            "learning_truth": {r: str(learn / f"inj{r}" / "truth.parquet") for r in (10, 11, 12)},
            "realisations": reals, "pooled_realisations": pooled, "n_draws": 1000, "seed": 0}
    (u / "spec_X3.json").write_text(json.dumps(spec))  # the JSON round trip of cell 70's put_json
    (u / "same_as_stored_inj3.json").write_text(json.dumps({"status": "PASS", "value": {},
                                                            "cosine_recomputed": {"status": "PASS"}}))
    (learn / "opened.json").write_text(json.dumps({"openings": [{"stage": "first"}, {"stage": "S1"}, {"stage": "S1"},
                                                                {"stage": "S2"}]}))
    return full, learn, u


def fresh(fp=FP_HERE):
    STATE.clear()
    tmp = Path(tempfile.mkdtemp(prefix="ucells_"))
    full, learn, u = build(tmp)
    return tmp, full, learn, u, make_globals(tmp, full, learn, fp)


install_fake_modules()
results = []


def add(name, ok, info=""):
    results.append((name, bool(ok), info))


# ----------------------------------------------------------------------------- heartbeat side cell
tmp, full, learn, u, g = fresh()
before = set(g)
err, out = run_cell(HBC, 'U_HEARTBEAT_STOP = _u_heartbeat("X2")', g)
time.sleep(0.5)
hbs = sorted(u.glob("heartbeat_X2_*.txt"))
line = hbs[0].read_text() if hbs else ""
new_globals = sorted(set(g) - before - {"__builtins__"})
ev_ok = isinstance(g.get("U_HEARTBEAT_STOP"), threading.Event)
if ev_ok:
    g["U_HEARTBEAT_STOP"].set()
time.sleep(0.2)
alive = [t.name for t in threading.enumerate() if t.name.startswith("u_heartbeat_")]
add("heartbeat: one file, a line with step and phase", err is None and len(hbs) == 1 and "| step X2 | phase start |" in line
    and "files in u/records 0" in line, (err or "") + " | " + line.strip()[:160])
add("heartbeat: scope U under u/, then replaced by the step's own", STATE.get("scopes") == [("U heartbeat", "U")], "")
add("heartbeat: leaves only U_HEARTBEAT_STOP (the function is deleted by the real cell's finally)",
    [n for n in new_globals if n != "_u_heartbeat"] == ["U_HEARTBEAT_STOP"], str(new_globals))
add("heartbeat: the thread stops on U_HEARTBEAT_STOP.set()", ev_ok and not alive, str(alive))
err, out = run_cell(HBC, 'U_HEARTBEAT_STOP = _u_heartbeat("X9")', make_globals(tmp, full, learn))
add("heartbeat: refuses an unknown step", err is not None and "not one of" in err, err or "")
_shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- X2 continue
def x2_written(u):
    d = u / "inj4"
    return (d / "manifest_X2.json").exists() or (d / "scores" / "frames.json").exists() or (d / "cosine.parquet").exists()


def mutate_gates(u, fn):
    p = u / "inj4" / "gates_X2.json"
    gt = json.loads(p.read_text())
    fn(gt)
    p.write_text(json.dumps(gt))


def set_metrics(path, tags):
    (path / "metrics.json").write_text(json.dumps({"tags": tags}))


x2_cases = {
    "manifest_K3 missing": lambda u, l: (l / "manifest_K3.json").unlink(),
    "check_freeze refuses": lambda u, l: STATE.update(freeze_bad=True),
    "manifest_X2 already there": lambda u, l: (u / "inj4" / "manifest_X2.json").write_text("{}"),
    "gates_X2 missing": lambda u, l: (u / "inj4" / "gates_X2.json").unlink(),
    "cross_host missing": lambda u, l: (u / f"cross_host_{HK}.json").unlink(),
    "a gate FAIL": lambda u, l: mutate_gates(u, lambda g: g["injected_calibration_full_learned"].update(status="FAIL")),
    "a gate missing": lambda u, l: mutate_gates(u, lambda g: g.pop("injected_calibration_no_temporal")),
    "tgn_drift missing": lambda u, l: mutate_gates(u, lambda g: g.pop("tgn_drift")),
    "tgn_drift FAIL": lambda u, l: mutate_gates(u, lambda g: g["tgn_drift"].update(status="FAIL")),
    "an extra gate": lambda u, l: mutate_gates(u, lambda g: g.update(other={"status": "PASS"})),
    "a gate on another host's base": lambda u, l: mutate_gates(
        u, lambda g: g["injected_calibration_full"]["value"].update(
            base=g["injected_calibration_full"]["value"]["base"].replace(HK, "fe233e40"))),
    "a gate on another injected run": lambda u, l: mutate_gates(
        u, lambda g: g["injected_calibration_no_curvature"]["value"].update(
            inj=g["injected_calibration_no_curvature"]["value"]["inj"].replace("inj4", "inj3"))),
    "a gate with differs": lambda u, l: mutate_gates(
        u, lambda g: g["injected_calibration_full"]["value"].update(differs=["host"])),
    "cross_host FAIL": lambda u, l: (u / f"cross_host_{HK}.json").write_text(json.dumps({"status": "FAIL", "host": HK})),
    "cross_host of another host": lambda u, l: (u / f"cross_host_{HK}.json").write_text(
        json.dumps({"status": "PASS", "host": "fe233e40"})),
    "a base run unfinished": lambda u, l: (l / "base" / f"host_{HK}" / "runs" / "no_temporal_0" / "metrics.json").unlink(),
    "a model run unfinished": lambda u, l: (u / "inj4" / "runs" / "full_learned_0" / "metrics.json").unlink(),
    "a model run of another host": lambda u, l: set_metrics(u / "inj4" / "runs" / "full_0", {"host": FP_OTHER}),
    "a base run with no host tag": lambda u, l: set_metrics(l / "base" / f"host_{HK}" / "runs" / "full_0", {}),
    "Drive line refuses": lambda u, l: STATE.update(budget_bad=True),
    "CoLA route not full": lambda u, l: STATE.update(cola_route="capped"),
    "U0 manifest does not verify": lambda u, l: STATE.update(verify_bad="manifest_U0"),
    "D1 manifest does not verify": lambda u, l: STATE.update(verify_bad="manifest_D1"),
}
os.environ["CITECURV_PYGOD"] = "1"
for name, fn in x2_cases.items():
    tmp, full, learn, u, g = fresh()
    fn(u, learn)
    err, out = run_cell(X2C, f"_x2_continue(4, {HK!r})", g)
    ok = err is not None and "STOP:" in err and not x2_written(u) and "INPUTS" in g and not g["INPUTS"]
    if name == "manifest_X2 already there":
        ok = err is not None and "already exists" in err and not (u / "inj4" / "scores" / "frames.json").exists()
    add(f"X2 continue refusal: {name}", ok, (err or "no stop")[:140])
    _shutil.rmtree(tmp, ignore_errors=True)
tmp, full, learn, u, g = fresh()
os.environ.pop("CITECURV_PYGOD")
err, out = run_cell(X2C, f"_x2_continue(4, {HK!r})", g)
add("X2 continue refusal: CITECURV_PYGOD not set", err is not None and "CITECURV_PYGOD" in err and not x2_written(u),
    (err or "")[:140])
os.environ["CITECURV_PYGOD"] = "1"
_shutil.rmtree(tmp, ignore_errors=True)

tmp, full, learn, u, g = fresh()
err, out = run_cell(X2C, f"_x2_continue(4, {HK!r})", g)
d4 = u / "inj4"
man = json.loads((d4 / "manifest_X2.json").read_text()) if (d4 / "manifest_X2.json").exists() else {}
fr = json.loads((d4 / "scores" / "frames.json").read_text()) if (d4 / "scores" / "frames.json").exists() else {}
hbx = sorted(u.glob("heartbeat_X2_continue_inj4_*.txt"))
add("X2 continue good case: frames of the 11 methods, manifest on the lost host",
    err is None and sorted(fr) == sorted(m for m in METHODS if m not in BASE_CELLS) and man.get("host") == HK
    and man.get("continued", {}).get("baselines_host") == host_key(FP_HERE) and man.get("cross_host") == "PASS"
    and set(man.get("gates", {})) == {f"injected_calibration_{c}" for c in BASE_CELLS} | {"tgn_drift"},
    (err or "") + " | " + " ; ".join(l for l in out.splitlines() if l.startswith("X2 continue")))
add("X2 continue good case: no model cell, base cell or TGN merge called (tripwires silent)", err is None, "")
add("X2 continue good case: heartbeat written, watchdog cancelled, released", len(hbx) == 1
    and "| step " in hbx[0].read_text() and STATE.get("dog_cancelled") and STATE.get("released"), "")
add("X2 continue good case: no score in the output", str(SENTINEL) not in out and "0.4242" not in out, "")
add("X2 continue good case: other realisations untouched",
    all(not (u / f"inj{r}" / "scores" / "frames.json").exists() and not (u / f"inj{r}" / "cosine.parquet").exists()
        and (u / f"inj{r}" / "manifest_X2.json").read_text() == "{}" for r in (3, 5)), "")
_shutil.rmtree(tmp, ignore_errors=True)

tmp, full, learn, u, g = fresh()
STATE["lose_in_cola"] = True
err, out = run_cell(X2C, f"_x2_continue(4, {HK!r})", g)
lost = err is not None and "lost" in err and not (u / "inj4" / "manifest_X2.json").exists()
STATE.pop("lose_in_cola")
err2, out2 = run_cell(X2C, f"_x2_continue(4, {HK!r})", make_globals(tmp, full, learn))
add("X2 continue lost in CoLA leaves no manifest; a second run finishes", lost and err2 is None
    and (u / "inj4" / "manifest_X2.json").exists(), (err2 or "")[:120])
_shutil.rmtree(tmp, ignore_errors=True)

tmp, full, learn, u, g = fresh()
STATE["cola_status"] = "timeout"
err, out = run_cell(X2C, f"_x2_continue(4, {HK!r})", g)
add("X2 continue: CoLA not ok stops before frames.json", err is not None and "CoLA ended" in err
    and not (u / "inj4" / "scores" / "frames.json").exists(), (err or "")[:120])
_shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- X3 finish
def edit_spec(u, fn):
    p = u / "spec_X3.json"
    s = json.loads(p.read_text())
    fn(s)
    p.write_text(json.dumps(s))


x3_cases = {
    "manifest_K3 missing": lambda u, l: (l / "manifest_K3.json").unlink(),
    "manifest_U0 missing": lambda u, l: (u / "manifest_U0.json").unlink(),
    "spec_X3 missing": lambda u, l: (u / "spec_X3.json").unlink(),
    "manifest_X3 already there": lambda u, l: (u / "manifest_X3.json").write_text("{}"),
    "check_freeze refuses": lambda u, l: STATE.update(freeze_bad=True),
    "an X2 manifest does not verify": lambda u, l: STATE.update(verify_bad="inj5"),
    "same_as_stored missing": lambda u, l: (u / "same_as_stored_inj3.json").unlink(),
    "same_as_stored FAIL": lambda u, l: (u / "same_as_stored_inj3.json").write_text(
        json.dumps({"status": "FAIL", "cosine_recomputed": {"status": "PASS"}})),
    "cosine recheck FAIL": lambda u, l: (u / "same_as_stored_inj3.json").write_text(
        json.dumps({"status": "PASS", "cosine_recomputed": {"status": "FAIL"}})),
    "spec of another commit": lambda u, l: edit_spec(u, lambda s: s.update(commit="584262d")),
    "spec of stage T": lambda u, l: edit_spec(u, lambda s: s.update(stage="T")),
    "spec phase not final": lambda u, l: edit_spec(u, lambda s: s.update(phase="freeze")),
    "spec tgn_seed 1": lambda u, l: edit_spec(u, lambda s: s.update(tgn_seed=1)),
    "spec n_draws 500": lambda u, l: edit_spec(u, lambda s: s.update(n_draws=500)),
    "spec seed 1": lambda u, l: edit_spec(u, lambda s: s.update(seed=1)),
    "spec realisations not U0's": lambda u, l: edit_spec(u, lambda s: s.update(realisations=s["realisations"][:2])),
    "spec table of another folder": lambda u, l: edit_spec(
        u, lambda s: s["realisations"][1].update(table=s["realisations"][1]["table"].replace("inj4", "inj3"))),
    "spec cell of another realisation": lambda u, l: edit_spec(
        u, lambda s: s["realisations"][2]["cells"].update(no_temporal=s["realisations"][0]["cells"]["no_temporal"])),
    "spec pooled not K3b's": lambda u, l: edit_spec(u, lambda s: s.update(pooled_realisations=s["pooled_realisations"][:2])),
    "spec learning tables wrong": lambda u, l: edit_spec(u, lambda s: s["learning_tables"].pop("12")),
    "a path in the spec missing": lambda u, l: (u / "inj5" / "scores" / "xgboost.parquet").unlink(),
    "a table code record missing": lambda u, l: (u / "tables" / "inj4.code.json").unlink(),
}
for name, fn in x3_cases.items():
    tmp, full, learn, u, g = fresh()
    fn(u, learn)
    opened_before = (learn / "opened.json").read_text()
    err, out = run_cell(X3F, "_x3_finish()", g)
    ok = (err is not None and "STOP:" in err and not STATE.get("run_learner_calls")
          and (learn / "opened.json").read_text() == opened_before
          and (name == "manifest_X3 already there" or not (u / "manifest_X3.json").exists()))
    add(f"X3 finish refusal: {name}", ok, (err or "no stop")[:140])
    _shutil.rmtree(tmp, ignore_errors=True)

tmp, full, learn, u, g = fresh()
stored_spec = json.loads((u / "spec_X3.json").read_text())
err, out = run_cell(X3F, "_x3_finish()", g)
man = json.loads((u / "manifest_X3.json").read_text()) if (u / "manifest_X3.json").exists() else {}
hbx = sorted(u.glob("heartbeat_X3_finish_*.txt"))
add("X3 finish good case: run_learner once on the spec as stored, manifest with reading_part",
    err is None and STATE.get("run_learner_calls") == 1 and STATE.get("spec_seen") == stored_spec
    and man.get("n_records") == 4 and man.get("reading_part", {}).get("u_openings") == 1
    and man.get("stage") == "U" and man.get("realisations") == [3, 4, 5]
    and any(k.endswith("inj5.code.json") for k in man.get("files", {})) and any(k.endswith("spec_X3.json") for k in man["files"]),
    (err or "") + " | " + " ; ".join(l for l in out.splitlines() if l.startswith(("X3 finish", "X3 stage"))))
add("X3 finish good case: nothing shown, no score in the output, heartbeat written",
    not STATE.get("shown") and str(SENTINEL) not in out and "claim_1" not in out and len(hbx) == 1, "")
_shutil.rmtree(tmp, ignore_errors=True)

tmp, full, learn, u, g = fresh()
STATE["lose_in_reading"] = True
err, out = run_cell(X3F, "_x3_finish()", g)
lost = err is not None and "lost" in err and not (u / "manifest_X3.json").exists()
STATE.pop("lose_in_reading")
err2, out2 = run_cell(X3F, "_x3_finish()", make_globals(tmp, full, learn))
man = json.loads((u / "manifest_X3.json").read_text()) if (u / "manifest_X3.json").exists() else {}
add("X3 finish lost in run_learner; a second finish run writes the manifest and counts two U openings",
    lost and err2 is None and man.get("reading_part", {}).get("u_openings") == 2, (err2 or "")[:120])
_shutil.rmtree(tmp, ignore_errors=True)

for name, ok, info in results:
    print(("PASS " if ok else "FAIL ") + name + (f" | {info}" if info else ""))
print("TOTAL", sum(ok for _, ok, _ in results), "of", len(results))
