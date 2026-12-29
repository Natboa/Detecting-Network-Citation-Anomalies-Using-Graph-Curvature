"""Offline tests of u_heartbeat_cell.py v2: (a) the proof from cell 68's text that nothing after its line 147 reads
`orig` for one realisation; (b) cell 68's own lines 74-167 run on stubs after the side cell with STEP "X2": orig is
None (and its arrays freed) when CoLA's child starts, the wrapper returns the child's result object unchanged, one
printed and heartbeat line of MemAvailable before and after; RS of two refuses before anything is released; STEP
"X1" leaves run_pygod alone; a second run does not wrap twice; (c) the watcher process, run from the cell's own
source with a made-up /proc and mount: lines while mounted, kernel alive True then False, oom_kill read, the file not
held open between lines, nothing written and a clean end without the mount; (d) the arguments the cell starts it
with. Nothing here imports citecurv or touches the repository or Drive.
Usage: python -I test_hb_v2.py <u_cells dir> <ucells dir with c68.py>"""
import ast
import gc
import io
import json
import os
import shutil as _shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import weakref
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

U = Path(sys.argv[1])
C = Path(sys.argv[2])
HBC = (U / "u_heartbeat_cell.py").read_text(encoding="utf-8")
C68 = (C / "c68.py").read_text(encoding="utf-8")
SENTINEL = 0.4242123
results = []


def add(name, ok, info=""):
    results.append((name, bool(ok), info))


# ----------------------------------------------------------------------------- (a) the proof from cell 68's text
tree = ast.parse(C68)
loads = sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "orig"
               and isinstance(n.ctx, ast.Load))
stores = sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "orig"
                and isinstance(n.ctx, ast.Store))
calls = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
         and n.func.id == "run_pygod"]
loops = [n for n in tree.body if isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == "RS"]
inj_loop = [n for n in loops if n.lineno <= 147 <= n.end_lineno]
funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef))]
dynamic = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in ("globals", "locals", "vars", "eval",
                                                                                      "exec")]
add("c68 text: run_pygod is called once, at line 147", calls == [147], str(calls))
add("c68 text: orig is assigned at 63 and 164 only", stores == [63, 164], str(stores))
add("c68 text: every read of orig is before line 147 (lines " + ", ".join(map(str, loads)) + ")",
    loads and max(loads) < 147, str(loads))
add("c68 text: line 147 sits in the `for r in RS` loop (74 to 163); 164 is after it",
    len(inj_loop) == 1 and inj_loop[0].lineno == 74 and inj_loop[0].end_lineno == 163, str([(n.lineno, n.end_lineno)
                                                                                              for n in loops]))
add("c68 text: the loop reads orig only at line 82, before CoLA (so a second realisation would need it)",
    sorted(set(ln for ln in loads if 74 <= ln <= 163)) == [82], str(loads))
add("c68 text: no function, lambda or class in the cell, and no globals()/eval (no hidden later read)",
    not funcs and not dynamic, f"{len(funcs)} {dynamic}")

# the cell's own refusal text and the call site of the release (static)
htree = ast.parse(HBC)
helper = [n for n in ast.walk(htree) if isinstance(n, ast.FunctionDef) and n.name == "_x2_release_orig_before_cola"]
first = helper[0].body[0] if helper else None
add("side cell: the X2 release refuses at its start unless STEP is X2",
    isinstance(first, ast.If) and isinstance(first.body[0], ast.Raise) and "X2" in ast.unparse(first.test), "")
guarded = [n for n in ast.walk(htree) if isinstance(n, ast.If) and ast.unparse(n.test) == "STEP == 'X2'"
           and any(isinstance(b, ast.Expr) and "_x2_release_orig_before_cola" in ast.unparse(b) for b in n.body)]
add("side cell: the release is installed only under `if STEP == \"X2\"`", len(guarded) == 1, "")


# ----------------------------------------------------------------------------- (b) cell 68's lines on stubs
class FakeMem:
    def __init__(self):
        self.phase, self.peaks = "start", {"start": 1.5}

    def set(self, p):
        self.phase = p
        self.peaks.setdefault(p, 2.0)


class Recorder:
    """Stands in for subprocess.Popen while the side cell runs: records the call, starts nothing."""
    calls = []

    def __init__(self, args, **kw):
        Recorder.calls.append((list(args), kw))


def sframe(n=4):
    return pd.DataFrame({"event_id": np.arange(n), "score": np.full(n, SENTINEL)})


def make_g(tmp, rs=(3,)):
    learn = tmp / "full" / "eval" / "learner"
    u = learn / "u"
    d = u / f"inj{rs[0]}"
    (d / "runs" / "full_0").mkdir(parents=True, exist_ok=True)
    (d / "checks.json").write_text(json.dumps({"planted_sha256": "x"}))
    pd.DataFrame({"event_id": [0, 1], "split": ["test", "test"], "cold_start": [False, False],
                  "total": [SENTINEL] * 2}).to_parquet(d / "runs" / "full_0" / "scores.parquet", index=False)
    (tmp / "local").mkdir(parents=True, exist_ok=True)
    ev = pd.DataFrame({"event_id": [0, 1], "src_id": ["a", "b"], "dst_id": ["c", "d"], "t": [1, 2]})
    g = {"__name__": "__cellrun__"}
    big_a = np.ones(2_000_000)
    big_b = np.ones(2_000_000)
    g["_weak"] = (weakref.ref(big_a), weakref.ref(big_b))
    g["orig"] = {"tgn_scores": big_a, "tgn_embeddings": {"z": big_b}}
    del big_a, big_b
    seen = {}

    def put_json(path, obj):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, default=str))
        return p

    def put_frame(path, frame):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)
        return p

    def injected_tgn_outputs(os_, oe, is_, ie, events, cutoff, drift_tol):
        seen["orig_read_at_82"] = os_ is not None and oe is not None
        return np.zeros(3), {"z": np.zeros(3)}, {"p_link": 0.0}

    def run_pygod(job, *, wall_s, stale_s=900):  # the original (inner) stub
        seen["inner_called"] = seen.get("inner_called", 0) + 1
        if seen["inner_called"] == 1:  # the state at the first start of the child
            seen["orig_none_at_child"] = g.get("orig", "absent") is None
            gc.collect()
            seen["arrays_freed_at_child"] = all(w() is None for w in g["_weak"])
        sp = tmp / "local" / "cola.parquet"
        sframe().to_parquet(sp)
        res = {"status": "ok", "scores": str(sp), "fit_s": 1.0}
        seen["res_id"] = id(res)
        return res

    def stop(why):
        raise RuntimeError(f"STOP: {why}")

    def learner_scope(step, *, family, k=0, root=None, realisations=()):
        print(f"{step}: writes under [{root}]", flush=True)

    class _Dog:
        def cancel(self):
            seen["dog"] = True

    class _Sh:
        @staticmethod
        def disk_usage(p):
            return _shutil.disk_usage(str(tmp))

    g.update(
        Path=Path, json=json, time=time, os=os, shutil=_Sh, gc=gc, pd=pd, np=np, LEARN=learn, ROOT=u, LOCAL=tmp / "local",
        EVAL=tmp, MEM=FakeMem(), W=lambda p: Path(p), learner_scope=learner_scope, RS=list(rs), STAGE="U",
        INPUTS={"events": ev, "data": object(), "context": None, "works": None, "embeddings": None, "labels": None, "cfg": {}},
        load_planted=lambda dd, e: types.SimpleNamespace(events=e), tgn_set=lambda r, s: (np.zeros(2), {"z": 0}),
        injected_tgn_outputs=injected_tgn_outputs, CUTOFF=19446, STACK={"drift_tol": 0.1}, stop=stop,
        reference_overlap=lambda e, context=None: pd.DataFrame({"event_id": [0, 1], "overlap": [0.0, 0.0]}),
        _canonical_events=lambda e: e, data_hash=lambda e: "h", tags_for=lambda s, extra, coupling_frame=None: {},
        MODEL_CELLS=["full"], vmrss_check=lambda a, b: None, SMOKE_PEAK=1.0, run_injected_cells=lambda *a, **k: None,
        METHODS=["full", "xgboost", "cola"], injected_calibration=lambda a, b: {"status": "PASS"}, BASE_CELLS=["full"],
        BASE_DIR=tmp / "base", gate=lambda ok, v, rule: {"status": "PASS"}, put_json=put_json, put_frame=put_frame,
        counting_controls=lambda e, c, cp: {}, embedding_cosine=lambda e, emb: np.zeros(len(e)),
        C0X=types.SimpleNamespace(text_cosine_frame=lambda cos: sframe()),
        B=types.SimpleNamespace(tier_scores=lambda *a, **k: ({"xgboost": sframe()}, {"neutral": {}}),
                                snapshot_time=lambda track, cutoff, e: 99,
                                write_pygod_job=lambda dd, det, **k: Path(dd) / "job.json"),
        node_features=lambda: ([None, 1, 2],), snapshot_edges=lambda e, t, ids, undirected=True: (None, None, None),
        feature_files=lambda p: {}, pygod_kw=lambda c: {}, run_pygod=run_pygod, MAX_HOURS=6,
        elapsed_h=lambda t0: 0.0, T0=time.time(), write_manifest=lambda p, files, **x: put_json(p, {"n": len(files)}),
        host_key=lambda h: "hk", HOST={}, CROSS={"status": "PASS"}, watchdog=_Dog(),
    )
    g["free_inputs"] = lambda: g["INPUTS"].clear()
    return g, seen, u


def run_side_cell(g, step):
    src = HBC.rsplit("try:\n", 1)[0] + f"try:\n    U_HEARTBEAT_STOP = _u_heartbeat({step!r})\nfinally:\n    pass\n"
    Recorder.calls = []
    real = subprocess.Popen
    subprocess.Popen = Recorder
    buf = io.StringIO()
    err = None
    try:
        with redirect_stdout(buf):
            exec(compile(src, "<side cell>", "exec"), g)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        subprocess.Popen = real
    return err, buf.getvalue()


C68_LINES = C68.split("\n")
LOOP_SRC = "\n".join(C68_LINES[73:167])  # lines 74-167: the realisation loop, orig = None, free_inputs, print, cancel


def run_c68(g):
    buf = io.StringIO()
    err = None
    try:
        with redirect_stdout(buf):
            exec(compile(LOOP_SRC, "<cell 68 lines 74-167>", "exec"), g)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    return err, buf.getvalue()


tmp = Path(tempfile.mkdtemp(prefix="hbv2_"))
g, seen, u = make_g(tmp)
inner = g["run_pygod"]
err0, out0 = run_side_cell(g, "X2")
wrapped = g["run_pygod"]
err, out = run_c68(g)
g["U_HEARTBEAT_STOP"].set()
hbs = sorted(u.glob("heartbeat_X2_*.txt"))
hbtext = hbs[0].read_text() if hbs else ""
rel_lines = [l for l in out.splitlines() if "orig released" in l]
add("X2: side cell wraps run_pygod, keeping the original as __wrapped__", err0 is None and wrapped is not inner
    and getattr(wrapped, "__wrapped__", None) is inner and "releases orig" in out0, (err0 or "") + out0[-200:])
add("X2: cell 68's line 82 still read orig (before CoLA)", seen.get("orig_read_at_82"), "")
add("X2: orig is None when CoLA's child starts", err is None and seen.get("orig_none_at_child"), err or "")
add("X2: orig's arrays are freed when the child starts (weak references dead)", seen.get("arrays_freed_at_child"), "")
add("X2: the original is called once and its result object comes back unchanged",
    seen.get("inner_called") == 1 and id(g.get("res")) == seen.get("res_id"), str(seen.get("inner_called")))
add("X2: one printed line of MemAvailable before and after", len(rel_lines) == 1 and "before" in rel_lines[0]
    and "after" in rel_lines[0], str(rel_lines))
add("X2: the same line in the heartbeat file", hbtext.count("CoLA: orig released before the child") == 1, hbtext[-200:])
add("X2: cell 68 goes on to frames.json and its manifest, then cancels the watchdog",
    (u / "inj3" / "scores" / "frames.json").exists() and (u / "inj3" / "manifest_X2.json").exists() and seen.get("dog"),
    "")
add("X2: no score in the output", str(SENTINEL) not in out + out0, "")
# a second run of the side cell does not wrap twice
err2, out2 = run_side_cell(g, "X2")
g["U_HEARTBEAT_STOP"].set()
add("X2: a second run leaves the wrapper as it is (no double wrap)", err2 is None and g["run_pygod"] is wrapped
    and "already releases orig" in out2, (err2 or "") + out2[-160:])
_shutil.rmtree(tmp, ignore_errors=True)

# RS of two refuses inside the wrapper, before orig is touched and before the child
tmp = Path(tempfile.mkdtemp(prefix="hbv2_"))
g, seen, u = make_g(tmp, rs=(4, 5))
run_side_cell(g, "X2")
g["U_HEARTBEAT_STOP"].set()
orig_before = g["orig"]
try:
    g["run_pygod"](tmp / "job.json", wall_s=1)
    r_err = None
except RuntimeError as e:
    r_err = str(e)
add("X2: RS of two refuses, orig kept, the child not started", r_err is not None and "exactly one" in r_err
    and g["orig"] is orig_before and not seen.get("inner_called"), r_err or "no refusal")
g["RS"] = None
try:
    g["run_pygod"](tmp / "job.json", wall_s=1)
    r_err = None
except RuntimeError as e:
    r_err = str(e)
add("X2: RS not defined refuses too", r_err is not None and g["orig"] is orig_before, r_err or "")
_shutil.rmtree(tmp, ignore_errors=True)

# no orig held (the X2 continue cell's session, which defines R, not RS): no refusal, the child runs, one line
tmp = Path(tempfile.mkdtemp(prefix="hbv2_"))
g, seen, u = make_g(tmp)
run_side_cell(g, "X2")
g.pop("orig")
g.pop("RS")
buf = io.StringIO()
try:
    with redirect_stdout(buf):
        res = g["run_pygod"](tmp / "job.json", wall_s=1)
    c_err = None
except Exception as e:
    c_err = f"{type(e).__name__}: {e}"
time.sleep(0.3)
g["U_HEARTBEAT_STOP"].set()
hbt = "".join(p.read_text() for p in u.glob("heartbeat_X2_*.txt"))
add("X2: no orig held (continue cell) -> no refusal, the child runs once, its result unchanged, one line",
    c_err is None and seen.get("inner_called") == 1 and id(res) == seen.get("res_id")
    and "orig not held" in buf.getvalue() and hbt.count("orig not held") == 1, c_err or buf.getvalue()[-160:])
_shutil.rmtree(tmp, ignore_errors=True)

# other steps leave run_pygod alone; an unknown step refuses
for step in ("U0", "X1", "X3"):
    tmp = Path(tempfile.mkdtemp(prefix="hbv2_"))
    g, seen, u = make_g(tmp)
    inner = g["run_pygod"]
    err, out = run_side_cell(g, step)
    time.sleep(0.5)  # the thread's first line
    g["U_HEARTBEAT_STOP"].set()
    add(f"{step}: run_pygod left as it is, heartbeat and watcher started", err is None and g["run_pygod"] is inner
        and len(Recorder.calls) == 1 and len(list(u.glob(f"heartbeat_{step}_*.txt"))) == 1,
        f"{err} wrapped={g['run_pygod'] is not inner} calls={len(Recorder.calls)} hb={len(list(u.glob('heartbeat_*')))}")
    _shutil.rmtree(tmp, ignore_errors=True)
tmp = Path(tempfile.mkdtemp(prefix="hbv2_"))
g, seen, u = make_g(tmp)
err, out = run_side_cell(g, "X9")
add("unknown step refuses before anything starts", err is not None and "not one of" in err and not Recorder.calls, err or "")
_shutil.rmtree(tmp, ignore_errors=True)

# ----------------------------------------------------------------------------- (d) the watcher's start arguments
tmp = Path(tempfile.mkdtemp(prefix="hbv2_"))
g, seen, u = make_g(tmp)
err, out = run_side_cell(g, "X1")
g["U_HEARTBEAT_STOP"].set()
args, kw = Recorder.calls[0] if Recorder.calls else ([], {})
watch_path = Path(args[5]) if len(args) > 5 else Path("?")
add("watcher start: python -I -c <the cell's source>, the kernel's pid", args[:3] == [sys.executable, "-I", "-c"]
    and args[4] == str(os.getpid()), str(args[:2]) + str(args[4:5]))
add("watcher start: its file is u/watch_X1_<stamp>.txt, beside the heartbeat",
    watch_path.parent == u and watch_path.name.startswith("watch_X1_") and watch_path.suffix == ".txt", str(watch_path))
add("watcher start: mount /content/drive, /proc, /content, every 60 s, 10 checks, 30 h",
    args[6:] == ["X1", "/content/drive", "/proc", "/content", "60", "10", "30"], str(args[6:]))
add("watcher start: own session, cwd /, no pipes, fds closed, not waited for",
    kw.get("start_new_session") is True and kw.get("cwd") == "/" and kw.get("close_fds") is True
    and all(kw.get(k) is subprocess.DEVNULL for k in ("stdin", "stdout", "stderr")), str(kw))
WATCH_SRC = args[3] if len(args) > 3 else ""
_shutil.rmtree(tmp, ignore_errors=True)

# ----------------------------------------------------------------------------- (c) the watcher itself
tmp = Path(tempfile.mkdtemp(prefix="hbv2_"))
proc = tmp / "proc"
(proc / "4242").mkdir(parents=True)
(proc / "4242" / "stat").write_text("4242 (python3) S 1 4242 4242 0 -1\n")
(proc / "meminfo").write_text("MemTotal:       49283072 kB\nMemAvailable:   41943040 kB\nShmem:   1048576 kB\n"
                             "Dirty:   2097152 kB\nWriteback:   524288 kB\n")
(proc / "4242" / "status").write_text("Name:\tpython3\nVmRSS:\t30000000 kB\n")  # the kernel, larger, left out
for n_, name_, kb_ in (("77", "drivefs", 26214400), ("88", "node", 1048576), ("99", "bash", 4096)):
    (proc / n_).mkdir()
    (proc / n_ / "status").write_text(f"Name:\t{name_}\nVmRSS:\t{kb_} kB\n")
(proc / "self").mkdir()
(proc / "vmstat").write_text("nr_free_pages 100\noom_kill 3\n")
out_f = tmp / "watch.txt"
mount = os.path.abspath(os.sep)  # the drive root is a mount point on this machine
p = subprocess.Popen([sys.executable, "-I", "-c", WATCH_SRC, "4242", str(out_f), "X1", mount, str(proc), str(tmp),
                      "0.25", "3", "0.004"], cwd=str(tmp))
time.sleep(1.2)
renames = 0
for _ in range(12):  # the file can be renamed between lines only if nothing holds it open (this OS refuses otherwise)
    try:
        os.replace(out_f, tmp / "watch_moved.txt")
        os.replace(tmp / "watch_moved.txt", out_f)
        renames += 1
    except OSError:
        pass
    time.sleep(0.11)
_shutil.rmtree(proc / "4242")  # the kernel dies, the machine lives
time.sleep(1.2)
try:
    rc = p.wait(timeout=40)
except subprocess.TimeoutExpired:
    p.kill()
    rc = "killed after 40 s"
lines = out_f.read_text(encoding="utf-8").splitlines() if out_f.exists() else []
alive_t = [l for l in lines if "alive True" in l]
alive_f = [l for l in lines if "alive False" in l]
add("watcher: lines while mounted, step and pid named", len(lines) >= 8 and all("| watch X1 | kernel pid 4242" in l
                                                                                   for l in lines), str(len(lines)))
add("watcher: alive True, then alive False after the kernel's /proc entry is gone",
    alive_t and alive_f and lines.index(alive_f[0]) > lines.index(alive_t[-1]), f"{len(alive_t)} {len(alive_f)}")
add("watcher: Dirty 2.0, Writeback 0.5, Shmem 1.0 GB, largest other process drivefs pid 77 25.0 GB (kernel left out)",
    lines and all("Dirty GB 2.0 | Writeback GB 0.5 | Shmem GB 1.0 | largest other process drivefs pid 77 VmRSS GB 25.0"
                  in l for l in lines), lines[0] if lines else "")
add("watcher: MemAvailable 40.0 GB and oom_kill 3 read from /proc", all("MemAvailable GB 40.0" in l and "oom_kill 3" in l
                                                                        for l in lines), lines[0] if lines else "")
add("watcher: the file is not held open between lines (renamed 10 or more times of 12)", renames >= 10, str(renames))
add("watcher: ends by its hours cap with code 0", rc == 0, str(rc))
# without the mount: nothing written, ends after `gone_limit` checks
out2 = tmp / "watch_nomount.txt"
t0 = time.time()
p2 = subprocess.Popen([sys.executable, "-I", "-c", WATCH_SRC, "4242", str(out2), "X1", str(tmp / "not_a_mount"),
                       str(proc), str(tmp), "0.2", "3", "0.003"], cwd=str(tmp))
try:
    rc2 = p2.wait(timeout=30)
except subprocess.TimeoutExpired:
    p2.kill()
    rc2 = "killed after 30 s"
add("watcher: no mount, no file, ends after 3 checks with code 0", rc2 == 0 and not out2.exists()
    and time.time() - t0 < 10, f"{rc2} {round(time.time() - t0, 1)}")
_shutil.rmtree(tmp, ignore_errors=True)

# ----------------------------------------------------------------------------- report
w = max(len(n) for n, _, _ in results)
for n, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'}  {n.ljust(w)}  {'' if ok else info}")
print(f"\n{sum(ok for _, ok, _ in results)} of {len(results)} PASS")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
