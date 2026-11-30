"""Child runner for memory-risky Colab work (citecurv.eval.child; plan 2026-11-29 S4.4/S4.5, Task 2).

child_verdict is the pure decision rule and runs everywhere. The process tests need Linux (/proc, process groups,
killpg, oom_score_adj): they skip on the Windows laptop and must PASS in the Colab suite (plan step D0).
"""

import json
import os
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from citecurv.eval import child

POSIX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux /proc and process groups")


# ----------------------------------------------------------------------------- the decision rule (everywhere)


def test_verdict_keeps_a_healthy_child():
    assert child.child_verdict(beat_age_s=2, phase="fit", mem_bytes=10, elapsed_s=5, stale_s=60,
                               wall_s=100, mem_budget=100) is None


def test_verdict_names_memory_before_staleness():
    assert child.child_verdict(beat_age_s=999, phase="fit", mem_bytes=101, elapsed_s=5, stale_s=60,
                               wall_s=None, mem_budget=100) == "killed_memory"


def test_verdict_stale_limit_per_phase():
    limits = {"setup": 600, "orc": 30}
    assert child.child_verdict(beat_age_s=100, phase="setup", mem_bytes=0, elapsed_s=100, stale_s=limits,
                               wall_s=None, mem_budget=None) is None
    assert child.child_verdict(beat_age_s=100, phase="orc", mem_bytes=0, elapsed_s=100, stale_s=limits,
                               wall_s=None, mem_budget=None) == "killed_stale"
    # a phase the dict does not name falls back to its "default" key, else to the largest limit
    assert child.child_verdict(beat_age_s=100, phase="load", mem_bytes=0, elapsed_s=100, stale_s=limits,
                               wall_s=None, mem_budget=None) is None


def test_verdict_wall_limit():
    assert child.child_verdict(beat_age_s=0, phase="fit", mem_bytes=0, elapsed_s=101, stale_s=60, wall_s=100,
                               mem_budget=None) == "killed_wall"


def test_runner_source_keeps_the_group_kill():
    # the pins tests/test_eval_notebook.py used to hold on notebook cell 3 now hold on the module
    src = Path(child.__file__).read_text(encoding="utf-8")
    assert "start_new_session=True" in src and "killpg" in src


# ----------------------------------------------------------------------------- real processes (Linux only)


def _module(tmp_path, name, body):
    pkg = tmp_path / "childmods"
    pkg.mkdir(exist_ok=True)
    (pkg / "__init__.py").write_text("")
    (pkg / f"{name}.py").write_text(textwrap.dedent(body))
    return f"childmods.{name}"


def _env(tmp_path):
    src = str(Path(child.__file__).resolve().parents[2])
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), src, os.environ.get("PYTHONPATH", "")])}


def _job(tmp_path, **kw):
    jp = tmp_path / f"job_{time.time_ns()}.json"
    job = {"heartbeat": str(tmp_path / "hb.json"), "result": str(tmp_path / "result.json"), **kw}
    jp.write_text(json.dumps(job))
    return jp, job


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie still answers kill(0)
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


BEATING = """
import json, sys, time
from citecurv.eval.child import child_setup
job = json.load(open(sys.argv[1]))
hb = child_setup(job["heartbeat"])
{body}
"""


@POSIX
def test_child_runner_returns_the_child_result(tmp_path):
    mod = _module(tmp_path, "ok", BEATING.format(body="json.dump({'x': 1}, open(job['result'], 'w'))"))
    jp, job = _job(tmp_path)
    res = child.run_child(mod, jp, heartbeat=job["heartbeat"], poll_s=0.1, env=_env(tmp_path),
                          pid_file=tmp_path / "child.pid")
    assert res["status"] == "ok" and res["returncode"] == 0
    assert json.loads(Path(job["result"]).read_text()) == {"x": 1}
    assert not (tmp_path / "child.pid").exists()


@POSIX
def test_child_runner_survives_a_child_over_budget(tmp_path):
    mod = _module(tmp_path, "big", BEATING.format(body="b = bytearray(400 * 2**20)\nfor i in range(0, len(b), 4096): b[i] = 1\ntime.sleep(30)"))
    jp, job = _job(tmp_path)
    res = child.run_child(mod, jp, heartbeat=job["heartbeat"], poll_s=0.1, mem_budget=150 * 2**20,
                          env=_env(tmp_path), pid_file=tmp_path / "child.pid")
    assert res["status"] == "killed_memory" and res["peak_mem_bytes"] > 150 * 2**20
    assert not _alive(res["pid"])


@POSIX
def test_child_runner_kills_a_stale_child(tmp_path):
    mod = _module(tmp_path, "stale", BEATING.format(body="hb.stop()\ntime.sleep(30)"))
    jp, job = _job(tmp_path)
    res = child.run_child(mod, jp, heartbeat=job["heartbeat"], poll_s=0.1, stale_s=1.0, env=_env(tmp_path),
                          pid_file=tmp_path / "child.pid")
    assert res["status"] == "killed_stale" and not _alive(res["pid"])


@POSIX
def test_child_runner_kills_the_group_on_interrupt(tmp_path):
    body = ("import subprocess\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "open(job['result'], 'w').write(str(p.pid))\ntime.sleep(60)")
    mod = _module(tmp_path, "grand", BEATING.format(body=body))
    jp, job = _job(tmp_path)
    seen = {}

    def interrupt(state):
        if Path(job["result"]).exists():
            seen["grandchild"] = int(Path(job["result"]).read_text())
            seen["child"] = state["pid"]
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        child.run_child(mod, jp, heartbeat=job["heartbeat"], poll_s=0.1, env=_env(tmp_path),
                        pid_file=tmp_path / "child.pid", on_poll=interrupt)
    time.sleep(0.3)
    assert not _alive(seen["child"]) and not _alive(seen["grandchild"])
    assert not (tmp_path / "child.pid").exists()


@POSIX
def test_child_sets_oom_score_adj(tmp_path):
    body = "json.dump({'adj': int(open('/proc/self/oom_score_adj').read())}, open(job['result'], 'w'))"
    mod = _module(tmp_path, "oom", BEATING.format(body=body))
    jp, job = _job(tmp_path)
    child.run_child(mod, jp, heartbeat=job["heartbeat"], poll_s=0.1, env=_env(tmp_path),
                    pid_file=tmp_path / "child.pid")
    assert json.loads(Path(job["result"]).read_text())["adj"] == 1000


@POSIX
def test_release_kills_a_live_child(tmp_path):
    mod = _module(tmp_path, "sleeper", BEATING.format(body="time.sleep(60)"))
    jp, job = _job(tmp_path)
    pid_file = tmp_path / "child.pid"
    out = {}
    t = threading.Thread(target=lambda: out.update(child.run_child(mod, jp, heartbeat=job["heartbeat"], poll_s=0.1,
                                                                   env=_env(tmp_path), pid_file=pid_file)))
    t.start()
    for _ in range(100):
        if pid_file.exists():
            break
        time.sleep(0.05)
    pid = int(json.loads(pid_file.read_text())["pid"])
    assert child.kill_recorded_child(pid_file) is True
    t.join(10)
    assert not _alive(pid) and out["status"] == "failed"


@POSIX
def test_run_orc_job_keeps_its_phase_limits(tmp_path):
    # phase "load" may take long (setup limit); a stall in phase "orc" is killed, restarted once, then raises
    slow_setup = """
    import json, sys, time
    job = json.load(open(sys.argv[1]))
    json.dump({"phase": "load", "time": time.time()}, open(job["heartbeat"], "w"))
    time.sleep(1.0)
    json.dump({"done": True}, open(job["result"], "w"))
    """
    mod = _module(tmp_path, "orcok", slow_setup)
    _, job = _job(tmp_path)
    got = child.run_orc_job(job, setup_limit_s=30, batch_limit_s=0.2, poll_s=0.1, module=mod, env=_env(tmp_path),
                            job_dir=tmp_path, pid_file=tmp_path / "child.pid")
    assert got == {"done": True}
    stall = """
    import json, sys, time
    job = json.load(open(sys.argv[1]))
    json.dump({"phase": "orc", "time": time.time()}, open(job["heartbeat"], "w"))
    time.sleep(30)
    """
    mod = _module(tmp_path, "orcstall", stall)
    _, job = _job(tmp_path)
    with pytest.raises(RuntimeError, match="failed"):
        child.run_orc_job(job, setup_limit_s=30, batch_limit_s=0.5, poll_s=0.1, module=mod, env=_env(tmp_path),
                          job_dir=tmp_path, pid_file=tmp_path / "child.pid")


def test_kernel_oom_scope_restores_the_kernel_score(monkeypatch):
    # broken (final review I2): the kernel's score stays at -900 after a child, so a later out-of-memory kill in the
    # same session picks some other process (the Drive mount) instead of the kernel or the next child
    calls, score = [], {"v": 0}

    def fake_set(value, pid="self"):
        calls.append(int(value))
        score["v"] = int(value)
        return True

    monkeypatch.setattr(child, "_get_oom_adj", lambda pid="self": score["v"])
    monkeypatch.setattr(child, "_set_oom_adj", fake_set)
    with child.kernel_oom_scope() as ok:
        assert ok and score["v"] == child.KERNEL_OOM_ADJ
    assert calls == [child.KERNEL_OOM_ADJ, 0] and score["v"] == 0
    calls.clear()
    with pytest.raises(KeyError):
        with child.kernel_oom_scope():
            raise KeyError("the child run failed")
    assert calls == [child.KERNEL_OOM_ADJ, 0]
    calls.clear()
    monkeypatch.setattr(child, "_set_oom_adj", lambda value, pid="self": calls.append(int(value)) or False)
    with child.kernel_oom_scope() as ok:  # not permitted: nothing was lowered, nothing to restore
        assert ok is False
    assert calls == [child.KERNEL_OOM_ADJ]


@POSIX
def test_child_runner_leaves_the_kernel_score_as_it_found_it(tmp_path):
    before = open("/proc/self/oom_score_adj").read().strip()
    mod = _module(tmp_path, "quick", BEATING.format(body="pass"))
    jp, job = _job(tmp_path)
    child.run_child(mod, jp, heartbeat=job["heartbeat"], poll_s=0.1, env=_env(tmp_path),
                    pid_file=tmp_path / "child.pid")
    assert open("/proc/self/oom_score_adj").read().strip() == before
