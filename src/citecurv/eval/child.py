"""Child processes for memory-risky Colab work (plan docs/superpowers/plans/2026-11-29-s44-s45-baselines-and-cartels.md,
Task 2).

The S4.3 ORC job ran as a child because the kernel then held nothing heavy (orc_job docstring). In S4.4 and S4.5 the
kernel holds 20 to 35 GB while PyGOD fits and the S4.5 report run, so this runner adds what that premise no longer
gives for free:

- the child is `python -m <module> <job.json>` in its own session (start_new_session=True), so os.killpg ends it with
  every process it started (GADNR's pool, GraphRicciCurvature's pool);
- memory is the group's summed Pss (/proc/<pid>/smaps_rollup; VmRSS when that file is missing, recorded), so pages
  shared by forked workers are not counted once per worker; the group is killed above `mem_budget` (default:
  MemAvailable at start minus 4 GB);
- the child raises its own oom_score_adj to 1000 (child_setup) and the runner lowers the kernel's to -900 when
  permitted (recorded either way) and puts the old value back when the child ends (kernel_oom_scope), so an
  out-of-memory kill the 5-second poll cannot prevent picks the child, not the kernel and its watchdog;
- a heartbeat file (phase, epoch counter, time) written by a thread in the child; the group is killed when the beat
  is older than `stale_s` (a number, or a dict per heartbeat phase) or past `wall_s`;
- the group is killed in `finally` on any exit of the poll loop (an interrupted cell included), and the live group is
  recorded in a pid file, so the next run_child and the notebook's release() kill a group left over from a
  restarted kernel before anything else (kill_recorded_child).

RLIMIT_AS is never set: torch and CUDA reserve large virtual ranges, so an address-space limit breaks them.

Everything that touches processes needs Linux (/proc, process groups); child_verdict, the decision rule, is pure.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_PID_FILE = Path("/content/local/child.pid")
KERNEL_OOM_ADJ = -900
CHILD_OOM_ADJ = 1000


def _stale_limit(stale_s, phase):
    if isinstance(stale_s, dict):
        if phase in stale_s:
            return float(stale_s[phase])
        if "default" in stale_s:
            return float(stale_s["default"])
        return float(max(stale_s.values()))
    return float(stale_s)


def child_verdict(*, beat_age_s, phase, mem_bytes, elapsed_s, stale_s, wall_s, mem_budget):
    """None while the child may go on, else the status of the kill: "killed_memory" (checked first: memory is the
    risk that takes the kernel with it), "killed_stale", "killed_wall"."""
    if mem_budget is not None and mem_bytes is not None and mem_bytes > mem_budget:
        return "killed_memory"
    if stale_s is not None and beat_age_s is not None and beat_age_s > _stale_limit(stale_s, phase):
        return "killed_stale"
    if wall_s is not None and elapsed_s > wall_s:
        return "killed_wall"
    return None


# ----------------------------------------------------------------------------- /proc readings (Linux)


def _mem_available_bytes():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def _group_pids(pgid):
    pids = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rfind(")") + 2:].split()  # after "pid (comm) ": state ppid pgrp ...
        if len(fields) > 2 and int(fields[2]) == pgid and fields[0] != "Z":
            pids.append(int(d))
    return pids


def _proc_mem(pid):
    """(bytes, source) of one process: Pss from smaps_rollup, else VmRSS."""
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024, "pss"
    except OSError:
        pass
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024, "vmrss"
    except OSError:
        pass
    return 0, "none"


def group_memory(pgid):
    """(summed bytes, source) over the live processes of a process group; source "pss" only when every process
    gave Pss."""
    total, sources = 0, set()
    for pid in _group_pids(pgid):
        b, src = _proc_mem(pid)
        total += b
        sources.add(src)
    return total, ("pss" if sources <= {"pss"} else "vmrss")


def _set_oom_adj(value, pid="self"):
    try:
        Path(f"/proc/{pid}/oom_score_adj").write_text(str(int(value)))
        return True
    except OSError:
        return False


def _get_oom_adj(pid="self"):
    try:
        return int(Path(f"/proc/{pid}/oom_score_adj").read_text().strip())
    except (OSError, ValueError):
        return None


@contextmanager
def kernel_oom_scope(value=KERNEL_OOM_ADJ):
    """Lower this process's oom_score_adj to `value` while a child runs and put the old value back on any exit
    (yields whether lowering was permitted). Without the restore the kernel would keep -900 for the rest of the
    session, and a later out-of-memory kill would pick another process (the Drive mount) instead."""
    old = _get_oom_adj()
    ok = _set_oom_adj(value)
    try:
        yield ok
    finally:
        if ok and old is not None:
            _set_oom_adj(old)


def _kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
        return True
    except (ProcessLookupError, PermissionError):
        return False


# ----------------------------------------------------------------------------- child side


class HeartbeatState:
    """The child's heartbeat: a thread writes {"phase", "epoch", "time"} to the file every `every_s` seconds;
    set .phase and .epoch from the work (e.g. a wrapper on a detector's forward pass). stop() ends the thread."""

    def __init__(self, path, every_s=5.0):
        self.path, self.every_s = Path(path), float(every_s)
        self.phase, self.epoch, self._stop = "setup", 0, threading.Event()
        self.oom_adj_set = _set_oom_adj(CHILD_OOM_ADJ)
        self.beat()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def beat(self):
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"phase": self.phase, "epoch": self.epoch, "time": time.time(),
                                   "pid": os.getpid()}))
        os.replace(tmp, self.path)

    def _run(self):
        while not self._stop.wait(self.every_s):
            self.beat()

    def stop(self):
        self._stop.set()


def child_setup(heartbeat_path, every_s=5.0) -> HeartbeatState:
    """Call first in a child: raises its oom_score_adj to 1000 and starts its heartbeat thread."""
    return HeartbeatState(heartbeat_path, every_s=every_s)


# ----------------------------------------------------------------------------- parent side


def kill_recorded_child(pid_file=DEFAULT_PID_FILE) -> bool:
    """Kill the process group recorded in pid_file, if one is alive; remove the file. True when a group was
    killed. The notebook's release() calls this before drive.flush_and_unmount()."""
    pid_file = Path(pid_file)
    if not pid_file.exists():
        return False
    try:
        rec = json.loads(pid_file.read_text())
    except (OSError, ValueError):
        pid_file.unlink(missing_ok=True)
        return False
    killed = False
    if sys.platform.startswith("linux") and _group_pids(int(rec["pgid"])):
        killed = _kill_group(int(rec["pgid"]))
    pid_file.unlink(missing_ok=True)
    return killed


def _beat(heartbeat, t0):
    """(age in seconds, phase) of the heartbeat; a beat older than the child's start (left by an earlier run, which
    orc_job reads to carry the rows in flight at a kill) counts from the start, phase "setup"."""
    try:
        b = json.loads(Path(heartbeat).read_text())
        bt = float(b.get("time", t0))
    except (OSError, ValueError):
        return time.time() - t0, "setup"
    if bt < t0:
        return time.time() - t0, "setup"
    return time.time() - bt, b.get("phase")


def run_child(module: str, job_path, *, heartbeat, poll_s=5.0, stale_s=300.0, wall_s=None, mem_budget=None,
              pid_file=DEFAULT_PID_FILE, env=None, on_poll=None) -> dict:
    """Run `python -m <module> <job_path>` as a watched child (module docstring) and wait for it.

    Returns {"status": "ok" | "failed" | "killed_memory" | "killed_stale" | "killed_wall", "returncode", "pid",
    "peak_mem_bytes", "mem_source", "mem_budget", "kernel_oom_adj_set", "elapsed_s"}. on_poll(state) is called
    after every poll (tests, progress); an exception from it ends the run with the group killed.
    """
    pid_file = Path(pid_file)
    kill_recorded_child(pid_file)
    if mem_budget is None:
        mem_budget = _mem_available_bytes() - 4 * 2**30
    with kernel_oom_scope() as kernel_adj:  # the kernel's old score is back on any exit
        hb = Path(heartbeat)
        t0 = time.time()
        proc = subprocess.Popen([sys.executable, "-m", module, str(job_path)], start_new_session=True, env=env)
        pgid = os.getpgid(proc.pid)
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(json.dumps({"pid": proc.pid, "pgid": pgid, "module": module, "started": t0}))
        state = {"pid": proc.pid, "pgid": pgid, "status": None, "peak_mem_bytes": 0, "mem_source": "pss"}
        try:
            while proc.poll() is None:
                time.sleep(poll_s)
                mem, src = group_memory(pgid)
                state["peak_mem_bytes"] = max(state["peak_mem_bytes"], mem)
                if src != "pss":
                    state["mem_source"] = src
                age, phase = _beat(hb, t0)
                verdict = child_verdict(beat_age_s=age, phase=phase, mem_bytes=mem, elapsed_s=time.time() - t0,
                                        stale_s=stale_s, wall_s=wall_s, mem_budget=mem_budget)
                if verdict is not None:
                    print(f"child {module}: {verdict} (phase {phase}, beat {age:.0f} s old, "
                          f"memory {mem / 2**30:.2f} GB of {mem_budget / 2**30:.2f})", flush=True)
                    state["status"] = verdict
                    _kill_group(pgid)
                    proc.wait()
                    break
                if on_poll is not None:
                    on_poll(state)
        finally:
            if proc.poll() is None or _group_pids(pgid):
                _kill_group(pgid)
                proc.wait()
            pid_file.unlink(missing_ok=True)
    rc = proc.returncode
    status = state["status"] or ("ok" if rc == 0 else "failed")
    return {"status": status, "returncode": rc, "pid": proc.pid, "peak_mem_bytes": state["peak_mem_bytes"],
            "mem_source": state["mem_source"], "mem_budget": mem_budget, "kernel_oom_adj_set": kernel_adj,
            "elapsed_s": time.time() - t0}


def run_orc_job(job, *, setup_limit_s, batch_limit_s, poll_s=30, restarts=1, module="citecurv.eval.orc_job",
                job_dir="/content", pid_file=DEFAULT_PID_FILE, env=None, mem_budget=None):
    """The S4.3 ORC job runner of notebook cell 3, now over run_child: the job dict is written to a JSON file, the
    child is killed when its heartbeat is older than its phase's limit (batch_limit_s in phase "orc", setup_limit_s
    otherwise), a killed or failed job is restarted at most `restarts` times (the restarted job marks the rows in
    flight at the kill as errors), and the job's result JSON is returned."""
    jp = Path(job_dir) / f"job_{time.time_ns()}.json"
    jp.write_text(json.dumps(job))
    limits = {"orc": batch_limit_s, "default": setup_limit_s}
    for attempt in range(restarts + 1):
        res = run_child(module, jp, heartbeat=job["heartbeat"], poll_s=poll_s, stale_s=limits, pid_file=pid_file,
                        env=env, mem_budget=mem_budget)
        if res["status"] == "ok":
            return json.loads(Path(job["result"]).read_text())
        print("job ended with", res["status"], res["returncode"], "attempt", attempt, flush=True)
    raise RuntimeError("ORC job failed twice: report to Maor before anything else")
