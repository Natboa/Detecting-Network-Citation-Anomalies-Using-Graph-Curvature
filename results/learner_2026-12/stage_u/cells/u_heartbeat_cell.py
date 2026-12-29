# U HEARTBEAT v2 (stage U side cell, brief-stage-u.md section 2; the head's orders of 2026-12-27). Run after setup
# cells 1-5, 24, 42 and BEFORE the step cell (64 U0, 66 X1, 68 X2 or 70 X3) in the same session; the step cell is then
# run unedited. Three parts:
# 1. A daemon thread that appends a line every 2 minutes to eval/learner/u/heartbeat_<STEP>_<UTC start>.txt: UTC,
#    minutes since start, MEM's current phase label (set by the helpers and the step cells), VmRSS, MemAvailable and
#    the phase's VmRSS peak in GB, free local disk in GB, and the number of files in u/records/ (a count only).
# 2. A small separate process (its own session, cwd /, no pipes) that every 60 s appends a line to
#    eval/learner/u/watch_<STEP>_<UTC start>.txt: UTC, whether the kernel's process is alive, MemAvailable, the
#    Dirty, Writeback and Shmem lines of /proc/meminfo, the largest process that is not the kernel (name, pid, VmRSS),
#    the oom_kill count of /proc/vmstat, free local disk, and that the Drive mount is a mount. It writes only while
#    /content/drive is a mount, opens the file for one line at a time (nothing is held open between lines), and is
#    neither waited for nor killed by release(); it ends 10 minutes after the mount went away, or after 30 h. If the
#    kernel dies and the machine lives, this file goes on with "alive False"; if the machine is lost, both files stop.
# 3. X2 only: run_pygod (cell 68's CoLA child, its line 147) is wrapped so that, just before the original is called,
#    the global `orig` (seed 0's natural TGN set, about 11 GB, which cell 68 frees only at its line 164) is set to None
#    and gc.collect() runs, with one printed and heartbeat line of MemAvailable before and after. With orig held, the
#    wrapper refuses when len(RS) != 1 (a second realisation reads orig again at line 82); with no orig held (the X2
#    continue cell never loads it) it only writes that line and goes on. It calls the original with the same
#    arguments and returns its result unchanged. Nothing after line 147 reads orig for a single realisation.
# It prints and writes no score and no number of a result. The files are opened through W after
# learner_scope("U heartbeat", family "U", root u/); the step cell's own learner_scope call replaces that scope at its
# first line. The body sits in one function, called once and deleted; the one new global it leaves is
# U_HEARTBEAT_STOP (a threading.Event; .set() stops the thread, which also ends with the runtime); in X2 the existing
# global run_pygod is replaced by the wrapper (the original is kept inside it as __wrapped__).
def _u_heartbeat(STEP):
    import gc as _gc
    import subprocess
    import sys
    import threading

    if STEP not in ("U0", "X1", "X2", "X3"):
        raise ValueError(f"U heartbeat: STEP is {STEP!r}, not one of U0, X1, X2, X3")
    ROOT = LEARN / "u"
    learner_scope("U heartbeat", family="U", root=ROOT)
    T0 = time.time()
    STAMP = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    HB = W(ROOT / f"heartbeat_{STEP}_{STAMP}.txt")
    WATCH = W(ROOT / f"watch_{STEP}_{STAMP}.txt")
    HB.parent.mkdir(parents=True, exist_ok=True)
    stop_ev = threading.Event()

    def _mem():
        out = {}
        try:
            for f, k in (("/proc/self/status", "VmRSS"), ("/proc/meminfo", "MemAvailable")):
                for line in open(f, encoding="utf-8"):
                    if line.startswith(k + ":"):
                        out[k] = round(int(line.split()[1]) / 1048576, 2)
        except Exception:
            pass
        return out

    def _hb_line(text):
        with open(HB, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | min {(time.time() - T0) / 60:.1f}"
                     f" | step {STEP} | {text}\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _beat():
        while not stop_ev.is_set():
            try:
                m = _mem()
                phase = getattr(MEM, "phase", "?")
                peak = round(float((getattr(MEM, "peaks", {}) or {}).get(phase, float("nan"))), 2)
                disk = round(shutil.disk_usage("/content").free / 1e9, 1)
                rec = ROOT / "records"
                n_rec = sum(1 for _ in rec.iterdir()) if rec.is_dir() else 0
                _hb_line(f"phase {phase} | VmRSS GB {m.get('VmRSS')} | MemAvailable GB {m.get('MemAvailable')} | "
                         f"phase peak GB {peak} | local disk free GB {disk} | files in u/records {n_rec}")
            except Exception:
                pass
            stop_ev.wait(120)

    # ---- part 2: the watcher process; argv: kernel pid, out file, step, mount, proc root, disk path, every s,
    #      checks without the mount before it ends, hours cap
    WATCH_SRC = r'''
import os, shutil, sys, time
pid, out, step, mount, proc, disk, every, gone_limit, cap_h = sys.argv[1:10]
pid, every, gone_limit, cap_s = int(pid), float(every), int(gone_limit), float(cap_h) * 3600


def value(path, key):
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.replace(":", " ").split()
                if parts and parts[0] == key:
                    return parts[1]
    except Exception:
        return None
    return None


def alive():
    try:
        with open(os.path.join(proc, str(pid), "stat"), encoding="utf-8") as f:
            s = f.read()
    except FileNotFoundError:
        return False
    except Exception:
        return None
    state = s.rsplit(")", 1)[-1].split()[:1]
    return bool(state) and state[0] not in ("Z", "X")


def gb(kb):
    return round(int(kb) / 1048576, 2) if kb else None


def largest_other():
    """The process with the largest VmRSS that is neither the kernel nor this watcher: pid, name, GB."""
    best = (None, None, -1)
    try:
        names = os.listdir(proc)
    except Exception:
        return best[:2] + (None,)
    for n in names:
        if not n.isdigit() or int(n) in (pid, os.getpid()):
            continue
        try:
            name, rss = None, None
            with open(os.path.join(proc, n, "status"), encoding="utf-8") as f:
                for line in f:
                    if line.startswith("Name:"):
                        name = line.split(None, 1)[1].strip()
                    elif line.startswith("VmRSS:"):
                        rss = int(line.split()[1])
            if rss is not None and rss > best[2]:
                best = (int(n), name, rss)
        except Exception:
            continue
    return best[0], best[1], gb(best[2]) if best[2] >= 0 else None


t0, gone = time.time(), 0
while time.time() - t0 < cap_s:
    if os.path.ismount(mount):
        gone = 0
        mi = os.path.join(proc, "meminfo")
        ma = value(mi, "MemAvailable")
        o_pid, o_name, o_gb = largest_other()
        try:
            free = round(shutil.disk_usage(disk).free / 1e9, 1)
        except Exception:
            free = None
        line = (f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | min {(time.time() - t0) / 60:.1f} | "
                f"watch {step} | kernel pid {pid} alive {alive()} | MemAvailable GB "
                f"{gb(ma)} | Dirty GB {gb(value(mi, 'Dirty'))} | Writeback GB {gb(value(mi, 'Writeback'))} | "
                f"Shmem GB {gb(value(mi, 'Shmem'))} | largest other process {o_name} pid {o_pid} VmRSS GB {o_gb} | "
                f"oom_kill {value(os.path.join(proc, 'vmstat'), 'oom_kill')} | local disk free GB {free} | "
                f"drive mounted True\n")
        if os.path.ismount(mount):
            try:
                with open(out, "a", encoding="utf-8") as fh:
                    fh.write(line)
            except Exception:
                pass
    else:
        gone += 1
        if gone >= gone_limit:
            break
    time.sleep(every)
'''
    subprocess.Popen([sys.executable, "-I", "-c", WATCH_SRC, str(os.getpid()), str(WATCH), STEP, "/content/drive",
                      "/proc", "/content", "60", "10", "30"],
                     cwd="/", stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     close_fds=True, start_new_session=True)

    # ---- part 3: X2 only, orig released just before CoLA's child starts
    def _x2_release_orig_before_cola(step):
        if step != "X2":
            raise ValueError(f"U heartbeat: the orig release before CoLA is for X2 only, not {step!r}")
        g = globals()
        inner = g["run_pygod"]
        if getattr(inner, "u_releases_orig", False):
            print("U heartbeat: run_pygod already releases orig (cell run twice); left as it is", flush=True)
            return

        def run_pygod_releasing_orig(*args, **kwargs):
            if g.get("orig") is None:  # e.g. the X2 continue cell, which never loads orig: nothing to release
                text = "CoLA: orig not held, nothing released"
                print("U heartbeat:", text, flush=True)
                try:
                    _hb_line(text)
                except Exception:
                    pass
                return inner(*args, **kwargs)
            rs = g.get("RS")
            if rs is None or len(rs) != 1:
                raise RuntimeError(f"U heartbeat: RS is {rs!r}; releasing orig before CoLA needs exactly one "
                                   "realisation in the session (a second one reads orig again)")
            before = _mem().get("MemAvailable")
            g["orig"] = None
            _gc.collect()
            after = _mem().get("MemAvailable")
            text = f"CoLA: orig released before the child | MemAvailable GB before {before} | after {after}"
            print("U heartbeat:", text, flush=True)
            try:
                _hb_line(text)
            except Exception:
                pass
            return inner(*args, **kwargs)

        run_pygod_releasing_orig.u_releases_orig = True
        run_pygod_releasing_orig.__wrapped__ = inner
        g["run_pygod"] = run_pygod_releasing_orig
        print("U heartbeat: run_pygod now releases orig just before CoLA (X2, one realisation)", flush=True)

    if STEP == "X2":
        _x2_release_orig_before_cola(STEP)
    threading.Thread(target=_beat, name=f"u_heartbeat_{STEP}", daemon=True).start()
    print(f"U heartbeat for {STEP}: one line every 2 minutes to {HB.name}; watcher every 60 s to {WATCH.name}",
          flush=True)
    return stop_ev


try:
    U_HEARTBEAT_STOP = _u_heartbeat("X2")  # SET: "U0", "X1", "X2" or "X3", the step cell run next
finally:
    del _u_heartbeat
