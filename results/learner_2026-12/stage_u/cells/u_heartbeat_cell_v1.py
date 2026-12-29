# U HEARTBEAT (stage U side cell, brief-stage-u.md section 2, the head's order of 2026-12-27). Run after setup cells
# 1-5, 24, 42 and BEFORE the step cell (64 U0, 66 X1, 68 X2 or 70 X3) in the same session; the step cell is then run
# unedited. It starts one daemon thread that appends a line every 2 minutes to
# eval/learner/u/heartbeat_<STEP>_<UTC start>.txt: UTC, minutes since start, MEM's current phase label (set by the
# helpers and the step cells), VmRSS, MemAvailable and the phase's VmRSS peak in GB, free local disk in GB, and the
# number of files in u/records/ (a count only). It prints and writes no score and no number of a result. The file is
# opened through W after learner_scope("U heartbeat", family "U", root u/); the step cell's own learner_scope call
# replaces that scope at its first line. The body sits in one function, called once and deleted; the one global it
# leaves is U_HEARTBEAT_STOP (a threading.Event; .set() stops the thread, which also ends with the runtime).
def _u_heartbeat(STEP):
    import threading

    if STEP not in ("U0", "X1", "X2", "X3"):
        raise ValueError(f"U heartbeat: STEP is {STEP!r}, not one of U0, X1, X2, X3")
    ROOT = LEARN / "u"
    learner_scope("U heartbeat", family="U", root=ROOT)
    T0 = time.time()
    HB = W(ROOT / f"heartbeat_{STEP}_{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.txt")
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

    def _beat():
        while not stop_ev.is_set():
            try:
                m = _mem()
                phase = getattr(MEM, "phase", "?")
                peak = round(float((getattr(MEM, "peaks", {}) or {}).get(phase, float("nan"))), 2)
                disk = round(shutil.disk_usage("/content").free / 1e9, 1)
                rec = ROOT / "records"
                n_rec = sum(1 for _ in rec.iterdir()) if rec.is_dir() else 0
                with open(HB, "a", encoding="utf-8") as fh:
                    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | min {(time.time() - T0) / 60:.1f}"
                             f" | step {STEP} | phase {phase} | VmRSS GB {m.get('VmRSS')} | MemAvailable GB "
                             f"{m.get('MemAvailable')} | phase peak GB {peak} | local disk free GB {disk} "
                             f"| files in u/records {n_rec}\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                pass
            stop_ev.wait(120)

    threading.Thread(target=_beat, name=f"u_heartbeat_{STEP}", daemon=True).start()
    print(f"U heartbeat for {STEP}: one line every 2 minutes to {HB.name}", flush=True)
    return stop_ev


try:
    U_HEARTBEAT_STOP = _u_heartbeat("X2")  # SET: "U0", "X1", "X2" or "X3", the step cell run next
finally:
    del _u_heartbeat
