# X3 watch tail (stage U, before x3_finish_cell.py): read only. Drive's web preview shows only the first 256 KiB of a
# text file, so the end of u/watch_X3_*.txt cannot be read there after about 16 h. This prints, for every u/watch_*.txt
# and u/heartbeat_*.txt: the line count, the last line, and for watch files the number of lines with alive False or a
# non-zero oom_kill. Watch and heartbeat files hold memory and process lines only, no score. Writes nothing.
# The body sits in one function, deleted in `finally`.
def _x3_watch_tail(full="/content/drive/MyDrive/citecurv/full"):
    import re as _re
    from pathlib import Path as _Path

    u = _Path(full) / "eval" / "learner" / "u"
    files = sorted(u.glob("watch_*.txt")) + sorted(u.glob("heartbeat_*.txt"))
    if not files:
        print(f"WATCH TAIL: no watch or heartbeat file under {u}")
        return
    bad_total = 0
    for p in files:
        lines = [l for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if " UTC |" in l]
        last = lines[-1] if lines else "(no line)"
        if p.name.startswith("watch_"):
            bad = sum(1 for l in lines if "alive False" in l
                      or (_re.search(r"oom_kill (\d+)", l) and _re.search(r"oom_kill (\d+)", l).group(1) != "0"))
            bad_total += bad
            print(f"WATCH {p.name} | lines {len(lines)} | lines with alive False or oom_kill > 0: {bad}")
        else:
            print(f"HEARTBEAT {p.name} | lines {len(lines)}")
        print(f"  last: {last}")
    print("WATCH TAIL " + ("CLEAN" if bad_total == 0 else f"NOT CLEAN ({bad_total} lines): tell the head"))


# --- call (the tests run the text above this line only) ---
try:
    _x3_watch_tail()
finally:
    del _x3_watch_tail
