# X3 watch tail (stage U, before x3_finish_cell.py): read only. Drive's web preview shows only the first 256 KiB of a
# text file, so the end of u/watch_X3_*.txt cannot be read there after about 16 h. This prints, for every u/watch_*.txt
# and u/heartbeat_*.txt, the line count and the last line; for watch files the number of bad lines. A watch line is
# good only if it holds both "alive True" and "oom_kill 0 |"; any other line is bad ("alive None" or "oom_kill None",
# an unreadable value, counts as bad). A last line with no newline at its end (cut by a shutdown) is printed as
# "last line cut" and not counted. For the X3 watch file it also prints the largest gap in minutes between two
# neighbouring lines (information only). The verdict rests on the u/watch_X3_*.txt files only, and needs at least one
# with lines. Watch and heartbeat files hold memory and process lines only, no score. Writes nothing.
# The body sits in one function, deleted in `finally`.
def _x3_watch_tail(full="/content/drive/MyDrive/citecurv/full"):
    import datetime as _dt
    from pathlib import Path as _Path

    u = _Path(full) / "eval" / "learner" / "u"
    files = sorted(u.glob("watch_*.txt")) + sorted(u.glob("heartbeat_*.txt"))
    x3_lines = 0
    x3_bad = 0
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        raw = text.split("\n")
        cut = None
        if raw and raw[-1] == "":
            raw = raw[:-1]
        elif raw:
            cut = raw[-1]
            raw = raw[:-1]
        lines = [l for l in raw if l.strip()]
        is_x3 = p.name.startswith("watch_X3_")
        if p.name.startswith("watch_"):
            bad = [l for l in lines if not ("alive True" in l and "oom_kill 0 |" in l)]
            tag = "X3, counts for the verdict" if is_x3 else "older step, printed only"
            print(f"WATCH {p.name} ({tag}) | lines {len(lines)} | bad lines {len(bad)}")
            if is_x3:
                x3_lines += len(lines)
                x3_bad += len(bad)
                stamps = []
                for l in lines:
                    try:
                        stamps.append(_dt.datetime.strptime(l[:19], "%Y-%m-%d %H:%M:%S"))
                    except ValueError:
                        pass
                gaps = [(b - a).total_seconds() / 60 for a, b in zip(stamps, stamps[1:])]
                print(f"  largest gap between neighbouring lines: {max(gaps):.1f} min" if gaps
                      else "  largest gap: (fewer than two dated lines)")
                for l in bad[:5]:
                    print(f"  BAD: {l}")
                if len(bad) > 5:
                    print(f"  ... {len(bad) - 5} more bad lines")
        else:
            print(f"HEARTBEAT {p.name} | lines {len(lines)}")
        print(f"  last: {lines[-1] if lines else '(no line)'}")
        if cut is not None:
            print(f"  last line cut (no newline, not counted): {cut}")
    if x3_lines == 0:
        print("WATCH TAIL NOT CLEAN (no X3 watch lines): tell the head")
    elif x3_bad:
        print(f"WATCH TAIL NOT CLEAN ({x3_bad} bad X3 watch lines): tell the head")
    else:
        print(f"WATCH TAIL CLEAN ({x3_lines} X3 watch lines)")


# --- call (the tests run the text above this line only) ---
try:
    _x3_watch_tail()
finally:
    del _x3_watch_tail
