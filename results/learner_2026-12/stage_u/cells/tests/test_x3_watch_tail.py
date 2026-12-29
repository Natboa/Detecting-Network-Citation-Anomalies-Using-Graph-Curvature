"""Offline tests for x3_watch_tail.py. Usage: python -I test_x3_watch_tail.py [cell file]. With no argument it tests
the current cell; given the old version it must show the four new cases failing."""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

CELL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "x3_watch_tail.py"
SRC = CELL.read_text(encoding="utf-8").split("# --- call (the tests run the text above this line only) ---")[0]
ok = fail = 0


def run(full):
    ns = {}
    exec(SRC, ns)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns["_x3_watch_tail"](full=str(full))
    return buf.getvalue()


def check(name, cond):
    global ok, fail
    ok, fail = (ok + 1, fail) if cond else (ok, fail + 1)
    print(("PASS " if cond else "FAIL ") + name)


def wline(i, alive="True", oom="0", step="X3"):
    return (f"2026-12-28 10:{i:02d}:00 UTC | min {i} | watch {step} | kernel pid 238 alive {alive} | MemAvailable GB 20.1"
            f" | oom_kill {oom} | local disk free GB 200.0 | drive mounted True")


def tree(root, watch_lines, end="\n", name="watch_X3_1.txt", extra=None):
    u = root / "eval" / "learner" / "u"
    u.mkdir(parents=True)
    if watch_lines is not None:
        (u / name).write_text("\n".join(watch_lines) + end, encoding="utf-8")
    if extra:
        for n, ls in extra.items():
            (u / n).write_text("\n".join(ls) + "\n", encoding="utf-8")
    (u / "heartbeat_X3_1.txt").write_text("2026-12-28 10:00:00 UTC | min 0 | step X3 | files in u/records 5\n",
                                          encoding="utf-8")
    (u / "records").mkdir()
    (u / "records" / "r.json").write_text('{"auroc": "SCORE_MARKER_0.777"}', encoding="utf-8")


def clean(out):
    return "WATCH TAIL CLEAN" in out and "NOT CLEAN" not in out


with tempfile.TemporaryDirectory() as d:
    D = Path(d)
    tree(D / "a", [wline(i) for i in range(30)])
    out = run(D / "a")
    check("clean: CLEAN", clean(out))
    check("clean: last line", "10:29:00 UTC" in out)
    check("clean: heartbeat listed", "HEARTBEAT heartbeat_X3_1.txt | lines 1" in out)
    check("clean: no record content", "SCORE_MARKER" not in out)

    tree(D / "b", [wline(i) for i in range(5)] + [wline(5, oom="1"), wline(6, oom="1")])
    check("oom 1: NOT CLEAN", "NOT CLEAN" in run(D / "b"))
    tree(D / "c", [wline(i) for i in range(5)] + [wline(5, alive="False")])
    check("alive False: NOT CLEAN", "NOT CLEAN" in run(D / "c"))
    tree(D / "e", [wline(i) for i in range(3)] + [wline(3, oom="10")])
    check("oom 10: NOT CLEAN", "NOT CLEAN" in run(D / "e"))

    # the four new cases
    tree(D / "n1", [wline(i) for i in range(5)] + [wline(5, alive="None")])
    check("NEW alive None: NOT CLEAN", "NOT CLEAN" in run(D / "n1"))
    tree(D / "n2", [wline(i) for i in range(5)] + [wline(5, oom="None")])
    check("NEW oom_kill None: NOT CLEAN", "NOT CLEAN" in run(D / "n2"))
    tree(D / "n3", None)
    out = run(D / "n3")
    check("NEW no X3 watch file: NOT CLEAN", "NOT CLEAN" in out and not clean(out))
    tree(D / "n3b", [], end="")
    check("NEW X3 watch file with no lines: NOT CLEAN", "NOT CLEAN" in run(D / "n3b"))
    tree(D / "n4", [wline(i) for i in range(5)] + ["2026-12-28 10:05:00 UTC | min 5 | watch X3 | kernel pid 238 al"],
         end="")
    out = run(D / "n4")
    check("NEW cut last line: CLEAN and printed as cut", clean(out) and "last line cut" in out)

    # older steps do not decide; gap printed
    tree(D / "o", [wline(i) for i in range(5)], extra={"watch_X2_1.txt": [wline(0, step="X2", oom="3")]})
    out = run(D / "o")
    check("older step bad line: still CLEAN", clean(out) and "older step, printed only" in out)
    tree(D / "g", [wline(0), wline(1), wline(9), wline(10)])
    check("gap printed 8.0 min", "largest gap between neighbouring lines: 8.0 min" in run(D / "g"))

    out = run(D / "none")
    check("no u folder: NOT CLEAN", "NOT CLEAN" in out and not clean(out))

ns = {}
exec(CELL.read_text(encoding="utf-8").replace('_x3_watch_tail()\n', '_x3_watch_tail(full="/nonexistent")\n'), ns)
check("full cell: function deleted", "_x3_watch_tail" not in ns)
print(f"{ok} of {ok + fail} PASS")
sys.exit(1 if fail else 0)
