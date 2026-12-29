"""Offline tests for x3_records_parse_check.py: good tree, a cut record, a stray file, no folder. The stub records
hold SCORE_MARKER_0.777, which must never appear in the output."""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

CELL = Path(__file__).resolve().parent.parent / "x3_records_parse_check.py"
SRC = CELL.read_text(encoding="utf-8").split("# --- call (the tests run the text above this line only) ---")[0]
MARK = "SCORE_MARKER_0.777"
ok = fail = 0


def run(full):
    ns = {}
    exec(SRC, ns)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns["_x3_parse_check"](full=str(full))
    return buf.getvalue()


def check(name, cond):
    global ok, fail
    if cond:
        ok += 1
        print(f"PASS {name}")
    else:
        fail += 1
        print(f"FAIL {name}")


def tree(root, n=5):
    rec = root / "eval" / "learner" / "u" / "records"
    (rec / "fresh").mkdir(parents=True)
    for i in range(n):
        (rec / "fresh" / f"r{i}.json").write_text(json.dumps({"auroc": MARK, "i": i}), encoding="utf-8")
    (rec / "summary.json").write_text(json.dumps({"x": MARK}), encoding="utf-8")
    return rec


with tempfile.TemporaryDirectory() as d:
    rec = tree(Path(d) / "a")
    out = run(Path(d) / "a")
    check("good: PASS line", "PARSE CHECK PASS" in out)
    check("good: count 6", "json files 6 | parse OK 6 | do not parse 0 | other files 0" in out)
    check("good: summary present", "summary.json present" in out)
    check("good: no marker", MARK not in out)

    rec = tree(Path(d) / "b", n=3)
    full = (rec / "fresh" / "r2.json").read_bytes()
    (rec / "fresh" / "r2.json").write_bytes(full[: len(full) // 2])
    out = run(Path(d) / "b")
    check("cut: STOP", "PARSE CHECK STOP" in out and "PARSE CHECK PASS" not in out)
    check("cut: named", "DOES NOT PARSE fresh/r2.json (JSONDecodeError" in out)
    check("cut: counted", "do not parse 1" in out)
    check("cut: no marker", MARK not in out)
    check("cut: file kept", (rec / "fresh" / "r2.json").exists())

    rec = tree(Path(d) / "c", n=2)
    (rec / "fresh" / "r9.json.tmp").write_text(MARK, encoding="utf-8")
    out = run(Path(d) / "c")
    check("stray: STOP", "PARSE CHECK STOP" in out)
    check("stray: named", "NOT JSON fresh/r9.json.tmp" in out)
    check("stray: no marker", MARK not in out)

    rec = tree(Path(d) / "e", n=1)
    (rec / "fresh" / "r0.json").write_bytes(b"")
    out = run(Path(d) / "e")
    check("empty file: STOP", "PARSE CHECK STOP" in out and "do not parse 1" in out)

    out = run(Path(d) / "none")
    check("no folder: REFUSED", "PARSE CHECK REFUSED" in out and "PASS" not in out)

ns = {}
exec(CELL.read_text(encoding="utf-8").replace('_x3_parse_check()\n', '_x3_parse_check(full="/nonexistent")\n'), ns)
check("full cell: function deleted after call", "_x3_parse_check" not in ns)

print(f"{ok} of {ok + fail} PASS")
sys.exit(1 if fail else 0)
