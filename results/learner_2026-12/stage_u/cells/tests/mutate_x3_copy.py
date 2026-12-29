"""Deliberately broken copies of x3_copy_cell.py (2026-12-28): each must make test_x3_copy.py fail. First a dry
count: every replacement must occur exactly once in the cell, else that mutation is listed as NOT RUN (a break that
did not apply looks like all is well). Run with python -I."""
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELL = HERE.parent / "x3_copy_cell.py"
TEST = HERE / "test_x3_copy.py"

MUTATIONS = [
    ("prints a file's content", 'rows.append(f"FILE {key} | bytes {len(data)} | sha256 {h} | {status}")',
     'rows.append(f"FILE {key} | bytes {len(data)} | sha256 {h} | {status}"); print(data[:80])'),
    ("skips the Drive check of listed files", "    if bad:\n        refuse(f\"{len(bad)} files listed",
     "    if False:\n        refuse(f\"{len(bad)} files listed"),
    ("overwrites an existing zip", "    if out.exists():\n        refuse(", "    if False:\n        refuse("),
    ("downloads before the checks", "    mpath = u / \"manifest_X3.json\"\n",
     "    mpath = u / \"manifest_X3.json\"\n    __import__('google.colab').colab.files.download('early')\n"),
    ("ignores records not in the manifest", "    if tmp or unlisted:", "    if False:"),
    ("accepts any step", 'if man.get("step") != "X3" or man.get("stage") != "U":', "if False:"),
    ("copies the feature tables too", 'want = [mpath, u / "spec_X3.json"',
     'want = [*sorted((u / "tables").glob("*")), mpath, u / "spec_X3.json"'),
    ("writes the zip on Drive", 'out = Path(out_dir) / "x3_stage_u_files.zip"', 'out = u / "x3_stage_u_files.zip"'),
    ("no size limit on the files", "    if total > max_bytes:", "    if False:"),
    ("no size limit on the zip", "    if len(zb) > max_bytes:", "    if False:"),
    ("prints the FILE lines before the zip check", "    zb = out.read_bytes()\n",
     "    [print(line) for line in rows]\n    zb = out.read_bytes()\n"),
    ("old 300 MB default", "max_bytes=10_000_000):", "max_bytes=300_000_000):"),
    ("copies X2 files that differ", "    if differs:\n", "    if False:\n"),
]


def main():
    src = CELL.read_text(encoding="utf-8")
    caught, missed, not_run = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name, old, new in MUTATIONS:
            n = src.count(old)
            if n != 1:
                not_run.append(f"{name} (found {n} times)")
                continue
            p = Path(tmp) / f"mut_{len(caught) + len(missed)}.py"
            p.write_text(src.replace(old, new), encoding="utf-8")
            r = subprocess.run([sys.executable, "-I", str(TEST), "--cell", str(p)], capture_output=True, text=True)
            fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL ")]
            (caught if r.returncode != 0 else missed).append(f"{name}: {len(fails)} FAIL, e.g. "
                                                              f"{fails[0][5:60] if fails else '-'}")
    for x in caught:
        print("CAUGHT", x)
    for x in missed:
        print("MISSED", x)
    for x in not_run:
        print("NOT RUN", x)
    print(f"MUTATIONS {len(caught)} caught, {len(missed)} missed, {len(not_run)} not run, of {len(MUTATIONS)}")
    return 0 if not missed and not not_run else 1


if __name__ == "__main__":
    sys.exit(main())
