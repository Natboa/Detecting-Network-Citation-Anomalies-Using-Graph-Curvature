"""Shows that test_hb_v2.py can fail: seven deliberately broken copies of u_heartbeat_cell.py, each must make at least
one named test FAIL. Usage: python -I mutate_hb_v2.py <u_cells dir> <ucells dir> <python>"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

U, C, PY = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
SRC = (U / "u_heartbeat_cell.py").read_text(encoding="utf-8")
MUT = {
    "the child is started before orig is released": (
        "            before = _mem().get(\"MemAvailable\")\n            g[\"orig\"] = None",
        "            res_ = inner(*args, **kwargs)\n            before = _mem().get(\"MemAvailable\")\n            g[\"orig\"] = None",
        "orig is None when CoLA's child starts"),
    "no RS check": ("            if rs is None or len(rs) != 1:", "            if False:", "RS of two refuses"),
    "the result is not returned as it is": ("                pass\n            return inner(*args, **kwargs)\n\n",
                                            "                pass\n            return dict(inner(*args, **kwargs))\n\n",
                                            "its result object comes back unchanged"),
    "the watcher keeps its file open": (
        "t0, gone = time.time(), 0\n", "t0, gone = time.time(), 0\nKEEP = open(out, 'a', encoding='utf-8')\n",
        "not held open between lines"),
    "the watcher writes without the mount": ("    if os.path.ismount(mount):\n        gone = 0",
                                             "    if True:\n        gone = 0", "no mount, no file"),
    "the kernel counted as the largest other process": (
        "if not n.isdigit() or int(n) in (pid, os.getpid()):", "if not n.isdigit():", "largest other process drivefs"),
    "the release installed for every step": ("    if STEP == \"X2\":\n        _x2_release_orig_before_cola(STEP)",
                                             "    _x2_release_orig_before_cola(\"X2\")",
                                             "run_pygod left as it is"),
}
bad = 0
for name, (old, new, expect) in MUT.items():
    assert SRC.count(old) == 1, name
    d = Path(tempfile.mkdtemp(prefix="mut_"))
    (d / "u_heartbeat_cell.py").write_text(SRC.replace(old, new), encoding="utf-8")
    r = subprocess.run([PY, "-I", str(U / "tests" / "test_hb_v2.py"), str(d), C], capture_output=True, text=True,
                       timeout=300)
    fails = [l for l in r.stdout.splitlines() if l.startswith("FAIL")]
    hit = any(expect in l for l in fails)
    bad += not hit
    print(f"{'CAUGHT' if hit else 'MISSED'}  {name}: {len(fails)} FAIL, expected one naming '{expect}'", flush=True)
    shutil.rmtree(d, ignore_errors=True)
print(f"\n{len(MUT) - bad} of {len(MUT)} broken copies caught")
sys.exit(1 if bad else 0)
