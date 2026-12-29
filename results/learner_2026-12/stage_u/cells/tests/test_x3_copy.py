"""Offline tests of x3_copy_cell.py and x3_copy_verify.py on a made-up Drive tree (2026-12-28). Every stub file
holds the marker SCORE_MARKER_0.777; no test may see it in what the cell prints. Run with python -I; with --cell PATH
another copy of the cell is tested (the mutation runs use it). Prints one line per case and a total."""
import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELL = HERE.parent / "x3_copy_cell.py"
VERIFY = HERE.parent / "x3_copy_verify.py"
MARK = "SCORE_MARKER_0.777"
RESULTS = []


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_cell(path):
    text = Path(path).read_text(encoding="utf-8")
    body = text.split("# --- call (the tests run the text above this line only) ---")[0]
    ns = {}
    exec(compile(body, str(path), "exec"), ns)
    return ns["_x3_copy"]


def make_tree(root):
    full = root / "drive" / "citecurv" / "full"
    u = full / "eval" / "learner" / "u"

    def put(p, text):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    x3_files = []
    for r in (3, 4, 5):
        x3_files.append(put(u / "tables" / f"inj{r}.parquet", f"table {r} {MARK}\n" * 50))
        x3_files.append(put(u / "tables" / f"inj{r}.code.json", f'{{"r": {r}, "m": "{MARK}"}}'))
        put(u / f"inj{r}" / "gates_X2.json", f'{{"gate": "{MARK}", "r": {r}}}')
        put(u / f"inj{r}" / "scores" / "frames.json", f'{{"frames": "{MARK}", "r": {r}}}')
        put(u / f"inj{r}" / "runs" / "full_0" / "scores.parquet", f"run {r} {MARK}")
    for name in ("learner_full_inj3", "delta_main_learner_full__full__age_matched_blatant",
                 "delta_pooled_learner_full__full__age_matched_subtle", "matched_fresh"):
        x3_files.append(put(u / "records" / f"{name}.json", f'{{"auroc": "{MARK}", "name": "{name}"}}'))
    x3_files.append(put(u / "records" / "summary.json", f'{{"lines": ["{MARK}"]}}'))
    for name in ("injection_main.csv", "injection_delta.csv", "tables.md"):
        x3_files.append(put(u / "report_tables" / name, f"method,auroc\nfull,{MARK}\n"))
    spec = put(u / "spec_X3.json", f'{{"phase": "final", "m": "{MARK}"}}')
    put(u / "same_as_stored_inj3.json", f'{{"status": "PASS", "value": "{MARK}"}}')
    for n in ("heartbeat_U0_20261227-135315.txt", "heartbeat_X3_20261228-031202.txt", "watch_X3_20261228-031202.txt"):
        put(u / n, f"line {MARK}\n")
    put(u / "cross_host_aaaa1111.json", f'{{"status": "PASS", "m": "{MARK}"}}')
    put(full / "eval" / "learner" / "opened.json", f'[{{"stage": "U", "m": "{MARK}"}}]')
    rel = lambda p: p.relative_to(full).as_posix()  # noqa: E731
    for r in (3, 4, 5):
        d = u / f"inj{r}"
        files = {rel(d / "gates_X2.json"): sha((d / "gates_X2.json").read_bytes()),
                 rel(d / "scores" / "frames.json"): sha((d / "scores" / "frames.json").read_bytes()),
                 rel(d / "runs" / "full_0" / "scores.parquet"): sha((d / "runs" / "full_0" / "scores.parquet")
                                                                    .read_bytes())}
        put(d / "manifest_X2.json", json.dumps({"files": files, "step": "X2"}))
    man = {"files": {rel(p): sha(p.read_bytes()) for p in x3_files + [spec]}, "commit": "996dc35", "step": "X3",
           "stage": "U", "realisations": [3, 4, 5], "n_records": 5, "written_utc": "2026-12-28 20:00:00"}
    put(u / "manifest_X3.json", json.dumps(man, indent=1))
    out = root / "content"
    out.mkdir()
    return full, out


class FakeFiles:
    def __init__(self):
        self.calls = []

    def download(self, path):
        self.calls.append(path)


def install_fake_colab():
    fake = FakeFiles()
    g = types.ModuleType("google")
    c = types.ModuleType("google.colab")
    c.files = fake
    g.colab = c
    sys.modules["google"], sys.modules["google.colab"] = g, c
    return fake


def run(fn, full, out, **kw):
    fake = install_fake_colab()
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(buf):
        try:
            fn(full=str(full), out_dir=str(out), **kw)
        except RuntimeError as e:
            err = str(e)
    return buf.getvalue(), err, fake


def case(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name}{(' | ' + detail) if detail and not ok else ''}", flush=True)


def fresh(tmp, tag):
    root = Path(tmp) / tag
    root.mkdir()
    return make_tree(root)


def refusal_case(fn, tmp, tag, mutate, expect_word):
    full, out = fresh(tmp, tag)
    u = full / "eval" / "learner" / "u"
    mutate(full, u, out)
    before = sorted(p.name for p in out.iterdir())
    text, err, fake = run(fn, full, out)
    after = sorted(p.name for p in out.iterdir())
    ok = (err is not None and expect_word in err and MARK not in text and MARK not in (err or "")
          and not fake.calls and before == after and "FILE " not in text)
    case(f"refuses: {tag}", ok, f"err={err!r} calls={fake.calls} before={before} after={after}")


def main(cell_path):
    fn = load_cell(cell_path)
    with tempfile.TemporaryDirectory() as tmp:
        # the good case
        full, out = fresh(tmp, "good")
        text, err, fake = run(fn, full, out)
        z = out / "x3_stage_u_files.zip"
        case("good: no refusal", err is None, str(err))
        case("good: no marker printed", MARK not in text)
        case("good: one download of the zip", fake.calls == [str(z)], str(fake.calls))
        want = {"eval/learner/u/manifest_X3.json", "eval/learner/u/spec_X3.json", "eval/learner/u/same_as_stored_inj3.json",
                "eval/learner/opened.json", "eval/learner/u/cross_host_aaaa1111.json"}
        want |= {f"eval/learner/u/records/{n}.json" for n in ("learner_full_inj3", "summary", "matched_fresh",
                                                              "delta_main_learner_full__full__age_matched_blatant",
                                                              "delta_pooled_learner_full__full__age_matched_subtle")}
        want |= {f"eval/learner/u/report_tables/{n}" for n in ("injection_main.csv", "injection_delta.csv", "tables.md")}
        want |= {f"eval/learner/u/{n}" for n in ("heartbeat_U0_20261227-135315.txt", "heartbeat_X3_20261228-031202.txt",
                                                 "watch_X3_20261228-031202.txt")}
        for r in (3, 4, 5):
            want |= {f"eval/learner/u/inj{r}/gates_X2.json", f"eval/learner/u/inj{r}/manifest_X2.json",
                     f"eval/learner/u/inj{r}/scores/frames.json"}
        names = set(zipfile.ZipFile(z).namelist()) if z.exists() else set()
        case("good: zip holds exactly the files to copy and COPY_LIST.txt", names == want | {"COPY_LIST.txt"},
             str(sorted(names ^ (want | {"COPY_LIST.txt"}))))
        case("good: no feature table and no runs file in the zip",
             not any("/tables/" in n or "/runs/" in n for n in names))
        same = z.exists() and all(zipfile.ZipFile(z).read(n) == (full / n).read_bytes() for n in want)
        case("good: every member's bytes equal Drive's", same)
        lines = [ln for ln in text.splitlines() if ln.startswith("FILE ")]
        case("good: one FILE line per file", len(lines) == len(want), str(len(lines)))
        st = {ln.split(" | ")[0][5:]: ln.split(" | ")[3] for ln in lines}
        case("good: records, tables, spec EQUAL to manifest_X3",
             all(st[k] == "manifest_X3 EQUAL" for k in want if "/records/" in k or "/report_tables/" in k
                 or k.endswith("spec_X3.json")), str(st))
        case("good: gates and frames EQUAL to manifest_X2",
             all(st[k] == "manifest_X2 EQUAL" for k in want if k.endswith(("gates_X2.json", "frames.json"))))
        case("good: manifests, heartbeat, watch, cross_host, opened, same_as_stored NOT LISTED",
             all(st[k] == "NOT LISTED" for k in want if k.endswith(("manifest_X3.json", "manifest_X2.json", ".txt",
                                                                    "cross_host_aaaa1111.json", "opened.json",
                                                                    "same_as_stored_inj3.json"))))
        zl = [ln for ln in text.splitlines() if ln.startswith("ZIP ")]
        case("good: ZIP line sha256 equals the zip file", len(zl) == 1 and z.exists()
             and zl[0].split(" | ")[2] == "sha256 " + sha(z.read_bytes()), str(zl))
        case("good: the tables were checked on Drive", "CHECKED ON DRIVE all 15 files" in text and "6 of them under u/tables/" in text)
        drive_before = {p: p.read_bytes() for p in full.rglob("*") if p.is_file()}
        # the verifier on the good zip
        dest = Path(tmp) / "laptop" / "u_x3_files"
        zsha = zl[0].split(" | ")[2].split()[1] if zl else ""
        v = subprocess.run([sys.executable, "-I", str(VERIFY), str(z), zsha, str(dest)], capture_output=True, text=True)
        case("verify: good zip ALL EQUAL, exit 0", v.returncode == 0 and "VERIFY ALL EQUAL" in v.stdout, v.stdout + v.stderr)
        case("verify: prints no marker", MARK not in v.stdout + v.stderr)
        v2 = subprocess.run([sys.executable, "-I", str(VERIFY), str(z), "0" * 64, str(Path(tmp) / "laptop" / "b")],
                            capture_output=True, text=True)
        case("verify: a wrong page sha256 fails", v2.returncode == 1 and "page DIFFERS" in v2.stdout, v2.stdout)
        v3 = subprocess.run([sys.executable, "-I", str(VERIFY), str(z), zsha, str(dest)], capture_output=True, text=True)
        case("verify: a non-empty folder refuses", v3.returncode == 2, v3.stdout)
        bad_zip = Path(tmp) / "bad.zip"
        with zipfile.ZipFile(z) as zi, zipfile.ZipFile(bad_zip, "w") as zo:
            for n in zi.namelist():
                data = zi.read(n)
                if n.endswith("summary.json"):
                    data = data + b" "
                zo.writestr(n, data)
        v4 = subprocess.run([sys.executable, "-I", str(VERIFY), str(bad_zip), sha(bad_zip.read_bytes()),
                             str(Path(tmp) / "laptop" / "c")], capture_output=True, text=True)
        case("verify: a changed member fails", v4.returncode == 1 and "summary.json" in v4.stdout, v4.stdout)
        # a second run does not overwrite the zip
        zbytes = z.read_bytes() if z.exists() else b""
        text2, err2, fake2 = run(fn, full, out)
        case("refuses: second run, zip exists", err2 is not None and "exists already" in err2 and not fake2.calls
             and z.exists() and z.read_bytes() == zbytes, str(err2))
        case("good: Drive unchanged by two runs", drive_before == {p: p.read_bytes() for p in full.rglob("*") if p.is_file()})
        # without download
        full, out = fresh(tmp, "nodl")
        text, err, fake = run(fn, full, out, download=False)
        case("good: download=False asks no download", err is None and not fake.calls and "no download asked" in text)

        refusal_case(fn, tmp, "no manifest_X3", lambda f, u, o: (u / "manifest_X3.json").unlink(), "does not exist")
        refusal_case(fn, tmp, "manifest of another step",
                     lambda f, u, o: (u / "manifest_X3.json").write_text(json.dumps(
                         {**json.loads((u / "manifest_X3.json").read_text()), "step": "X2"})), "not X3")
        refusal_case(fn, tmp, "manifest of another stage",
                     lambda f, u, o: (u / "manifest_X3.json").write_text(json.dumps(
                         {**json.loads((u / "manifest_X3.json").read_text()), "stage": "T"})), "not X3")
        refusal_case(fn, tmp, "a listed record differs",
                     lambda f, u, o: (u / "records" / "learner_full_inj3.json").write_text("changed " + MARK), "differ")
        refusal_case(fn, tmp, "a listed feature table differs",
                     lambda f, u, o: (u / "tables" / "inj4.parquet").write_text("changed " + MARK), "differ")
        refusal_case(fn, tmp, "a listed feature table missing",
                     lambda f, u, o: (u / "tables" / "inj5.parquet").unlink(), "missing or differ")
        refusal_case(fn, tmp, "spec_X3.json differs",
                     lambda f, u, o: (u / "spec_X3.json").write_text("changed " + MARK), "differ")
        refusal_case(fn, tmp, "a record not in the manifest",
                     lambda f, u, o: (u / "records" / "late.json").write_text(MARK), "not in manifest_X3")
        refusal_case(fn, tmp, "a report table not in the manifest",
                     lambda f, u, o: (u / "report_tables" / "extra.csv").write_text(MARK), "not in manifest_X3")
        refusal_case(fn, tmp, "a .tmp under records",
                     lambda f, u, o: (u / "records" / "summary.json.tmp").write_text(MARK), ".tmp")
        refusal_case(fn, tmp, "manifest_X2 of inj4 missing",
                     lambda f, u, o: (u / "inj4" / "manifest_X2.json").unlink(), "manifest_X2.json does not exist")
        refusal_case(fn, tmp, "gates_X2 of inj5 missing",
                     lambda f, u, o: (u / "inj5" / "gates_X2.json").unlink(), "do not exist")
        refusal_case(fn, tmp, "same_as_stored missing",
                     lambda f, u, o: (u / "same_as_stored_inj3.json").unlink(), "do not exist")
        refusal_case(fn, tmp, "opened.json missing",
                     lambda f, u, o: (f / "eval" / "learner" / "opened.json").unlink(), "do not exist")
        refusal_case(fn, tmp, "frames.json differs from manifest_X2",
                     lambda f, u, o: (u / "inj3" / "scores" / "frames.json").write_text("changed " + MARK), "differ")
        refusal_case(fn, tmp, "zip exists already",
                     lambda f, u, o: (o / "x3_stage_u_files.zip").write_bytes(b"old"), "exists already")
        full, out = fresh(tmp, "too big")
        text, err, fake = run(fn, full, out, max_bytes=100)
        case("refuses: files larger than max_bytes", err is not None and "files hold" in err and "above the limit" in err
             and not fake.calls and not any(out.iterdir()) and MARK not in text, str(err))
        # the zip itself above the limit while the files are below it: refused before any download or FILE line
        full, out = fresh(tmp, "zip too big")
        text0, err0, _ = run(fn, full, out, download=False)
        zl0 = [ln for ln in text0.splitlines() if ln.startswith("ZIP ")]
        n_files = int(zl0[0].split("bytes of the files ")[1].split(")")[0]) if zl0 else 0
        n_zip = int(zl0[0].split(" | ")[1].split()[1]) if zl0 else 0
        (out / "x3_stage_u_files.zip").rename(out / "first.zip")
        text, err, fake = run(fn, full, out, max_bytes=n_files)
        case("setup: the stub zip is larger than its files", 0 < n_files < n_zip, f"{n_files} {n_zip}")
        case("refuses: zip larger than max_bytes, files not", err is not None and "the zip holds" in err
             and "not downloaded" in err and not fake.calls and "FILE " not in text and MARK not in text, str(err))
        import inspect
        case("default limit is 10_000_000 bytes", inspect.signature(fn).parameters["max_bytes"].default == 10_000_000)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"TOTAL {len(RESULTS) - n_fail} of {len(RESULTS)} PASS")
    return n_fail


if __name__ == "__main__":
    cell = Path(sys.argv[sys.argv.index("--cell") + 1]) if "--cell" in sys.argv else CELL
    sys.exit(1 if main(cell) else 0)
