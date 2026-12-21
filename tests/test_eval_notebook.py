"""S4.3 Task 8: notebooks/50_eval.ipynb drives the full-run matrix.

Every code cell parses once its shell / magic lines are replaced by `pass` at their own indentation, and the notebook
names the pieces the plan requires (TGN folders of the full run, the ORC child job, the strict memo, the memo loader,
the shuffle gate with drift, the split check, the watchdog, the Drive flush, the BLAS pin). The shuffle cell defines
every gate name it writes.
"""

import ast
import json
import os
import re
from pathlib import Path

import pytest

NB =Path(__file__).resolve().parents[1] / "notebooks" / "50_eval.ipynb"
REQUIRED = ["TGN_full_seed", "orc_job", "require_orc_memo=True", "load_orc_memo", "gate_shuffle_tgn", "split.yaml",
            "MAX_HOURS", "flush_and_unmount", "OPENBLAS_CORETYPE",
            # the process-group runner moved to citecurv.eval.child (plan 2026-11-29 Task 2); tests/test_child.py
            # pins start_new_session=True and killpg in that module's source
            "from citecurv.eval.child import", "kill_recorded_child",
            "return_degrees=True", "aliases", "shuffle_components_record(", "orc_memo_sha256", "SMOKE_PEAK",
            "redirect_stdout", "gates_repro_0", "drift_tol",
            # option A (plan 2026-11-26-orc-dir-closed-form, Task 4)
            "reference_overlap(", "real_orcdir", "coupling=coupling()", "citing_uncited"]


def code_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return [("".join(c["source"]) if isinstance(c["source"], list) else c["source"])
            for c in nb["cells"] if c["cell_type"] == "code"]


def indexed_code_cells():
    """(notebook cell index, source) of every code cell; the index is the DOM `.cell` index Colab shows."""
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return [(i, "".join(c["source"]) if isinstance(c["source"], list) else c["source"])
            for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]


# folder paths only: "no_temporal_keep_temp" is also a run-group tag and a report alias, which stay
OLD_ROOT = re.compile(r'matrix"\s*/\s*"(?:real|no_temporal_keep_temp)"|matrix/(?:real|no_temporal_keep_temp)(?!_orcdir)')


def test_only_cell_4_names_the_matrix_roots_and_they_are_the_orcdir_ones():
    """Option A: the rerun writes to real_orcdir / no_temporal_keep_temp_orcdir; no other cell names the C3 roots of
    2026-11-25 in any form (Python paths, shell lines), so old and new records never mix."""
    cells = dict(indexed_code_cells())
    assert 'MATRIX_ROOT = EVAL / "matrix" / "real_orcdir"' in cells[4]
    assert 'KEEP_ROOT = EVAL / "matrix" / "no_temporal_keep_temp_orcdir"' in cells[4]
    for i, src in cells.items():
        if i != 4:
            assert not OLD_ROOT.search(src), f"cell {i} names an old matrix root: {OLD_ROOT.search(src).group(0)}"


def test_matrix_calls_pass_the_coupling():
    cells = dict(indexed_code_cells())
    for i in (13, 14, 20):
        src = cells[i]
        calls = len(re.findall(r"\brun_matrix\(|\brun_pipeline\(", src))
        assert calls and src.count("coupling=") >= calls, f"cell {i}: {calls} calls, {src.count('coupling=')} couplings"
        assert "MEMO = memo(" not in src and "load_orc_memo(" not in src, f"cell {i} still loads an ORC memo"
        assert "orc_memo=" not in src and "require_orc_memo" not in src, f"cell {i} still passes an ORC memo"


def test_no_orc_job_outside_c1_and_c2():
    """C4 is dropped (its cell raises first), C5a no longer runs the shuffled ORC job (option A computes no ORC)."""
    call = re.compile(r"(?<!def )\brun_orc_job\(")
    for i, src in indexed_code_cells():
        if call.search(src) and i not in (9, 11):
            first = next(line for line in src.splitlines() if line.strip() and not line.lstrip().startswith("#"))
            assert first.startswith("raise "), f"cell {i} runs an ORC job"
    assert not call.search(dict(indexed_code_cells())[18])


def runnable(src: str) -> str:
    return "\n".join(re.sub(r"^(\s*)[!%].*$", r"\1pass", line) for line in src.splitlines())


def test_eval_notebook_cells_compile_and_name_the_full_run():
    cells = code_cells()
    assert cells
    for i, src in enumerate(cells):
        ast.parse(runnable(src), filename=f"50_eval cell {i}")
    text = "\n".join(cells)
    for name in REQUIRED:
        assert name in text, name
    shuffle = [c for c in cells if "gate_shuffle_tgn(" in c]
    assert len(shuffle) == 1
    tree = ast.parse(runnable(shuffle[0]))
    assigned = {t.id for node in ast.walk(tree) if isinstance(node, ast.Assign) for t in node.targets
                if isinstance(t, ast.Name)}
    gate_keys = re.findall(r'"gates":\s*\{([^}]*)\}', shuffle[0])
    for block in gate_keys:
        for name in re.findall(r":\s*([A-Za-z_][A-Za-z0-9_]*)", block):
            assert name in assigned, f"shuffle cell writes gate {name!r} it does not define"


def test_install_cell_makes_the_running_kernel_import_the_package(tmp_path, monkeypatch):
    """Colab 2026-11-25 (C3): the kernel started before `pip install -e` wrote its .pth, so `import citecurv` found the
    repo root /content/citecurv as a namespace package and `citecurv.eval` was missing. After the install cell the
    running kernel must import the package from REPO_DIR/src, even with a stale namespace `citecurv` already loaded."""
    import os
    import sys
    import types

    cell = [c for c in code_cells() if "pip install -q -e" in c]
    assert len(cell) == 1
    pkg = tmp_path / "src" / "citecurv"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("MARKER = 'repo src'\n")
    (pkg / "eval").mkdir()
    (pkg / "eval" / "__init__.py").write_text("")
    src = runnable(cell[0]).replace('COMMIT = "SET-COMMIT"', 'COMMIT = "abc1234"')
    src = re.sub(r'^REPO_DIR = .*$', lambda m: f'REPO_DIR = {tmp_path.as_posix()!r}', src, flags=re.M)
    monkeypatch.setenv("CITECURV_GPU_STEP", "1")  # skip the ORC pins check: nothing is installed in this test
    monkeypatch.delenv("CITECURV_PYGOD", raising=False)  # and the PyGOD route (plan 2026-11-29 Task 10)
    # the cell sets CITECURV_DYGLIB_ROOT under REPO_DIR (here tmp_path); record it so the monkeypatch undo restores it
    monkeypatch.delenv("CITECURV_DYGLIB_ROOT", raising=False)
    saved_mods = {k: v for k, v in sys.modules.items() if k == "citecurv" or k.startswith("citecurv.")}
    saved_path = list(sys.path)
    stale = types.ModuleType("citecurv")
    stale.__path__ = [str(tmp_path)]  # the namespace package the kernel saw: repo root, no __init__.py
    try:
        for k in saved_mods:
            del sys.modules[k]
        sys.modules["citecurv"] = stale
        exec(compile(src, "50_eval install cell", "exec"), {"os": os, "sys": sys})
        import citecurv
        import citecurv.eval  # noqa: F401
        assert getattr(citecurv, "MARKER", None) == "repo src"
    finally:
        for k in [k for k in sys.modules if k == "citecurv" or k.startswith("citecurv.")]:
            del sys.modules[k]
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def test_install_cell_test_leaves_the_environment_alone(tmp_path):
    """Colab C0 2026-11-26: the install-cell test exec'd the cell, which sets CITECURV_DYGLIB_ROOT to a path under the
    test's tmp_path and never restored it, so tests/test_tgn_infer.py run later in the same process failed with
    FileNotFoundError (DyGLib). After the test (and its monkeypatch undo) the variable is what it was before."""
    import os

    import pytest as _pytest

    key = "CITECURV_DYGLIB_ROOT"
    before = os.environ.get(key)
    mp = _pytest.MonkeyPatch()
    try:
        test_install_cell_makes_the_running_kernel_import_the_package(tmp_path, mp)
    finally:
        mp.undo()
    assert os.environ.get(key) == before


def test_report_child_starts_after_the_inputs_are_freed():
    c6 = [c for c in code_cells() if "citecurv.eval.report_s43" in c]
    assert len(c6) == 1
    assert c6[0].index("free_inputs()") < c6[0].index("citecurv.eval.report_s43")



def test_c6_builds_the_batches_file_on_drive_when_missing():
    """2026-11-28: batches_s43.json had no builder (final review M13) and its DOI lookup lives only on Drive, so the
    C6 cell builds it there: the hash-checked RWDB snapshot (data/labels/rwdb_counts.json), the slice's works plus the
    S1.3 lookup as id_doi, the run's event ids as present_ids, report_s43.batches_info; an existing file is reused."""
    cells = dict(indexed_code_cells())
    src = cells[22]
    build = src.index("if not BATCH_FILE.exists():")
    read = src.index("batch_info = json.loads(BATCH_FILE.read_text())")
    assert build < read
    block = src[build:read]
    for name in ("rwdb_counts.json", "sha256", "labeled_works_openalex.parquet", 'INPUTS["works"]',
                 "present_ids=", "R.batches_info(", "load_records("):
        assert name in block, name


def test_run_tags_record_the_coupling_not_an_unused_orc_memo():
    """Final review of option A: the closed cells read no ORC memo, so tags_for hashes a memo file only when one is
    passed, and records the coupling (rows and a hash of its counts) that produced the scores; the shuffled run of
    C5c records its own coupling."""
    cells = dict(indexed_code_cells())
    assert 'memo_path or EVAL / "orc_matrix.parquet"' not in cells[4]
    assert "coupling_frame" in cells[4] and '"coupling": ' in cells[4]
    assert "coupling_frame=shuf_coupling" in cells[20]
    for i in (13, 14):
        before_tags = cells[i].split("tags_for(")[0]
        assert "coupling()" in before_tags, f"cell {i}: the coupling must exist before the first tags_for call"


# ----------------------------------------------------------------------------- S4.4 / S4.5 (plan 2026-11-29, Task 10)
# The tests below read the notebook's TEXT: which cells exist, in which order, which names they call with which
# arguments, and in which order the calls come. They prove that the pieces of Part 2 are present and in the planned
# order, not that the cells work on Colab; the Colab steps D0 to D4 are that test. The few behaviour checks run the
# pure functions of the D helpers cell (the write-root guard, the VmRSS stop, the manifests, the step rules) and the
# install cell's wheel-page functions on the laptop.

D_ORDER = ("D helpers", "D0", "D1", "D1b", "D3.0", "D3 L4", "D3 CPU", "D4")
D_MARK = re.compile(r"# (D helpers|D0|D1b|D1|D3\.0|D3 L4|D3 CPU|D4)\. ")
D_MAX_HOURS = {"D0": "1", "D1": "4", "D1b": "5", "D3.0": "2.5", "D3 L4": "3", "D3 CPU": "d3_cpu_max_hours(",
               "D4": "12"}
# callee -> (positional index, keyword) of the path the call writes; the D cells route every such path through the
# helper cell's write-root guard W(...) (or data_inj / infer_inj / inj_dir, which return W(...))
WRITERS = {"write_run": (0, "run_dir"), "save_planted": (1, "out_dir"), "save_capped": (1, "out_dir"),
           "inject_dyglib_dataset": (3, "out_dir"), "infer_tgn": (3, "out_dir"), "run_base_cells": (2, "base_root"),
           "run_injected_cells": (3, "out_dir"), "curvgad_input": (3, "path"), "write_pygod_job": (0, "job_dir"),
           "curvgad_records": (None, "records_dir"), "curvgad_not_run_record": (None, "records_dir"),
           "to_parquet": (0, None), "to_csv": (0, None), "save": (0, None), "savez": (0, None),
           "copyfile": (1, None), "copy": (1, None), "copytree": (1, None), "move": (1, None)}
PATH_KEYWORDS = ("features_path", "booster_path", "heartbeat", "records_dir", "out_dir")
RECEIVER_WRITES = ("write_text", "write_bytes", "mkdir", "touch", "unlink", "rmdir")
ROOT_CALLS = ("W", "data_inj", "infer_inj", "inj_dir")
# helpers of the D helpers cell that pass their first argument through W(...) themselves (checked below), so a call
# site may hand them S44 / S45 / LOCAL paths directly: the guard then runs inside the helper at run time
GUARDED = ("put_json", "put_frame", "put_text", "write_manifest")


def d_cells() -> dict:
    """{step: (notebook cell index, source)} of the S4.4 / S4.5 code cells, in notebook order."""
    found = {}
    for i, src in indexed_code_cells():
        m = D_MARK.match(src)
        if m:
            assert m.group(1) not in found, f"two cells for {m.group(1)}"
            found[m.group(1)] = (i, src)
    return found


def _tree(src):
    return ast.parse(runnable(src))


def _callee(call):
    f = call.func
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _callee(n) == name]


def _rooted(node, derived) -> bool:
    """The path expression is built on W(...) (or a root helper), or on a name every assignment of which is."""
    if isinstance(node, ast.Call):
        name = _callee(node)
        if isinstance(node.func, ast.Name) and name in ROOT_CALLS:
            return True
        if isinstance(node.func, ast.Name) and name in ("str", "Path") and node.args:
            return _rooted(node.args[0], derived)
        if isinstance(node.func, ast.Attribute) and name in ("with_name", "with_suffix", "joinpath"):
            return _rooted(node.func.value, derived)
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _rooted(node.left, derived)
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        return _rooted(node.value, derived)
    return isinstance(node, ast.Name) and node.id in derived


def _walk_scope(node):
    """The nodes of one scope: node's descendants, not entering nested functions or lambdas."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(n))


def _derive(nodes, params=(), inherited=frozenset()) -> set:
    """Names of one scope that hold a write-root path: every binding of the name is a single-name assignment of a
    rooted expression (a parameter, loop target or tuple target never is); names of the enclosing module that the
    scope does not bind are inherited."""
    single = {id(n.targets[0]): n.value for n in nodes
              if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    values = {p: [None] for p in params}
    for n in nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            values.setdefault(n.id, []).append(single.get(id(n)))
    derived = {n for n in inherited if n not in values}
    changed = True
    while changed:
        changed = False
        for name, vals in values.items():
            if name not in derived and all(v is not None and _rooted(v, derived) for v in vals):
                derived.add(name)
                changed = True
    return derived


def _scoped_writes(tree):
    """(what, path expression, derived names of its scope) for every write of a cell, module level and functions."""
    top_nodes = list(_walk_scope(tree))
    top = _derive(top_nodes)
    out = [(w, e, top) for w, e in _write_targets(top_nodes)]
    for f in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        a = f.args
        params = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs] + [x.arg for x in (a.vararg, a.kwarg) if x]
        nodes = list(_walk_scope(f))
        d = _derive(nodes, params, inherited=top)
        out += [(w, e, d) for w, e in _write_targets(nodes)]
    return out


def _write_targets(nodes):
    out = []
    for n in nodes:
        if isinstance(n, ast.Call):
            name = _callee(n)
            if name in WRITERS:
                pos, kw = WRITERS[name]
                if pos is not None and len(n.args) > pos:
                    out.append((name, n.args[pos]))
                out += [(f"{name}({k.arg}=)", k.value) for k in n.keywords if k.arg == kw]
            out += [(f"{name}({k.arg}=)", k.value) for k in n.keywords
                    if k.arg in PATH_KEYWORDS and (name not in WRITERS or k.arg != WRITERS[name][1])]
            if name == "open" and len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and \
                    set(str(n.args[1].value)) & set("wax"):
                out.append(("open", n.args[0]))
            if isinstance(n.func, ast.Attribute) and name in RECEIVER_WRITES:
                out.append((name, n.func.value))
        elif isinstance(n, ast.Dict):
            out += [("spec out", v) for k, v in zip(n.keys, n.values) if isinstance(k, ast.Constant) and k.value == "out"]
        elif isinstance(n, ast.List):
            for a, b in zip(n.elts, n.elts[1:]):
                if isinstance(a, ast.Constant) and a.value == "--out":
                    out.append(("--out", b))
    return out


def _helpers(tmp_path, **extra):
    """The D helpers cell executed with stand-ins for the Drive and local folders of cell 4."""
    g = {"__name__": "d_helpers", "EVAL": tmp_path / "drive" / "eval", "DRIVE": tmp_path / "drive",
         "LOCAL": tmp_path / "local", "COMMIT": "test", **extra}
    exec(compile(runnable(d_cells()["D helpers"][1]), "50_eval D helpers", "exec"), g)
    return g


def test_s44_s45_cells_follow_c6_in_plan_order():
    cells = d_cells()
    assert tuple(cells) == D_ORDER
    idx = [cells[s][0] for s in D_ORDER]
    assert idx == sorted(idx) and idx[0] > 22
    for step, (_, src) in cells.items():
        ast.parse(runnable(src), filename=f"50_eval {step}")
    assert "citecurv.eval.report_s43" in dict(indexed_code_cells())[22]  # the S4.3 cells keep their indices


def test_s44_s45_step_cells_have_their_watchdog_and_release():
    cells = d_cells()
    heavy = ("load_inputs(", "run_child(", "run_pygod(", "infer_tgn(", "tier_scores(", "plant_groups(",
             "subprocess.run(", "verify_manifest(", "drive_budget_check(")
    for step, want in D_MAX_HOURS.items():
        src = cells[step][1]
        assert re.search(rf"^MAX_HOURS = {re.escape(want)}", src, re.M), f"{step}: MAX_HOURS {want} (Part 2)"
        w = src.index("start_watchdog(MAX_HOURS")
        first = min((src.index(h) for h in heavy if h in src), default=len(src))
        assert w < first, f"{step}: work starts before the MAX_HOURS watchdog"
        code = [line for line in src.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        assert code[-1].startswith("release("), f"{step} ends with {code[-1]!r}, not with the runtime release"
    for node in _tree(cells["D helpers"][1]).body:  # the helper cell defines; it starts and writes nothing
        assert isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign)), ast.unparse(node)[:80]


def test_s44_s45_cells_write_only_under_their_roots():
    """Every path a D cell writes (library writers, file methods, the report spec's "out", the tables' --out) is built
    on W(...), the helper cell's write-root guard, or goes through a helper that applies W itself; W never receives an
    S4.3 matrix path. The guard's own rule is the next test."""
    cells = d_cells()
    for step, (_, src) in cells.items():
        tree = _tree(src)
        targets = _scoped_writes(tree)
        for what, expr, derived in targets:
            assert _rooted(expr, derived), f"{step}: {what} writes to {ast.unparse(expr)!r} without W(...)"
        for call in _calls(tree, "W"):
            assert not re.search(r"MATRIX_ROOT|KEEP_ROOT|matrix", ast.unparse(call)), f"{step}: {ast.unparse(call)}"
        if step != "D helpers":
            assert targets or any(_calls(tree, g) for g in GUARDED), f"{step} writes nothing?"
    defs = {f.name: f for f in _tree(cells["D helpers"][1]).body if isinstance(f, ast.FunctionDef)}
    for name in ROOT_CALLS[1:]:
        rets = [n for n in ast.walk(defs[name]) if isinstance(n, ast.Return)]
        assert rets and all(isinstance(r.value, ast.Call) and _callee(r.value) == "W" for r in rets), name
    for name in GUARDED:
        first = defs[name].args.args[0].arg
        passes = [c for c in ast.walk(defs[name]) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                  and c.func.id in ("W",) + GUARDED and c.args and ast.unparse(c.args[0]) == first]
        assert passes, f"{name} must pass its path through W(...)"


def test_write_root_guard_refuses_s43_and_original_tgn_paths(tmp_path):
    g = _helpers(tmp_path)
    W, D, L = g["W"], tmp_path / "drive", tmp_path / "local"
    E = D / "eval"
    ok = [E / "s44" / "runs" / "xgboost_0" / "metrics.json", E / "s45" / "base" / "host_0a1b2c3d" / "runs",
          E / "s45" / "inj2" / "truth.parquet", D / "tgn" / "data_inj1" / "ml_full_inj1.csv",
          D / "tgn" / "infer" / "TGN_full_seed0_inj0" / "done.json", L / "hb_report.json"]
    for p in ok:
        assert Path(W(p)) == Path(os.path.normpath(p))
    assert g["data_inj"](2) == D / "tgn" / "data_inj2" and g["infer_inj"](1) == D / "tgn" / "infer" / \
        "TGN_full_seed0_inj1" and g["inj_dir"](0) == E / "s45" / "inj0"
    bad = [E / "matrix" / "real_orcdir" / "runs" / "full_0" / "metrics.json", E / "s44" / ".." / "matrix" / "x.json",
           E / "s45x" / "y.json", E / "report_inputs_orcdir" / "spec.json", D / "tgn" / "data" / "ml_full.csv",
           D / "tgn" / "infer" / "TGN_full_seed0" / "tgn_event_scores.parquet", D / "tgn" / "data_injx" / "a",
           D / "tgn" / "runs" / "TGN_full_seed0" / "x", D / "events.parquet", tmp_path / "elsewhere.json"]
    for p in bad:
        with pytest.raises(RuntimeError):
            W(p)


def test_d_helper_rules_follow_part_2(tmp_path):
    class Mem:
        now = 30.0

        @staticmethod
        def rss_gb():
            return Mem.now

    g = _helpers(tmp_path, MemLog=Mem, release=lambda why: None)
    g["vmrss_check"](None, "the first cell")  # no baseline yet: printed only
    g["vmrss_check"](28.0, "a cell")          # 30 <= 28 + 2
    with pytest.raises(RuntimeError, match="smoke baseline"):
        g["vmrss_check"](27.9, "a cell")      # 30 > 27.9 + 2: stop (cell 13's rule)
    h = g["d3_cpu_max_hours"]
    assert h(1, 0.5) == pytest.approx(1.5 * (0.5 + 4)) and h(2, 0.5) == pytest.approx(1.5 * (2 * 0.5 + 6))
    with pytest.raises(ValueError):
        h(3, 0.5)
    route = g["cola_route"]  # a 2-epoch probe of 60 s, 100 epochs: 3000 s projected
    assert route(60, 2, 100, 4, 1.0) == ("full", pytest.approx(3000 / 3600))  # 0.83 h <= 4 - 1 - 0.75
    assert route(60, 2, 100, 4, 2.5)[0] == "D1b"                               # 0.83 h > 0.75 h left, <= 3 h
    assert route(250, 2, 100, 4, 0.0)[0] == "maor"                             # 3.47 h > 3 h
    assert route(60, 2, 100, 4, 1.0, killed_memory=True)[0] == "capped"
    assert g["gadnr_route"](30e9, 51e9) == "capped" and g["gadnr_route"](20e9, 51e9) == "full"
    assert g["remaining_gb"]("D3.0") == pytest.approx(70.5) and g["remaining_gb"]("D3 L4") == pytest.approx(60.0)
    assert g["remaining_gb"]("D3 CPU", n_cpu_left=2) == pytest.approx(11.0)
    done = {"planted_sha256": "p", "scores_sha256": "s", "embeddings_sha256": "e"}
    m = g["done_matches"]
    assert m(done, "p", "s", "e")
    assert not (m(done, "q", "s", "e") or m(done, "p", "t", "e") or m(done, "p", "s", "f") or m(None, "p", "s", "e"))


def test_manifests_catch_a_changed_file(tmp_path):
    g = _helpers(tmp_path, release=lambda why: None)
    a = g["put_text"](g["S45"] / "inj0" / "a.txt", "one")
    b = g["put_text"](g["data_inj"](0) / "b.txt", "two")
    m = g["write_manifest"](g["S45"] / "manifest_test.json", [a, b], step="test")
    assert set(m["files"]) == {"eval/s45/inj0/a.txt", "tgn/data_inj0/b.txt"}
    assert g["verify_manifest"](g["S45"] / "manifest_test.json")["step"] == "test"
    b.write_text("changed")
    g["verify_manifest"](g["S45"] / "manifest_test.json", prefix="eval/s45/")  # the other file only
    with pytest.raises(RuntimeError, match="differ"):
        g["verify_manifest"](g["S45"] / "manifest_test.json")


def test_install_cell_has_the_pygod_route():
    cell = [c for c in code_cells() if "pip install -q -e" in c][0]
    tree = ast.parse(runnable(cell))
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("pyg_wheel_page", "pyg_wheels_missing")]
    assert len(defs) == 2
    g = {}
    mod = ast.fix_missing_locations(ast.Module(body=[ast.Import(names=[ast.alias(name="re")])] + defs, type_ignores=[]))
    exec(compile(mod, "50_eval install cell", "exec"), g)
    page = g["pyg_wheel_page"]
    assert page("2.11.0+cu128", "12.8") == "https://data.pyg.org/whl/torch-2.11.0+cu128.html"
    assert page("2.11.1", "12.8") == "https://data.pyg.org/whl/torch-2.11.0+cu128.html"  # wheels per minor version
    assert page("2.11.0", None) == "https://data.pyg.org/whl/torch-2.11.0+cpu.html"
    html = ('<a href="torch-2.11.0%2Bcu128/torch_scatter-2.1.2%2Bpt211cu128-cp312-cp312-linux_x86_64.whl">a</a>'
            '<a href="torch-2.11.0%2Bcu128/torch_sparse-0.6.18%2Bpt211cu128-cp312-cp312-linux_x86_64.whl">b</a>')
    missing = g["pyg_wheels_missing"]
    assert missing(html, "cp312") == []
    assert missing(html, "cp313") == ["torch_scatter==2.1.2", "torch_sparse==0.6.18"]
    assert missing(html.split("</a>")[0], "cp312") == ["torch_sparse==0.6.18"]
    block = cell[cell.index('if os.environ.get("CITECURV_PYGOD")'):]
    for pin in ('pygod==1.1.0 torch_geometric==2.6.1', "--no-deps torch_scatter==2.1.2 torch_sparse==0.6.18 -f {PYG_PAGE}",
                'not os.environ.get("CITECURV_GPU_STEP")', 'got["pygod"] == "1.1.0"', 'got["torch_geometric"] == "2.6.1"',
                'got["torch_scatter"].split("+")[0] == "2.1.2"', 'got["torch_sparse"].split("+")[0] == "0.6.18"'):
        assert pin in block, pin
    first_pip = block.index("!pip install")
    assert block.count("raise RuntimeError", 0, first_pip) >= 2  # page missing, wheel missing: stop before installing


def test_d0_must_pass_names_are_tests_of_this_suite():
    src = d_cells()["D0"][1]
    lists = [n.value for n in ast.walk(_tree(src)) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "MUST_PASS" for t in n.targets)]
    names = ast.literal_eval(lists[0])
    root = NB.parents[1]
    for nodeid in names:
        f, _, fn = nodeid.partition("::")
        assert re.search(rf"^def {re.escape(fn)}\(", (root / f).read_text(encoding="utf-8"), re.M), nodeid
    assert sum(n.startswith("tests/test_child.py::test_child_runner") or n.endswith(
        ("test_child_sets_oom_score_adj", "test_release_kills_a_live_child", "test_run_orc_job_keeps_its_phase_limits"))
        for n in names) == 7  # every Task 2 process test
    for need in ("tests/test_run_s44.py::test_saved_booster_scores_like_a_fresh_fit",
                 "tests/test_run_s44.py::test_child_entry_point_with_pygod",
                 "tests/test_ablation.py::test_run_matrix_on_fixture_writes_runs_and_tables",
                 "tests/test_inject_cells.py::test_full_learned_calibrates_like_the_base_run"):
        assert need in names, need
    assert "test_openalex.py" in src and "test_slice_query.py" in src  # the only failures C0 allowed


def test_d30_stops_on_stop_reasons_before_writing_the_streams():
    src = d_cells()["D3.0"][1]
    tree = _tree(src)
    names = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and _callee(n.value) == "stop_reasons" for t in n.targets if isinstance(t, ast.Name)}
    assert names
    stops = [n for n in ast.walk(tree) if isinstance(n, ast.If)
             and any(isinstance(x, ast.Name) and x.id in names for x in ast.walk(n.test))
             and any(isinstance(x, ast.Raise) for x in ast.walk(n))]
    assert stops, "no stop on a stop reason"
    writes = [c.lineno for name in ("inject_dyglib_dataset", "save_capped", "curvgad_input") for c in _calls(tree, name)]
    assert writes and max(s.lineno for s in stops) < min(writes)
    report = [c.lineno for c in _calls(tree, "report_checks")] + [c.lineno for c in _calls(tree, "put_json")
                                                                  if "checks.json" in ast.unparse(c.args[0])]
    assert len(report) == 2 and max(report) < min(s.lineno for s in stops)  # Maor gets the report first
    pg = _calls(tree, "plant_groups")
    assert len(pg) == 1 and {"node_ids", "exclude_ids", "context_max_id"} <= {k.arg for k in pg[0].keywords}
    assert "members_before" in ast.unparse(next(k.value for k in pg[0].keywords if k.arg == "exclude_ids"))
    pc = _calls(tree, "planted_checks")
    assert len(pc) == 1 and {"context", "coupling", "cited_dates", "cutoff"} <= {k.arg for k in pc[0].keywords}
    assert _calls(tree, "save_planted") and _calls(tree, "capped_label_blind") and _calls(tree, "write_manifest")
    assert "**INFER_KW" in ast.unparse(_calls(tree, "inject_dyglib_dataset")[0])


def test_d3_l4_writes_done_json_and_checks_it_before_rescoring():
    src = d_cells()["D3 L4"][1]
    tree = _tree(src)
    rescore = [c for c in _calls(tree, "infer_tgn") if len(c.args) > 1 and isinstance(c.args[1], ast.Call)
               and _callee(c.args[1]) == "data_inj"]
    assert len(rescore) == 1 and "**INFER_KW" in ast.unparse(rescore[0])
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and any(c is rescore[0] for c in ast.walk(n)))
    reads = [c for c in _calls(loop, "done_matches")]
    writes = [c for c in _calls(loop, "put_json") if "done.json" in ast.unparse(c.args[0])]
    assert reads and writes and max(c.lineno for c in reads) < rescore[0].lineno < min(c.lineno for c in writes)
    # after r = 0, before r = 1 starts: the pre-cutoff p_link check against the stored seed-0 scores; it stops on a
    # drift above the tolerance, and done.json of r = 0 is written only after it
    first = [n for n in ast.walk(loop) if isinstance(n, ast.If) and ast.unparse(n.test).replace(" ", "") == "r==0"]
    assert first and "p_link" in ast.unparse(first[0]) and any(isinstance(x, ast.Raise) for x in ast.walk(first[0]))
    assert rescore[0].lineno < first[0].lineno < min(c.lineno for c in writes)
    assert 'meta["batch_size"] == INFER_KW["batch_size"]' in src and 'planted_sha256' in src
    assert "save_embeddings=True" in src and "10 * CROSS[" in src  # another stack: the original re-scored first
    assert _calls(tree, "verify_manifest") and "gpu_stack.json" in src


def _model_calls_after_vmrss(stmts, names, found):
    """Every statement calling one of `names` has a vmrss_check call in an earlier statement of its own block."""
    for i, s in enumerate(stmts):
        if isinstance(s, ast.FunctionDef):
            continue
        if isinstance(s, (ast.For, ast.While, ast.If, ast.With, ast.Try)):
            for field in ("body", "orelse", "finalbody"):
                _model_calls_after_vmrss(getattr(s, field, None) or [], names, found)
            for h in getattr(s, "handlers", []):
                _model_calls_after_vmrss(h.body, names, found)
            continue
        hits = [c for c in ast.walk(s) if isinstance(c, ast.Call) and _callee(c) in names]
        if hits:
            assert any(_calls(b, "vmrss_check") for b in stmts[:i]), ast.unparse(s)[:100]
            found += hits


def test_model_cells_and_rescores_check_vmrss_first():
    cells = d_cells()
    for step, names in (("D3 CPU", ("run_base_cells", "run_injected_cells")), ("D3 L4", ("infer_tgn",))):
        tree = _tree(cells[step][1])
        found = []
        _model_calls_after_vmrss(tree.body, names, found)
        every = [c for n in names for c in _calls(tree, n)]
        assert every and len(found) == len(every), step
    # one model cell per call, so the check runs before each of them
    for c in [c for n in ("run_base_cells", "run_injected_cells") for c in _calls(_tree(cells["D3 CPU"][1]), n)]:
        cells_kw = next(k.value for k in c.keywords if k.arg == "cells")
        assert ast.unparse(cells_kw) == "(c,)"


D3_CPU_ORDER = ("verify_manifest(", "load_inputs()", "coupling()", "orig = tgn_inputs(0)", "run_base_cells(",
                "load_planted(", "load_injected_tgn(", "injected_tgn_outputs(", "orig = None", "reference_overlap(",
                "run_injected_cells(", "injected_calibration(", "counting_controls(", "tier_scores(", "free_inputs()",
                "run_pygod(", "cartel_delta(")


def test_d3_cpu_follows_the_eight_step_order():
    """Part 2: (1) shas and host, (2) inputs and the natural coupling, (3) base cells with seed 0's original set kept,
    (4) the injected set loaded only then, the original freed right after injected_tgn_outputs, (5) the injected
    coupling, cells and calibration, (6) controls and tier scores, (7) the frames freed before the PyGOD children,
    (8) one cartel_delta timed."""
    src = d_cells()["D3 CPU"][1]
    at = [src.index(m) for m in D3_CPU_ORDER]
    assert at == sorted(at), sorted(zip(at, D3_CPU_ORDER))
    tree = _tree(src)
    ts = _calls(tree, "tier_scores")
    assert len(ts) == 1 and "xgboost.json" in ast.unparse(next(k.value for k in ts[0].keywords if k.arg == "booster"))
    assert "for r in RS:" in src and "RS = [0]" in src
    gates = [c for c in _calls(tree, "write_run") if "gates_inj" in ast.unparse(c.args[0])]
    assert gates and "injected_calibration" in src and "tgn_drift" in src and "capped_label_blind" in src


def test_d4_runs_the_report_child_then_the_tables():
    src = d_cells()["D4"][1]
    tree = _tree(src)
    kids = [c for c in _calls(tree, "run_child") if c.args and isinstance(c.args[0], ast.Constant)
            and c.args[0].value == "citecurv.eval.report_s45"]
    assert kids and not re.search(r"^\s*!.*report_s45", src, re.M)
    mains = [c for c in _calls(tree, "main") if isinstance(c.func, ast.Attribute)
             and isinstance(c.func.value, ast.Name) and c.func.value.id == "A"]
    assert len(mains) == 1 and isinstance(mains[0].args[0], ast.List)
    items = [ast.unparse(e) for e in mains[0].args[0].elts]
    i, o = items.index("'--tables'"), items.index("'--out'")
    assert items[i + 1:o] == ["str(MATRIX_ROOT)", "str(S44)", "str(S45)"]
    assert items[o + 1] == "str(W(S45 / 'tables'))" and "'--banner'" in items
    assert max(k.lineno for k in kids) < mains[0].lineno
    assert src.index("free_inputs()") < src.index("run_child(")  # the kernel frees its frames before the children
    for pair in ('["full", "no_curvature"]', '["full", "dst_age"]', '["full", "coupling_share"]', '["full", "xgboost"]'):
        assert pair in src, pair
    assert _calls(tree, "curvgad_records") and _calls(tree, "curvgad_not_run_record")
    assert src.index("curvgad_records(") < src.index("run_child(")


def test_d1_writes_the_booster_and_features_and_the_real_capped_subset():
    src = d_cells()["D1"][1]
    tree = _tree(src)
    ts = _calls(tree, "tier_scores")
    kws = {k.arg: ast.unparse(k.value) for k in ts[0].keywords}
    assert "tier1_features.parquet" in kws["features_path"] and "xgboost.json" in kws["booster_path"]
    for name in ("capped_subset", "capped_label_blind", "save_capped", "curvgad_input", "cola_route", "gadnr_route",
                 "evaluate_baseline", "baseline_record", "run_child", "write_manifest"):
        assert _calls(tree, name), name
    assert src.index("free_inputs()") < src.index("run_pygod(")  # the kernel frees its frames before PyGOD
    assert "report_s45" in src and 'track="real"' in src


# ----------------------------------------------------------------------------- final review fixes (2026-11-30)


class _Shell:
    """Stand-in for IPython's shell: records the custom exception handler and the tracebacks it shows."""

    def __init__(self):
        self.exc, self.handler, self.shown = None, None, []

    def set_custom_exc(self, exc_tuple, handler):
        self.exc, self.handler = exc_tuple, handler

    def showtraceback(self, exc_tuple=None, tb_offset=None):
        self.shown.append(exc_tuple[0].__name__)


def test_step_cells_release_the_runtime_on_any_error(tmp_path):
    # broken (final review I1): a bare assert, a library error or a manifest STOP in a step cell leaves a paid
    # runtime (an L4 at about 1.94 units an hour) running until MAX_HOURS
    cells = d_cells()
    for step in D_MAX_HOURS:
        lines = [x.strip() for x in cells[step][1].splitlines()]
        w = next(i for i, x in enumerate(lines) if x.startswith("watchdog = start_watchdog(MAX_HOURS"))
        assert lines[w + 1] == f'release_on_error("{step}")', f"{step}: {lines[w + 1]!r}"
    shell, released = _Shell(), []
    g = _helpers(tmp_path, get_ipython=lambda: shell, release=released.append)
    g["release_on_error"]("D3 L4")
    assert shell.exc == (Exception,)  # an operator's KeyboardInterrupt keeps the runtime
    shell.handler(shell, ValueError, ValueError("no such column"), None)
    assert shell.shown == ["ValueError"] and len(released) == 1 and "D3 L4" in released[0]
    shell.handler(shell, KeyError, KeyError("again"), None)
    assert len(released) == 1  # released once
    shell2, released2 = _Shell(), []
    g2 = _helpers(tmp_path, get_ipython=lambda: shell2, release=released2.append)
    g2["release_on_error"]("D1")
    with pytest.raises(RuntimeError, match="STOP"):
        g2["stop"]("a manifest differs")
    shell2.handler(shell2, RuntimeError, RuntimeError("STOP: a manifest differs"), None)
    assert len(released2) == 1  # stop() released already; the handler does not release twice


def _raise_in_calibration():
    raise KeyError("scores.parquet has no column 'total'")


def _error_files(root):
    return sorted((root / "errors").glob("error_*.txt")) if (root / "errors").exists() else []


def test_step_error_is_written_to_drive_before_the_release(tmp_path):
    # broken (D3 CPU r = 0, 2026-12-03): the handler released the runtime while the Colab page was disconnected after
    # a laptop sleep, so the traceback was shown to nobody and was lost; it now goes to a file on Drive first
    shell, seen = _Shell(), []
    g = _helpers(tmp_path, get_ipython=lambda: shell,
                 release=lambda why: seen.append((why, _error_files(g["S45"]))))
    g["release_on_error"]("D3 CPU")
    try:
        _raise_in_calibration()
    except KeyError as e:
        shell.handler(shell, KeyError, e, e.__traceback__)
    assert len(seen) == 1 and "D3 CPU" in seen[0][0]
    files = seen[0][1]
    assert len(files) == 1, "the error file exists when release() is called"
    assert re.fullmatch(r"error_D3-CPU_\d{8}-\d{6}\.txt", files[0].name), files[0].name
    text = files[0].read_text(encoding="utf-8")
    assert "step: D3 CPU" in text and "time:" in text
    assert "Traceback" in text and "_raise_in_calibration" in text  # the full traceback, with its frames
    assert "KeyError" in text and "has no column 'total'" in text
    shell.handler(shell, KeyError, KeyError("again"), None)
    assert len(seen) == 1 and len(_error_files(g["S45"])) == 1  # one release, one file


def test_step_error_goes_under_its_own_track(tmp_path):
    for step, root in (("D0", "S44"), ("D1", "S44"), ("D1b", "S44"), ("D3.0", "S45"), ("D3 L4", "S45"), ("D4", "S45")):
        shell, released = _Shell(), []
        g = _helpers(tmp_path / step.replace(" ", "_"), get_ipython=lambda: shell, release=released.append)
        g["release_on_error"](step)
        shell.handler(shell, ValueError, ValueError("boom"), None)
        assert len(_error_files(g[root])) == 1, step
        assert len(released) == 1, step


def test_stop_writes_its_reason_to_drive_before_the_release(tmp_path):
    seen = []
    g = _helpers(tmp_path, get_ipython=lambda: _Shell(), release=lambda why: seen.append(_error_files(g["S45"])))
    g["release_on_error"]("D3 CPU")
    with pytest.raises(RuntimeError, match="STOP"):
        g["stop"]("inj0: an injected cell fitted other objects")
    assert len(seen) == 1 and len(seen[0]) == 1
    text = seen[0][0].read_text(encoding="utf-8")
    assert "step: D3 CPU" in text and "STOP: inj0: an injected cell fitted other objects" in text


def test_a_failed_error_write_still_releases(tmp_path):
    shell, released = _Shell(), []
    g = _helpers(tmp_path, get_ipython=lambda: shell, release=released.append)
    g["S45"].parent.mkdir(parents=True, exist_ok=True)
    g["S45"].write_text("a file where the folder should be")  # the error file cannot be written
    g["release_on_error"]("D3 CPU")
    shell.handler(shell, ValueError, ValueError("boom"), None)
    assert len(released) == 1


def test_helper_stops_release_the_runtime(tmp_path):
    # broken (final review I1): vmrss_check, verify_manifest and drive_budget_check raised without the release
    class Mem:
        @staticmethod
        def rss_gb():
            return 40.0

    class Usage:
        free, total = 10e9, 100e9

    class FakeShutil:
        @staticmethod
        def disk_usage(path):
            return Usage

    released = []
    g = _helpers(tmp_path, MemLog=Mem, release=released.append)
    with pytest.raises(RuntimeError, match="STOP"):
        g["vmrss_check"](30.0, "a cell")
    assert len(released) == 1
    a = g["put_text"](g["S45"] / "inj0" / "a.txt", "one")
    g["write_manifest"](g["S45"] / "manifest_t.json", [a], step="t")
    a.write_text("changed")
    with pytest.raises(RuntimeError, match="STOP"):
        g["verify_manifest"](g["S45"] / "manifest_t.json")
    assert len(released) == 2
    g["shutil"] = FakeShutil
    (tmp_path / "drive").mkdir(exist_ok=True)
    with pytest.raises(RuntimeError, match="STOP"):
        g["drive_budget_check"]("D3 L4")
    assert len(released) == 3


def test_stage_done_reuses_only_unchanged_parts(tmp_path):
    # broken (final review I4): a step stopped by its watchdog repeats every finished part from zero
    g = _helpers(tmp_path, release=lambda why: None)
    a = g["put_text"](g["S44"] / "a.txt", "one")
    b = g["put_text"](g["S44"] / "b.txt", "two")
    stage = g["S44"] / "stage_test.json"
    assert g["stage_done"](stage) is None  # nothing finished yet
    g["write_manifest"](stage, [a, b], step="test")
    assert set(g["stage_done"](stage)["files"]) == {"eval/s44/a.txt", "eval/s44/b.txt"}
    b.write_text("changed")
    assert g["stage_done"](stage) is None  # a changed file: the part is made again, no STOP
    b.unlink()
    assert g["stage_done"](stage) is None


def test_d1_reuses_finished_parts_and_writes_its_manifest_before_the_report_child():
    # broken (final review I4): D1 wrote manifest_D1.json last, after the report child, so a watchdog release there
    # repeated the whole step and left D1b, D3 CPU and D4 nothing to verify
    src = d_cells()["D1"][1]
    assert src.count("stage_done(") >= 2 and "B.load_capped(" in src
    assert src.index("tier_scores(") > src.index("stage_done(")
    assert src.index('write_manifest(S44 / "manifest_D1.json"') < src.index('run_child("citecurv.eval.report_s45"')


def test_report_children_beat_and_are_judged_stale():
    # broken (final review I2): the report child ran with stale_s=None and without child_setup
    cells = d_cells()
    for step in ("D1", "D4"):
        src = cells[step][1]
        call = src[src.index('run_child("citecurv.eval.report_s45"'):]
        call = call[:call.index(")\n")]
        assert "stale_s=None" not in call and "stale_s=" in call, step
        assert '["heartbeat"] = str(W(LOCAL' in src, step


def test_d4_turns_a_bad_curvgad_file_into_a_failed_record():
    # broken (final review I5): one CurvGAD file that cannot be mapped stopped D4 before either report child
    tree = _tree(d_cells()["D4"][1])
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "curvgad_track")
    tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)]
    assert tries and any("curvgad_records" in ast.unparse(t.body[0]) for t in tries)
    assert any("curvgad_failed_record" in ast.unparse(h) for t in tries for h in t.handlers)


def _host_cell():
    """(index, source) of the helpers cell that defines host_fingerprint (cell 3)."""
    found = [(i, src) for i, src in indexed_code_cells() if re.search(r"^def host_fingerprint\(", src, re.M)]
    assert len(found) == 1, [i for i, _ in found]
    return found[0]


def _host_fingerprint_fn(monkeypatch, runtime_text):
    """host_fingerprint() of cell 3, with its module-level names, run against a stand-in numpy whose
    show_runtime() prints runtime_text[0] (a test changes it between calls, as a library loaded mid-run does)."""
    import sys
    import types

    _, src = _host_cell()
    tree = _tree(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "host_fingerprint")
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    def names(n):
        return {t.id for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}

    keep = [n for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and names(n) & used]
    fake = types.ModuleType("numpy")
    fake.__version__ = "2.0.2"
    fake.show_runtime = lambda: print(runtime_text[0])
    monkeypatch.setitem(sys.modules, "numpy", fake)
    import io

    g = {"os": os, "open": lambda *a, **k: io.StringIO("model name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n")}
    exec(compile(ast.Module(body=keep + [fn], type_ignores=[]), "50_eval cell 3", "exec"), g)
    return g["host_fingerprint"]


def test_host_fingerprint_is_one_per_session(monkeypatch):
    # broken (D3 CPU r = 0 twice on 2026-12-03): np.show_runtime() lists the thread-pool libraries loaded so far, so
    # a fingerprint taken again after the first model cell differs; run_base_cells named the base folder after each
    # cell's tags["host"], so full_0 went to one host_ folder and the other four base cells to another, and the
    # calibration gate (BASE_DIR, fixed once) found no base no_curvature_0
    from citecurv.eval.inject_run import host_key

    runtime_text = ["SIMD AVX2 | openblas 0.3.27 pthreads"]
    fp = _host_fingerprint_fn(monkeypatch, runtime_text)
    first = fp()
    runtime_text[0] += " | libgomp 1.0 openmp (loaded by the first model cell)"
    later = fp()
    assert later == first and host_key(later) == host_key(first)
    later["cpu"] = "changed by a caller"
    assert fp() == first  # a caller cannot change the session's fingerprint


def test_host_fingerprint_is_taken_in_cell_3_before_any_model_library():
    # the session's one fingerprint is taken where cell 3 runs (after the BLAS pin and the install, before any model
    # cell imports torch, xgboost or PyGOD), so a later session on the same machine type gets the same base folder
    i, src = _host_cell()
    tree = _tree(src)
    top_calls = [n for n in tree.body if isinstance(n, (ast.Expr, ast.Assign)) and isinstance(n.value, ast.Call)
                 and _callee(n.value) == "host_fingerprint"]
    assert top_calls, "cell 3 never calls host_fingerprint() at its top level"
    for j, other in indexed_code_cells():
        if j != i:
            assert "show_runtime" not in other, f"cell {j} reads np.show_runtime() itself"


# ----------------------------------------------------------------------------- C0 idea 1 (Maor, 2026-12-14)
# The cheap checks before idea 1 (research-improvements.md, section C0) run in one cell after D4. They read eval/s45/
# and write only under their own root, eval/c0_idea1/ (C0_ROOT), so a later D4 table run (which reads every
# runs/*/metrics.json under eval/s45/) never picks their records up.

C0_MARK = "# C0 idea 1. "


def c0_cell():
    found = [(i, s) for i, s in indexed_code_cells() if s.startswith(C0_MARK)]
    assert len(found) == 1, f"{len(found)} C0 idea 1 cells"
    return found[0]


def test_c0_cell_comes_after_d4_and_guards_its_run():
    # broken: work before the watchdog or the error release (a failed paid runtime left running), the paid parts
    # before the cheap ones (a stop in the no_temporal cells would lose C0-b and C0-d), or no release at the end
    i, src = c0_cell()
    assert i > d_cells()["D4"][0]
    ast.parse(runnable(src), filename="50_eval C0 idea 1")
    assert re.search(r"^MAX_HOURS = 6$", src, re.M)
    lines = [x.strip() for x in src.splitlines()]
    w = next(k for k, x in enumerate(lines) if x.startswith("watchdog = start_watchdog(MAX_HOURS"))
    assert lines[w + 1] == 'release_on_error("C0 idea 1")'
    heavy = ("verify_manifest(", "load_inputs(", "run_c0(", "run_source_check(", "run_base_cells(",
             "run_injected_cells(")
    assert src.index("start_watchdog(MAX_HOURS") < min(src.index(h) for h in heavy)
    order = [src.index("verify_manifest("), src.index("run_c0("), src.index("run_source_check("),
             src.index("load_inputs("), src.index("run_base_cells("), src.index("run_injected_cells("),
             src.rindex("run_c0(")]
    assert order == sorted(order), order
    code = [x for x in lines if x and not x.startswith("#")]
    assert code[-1].startswith("release("), code[-1]
    assert "stop(" in src and "same_scored_rows(" in src and "injected_calibration(" in src


def test_c0_cell_writes_only_under_its_own_root():
    # broken: a C0 record, frame or table written into eval/s45/ (D4's tables would then read it) or eval/matrix/
    i, src = c0_cell()
    tree = _tree(src)
    targets = _scoped_writes(tree)
    assert targets
    for what, expr, derived in targets:
        assert _rooted(expr, derived), f"C0: {what} writes to {ast.unparse(expr)!r} without W(...)"
    exprs = [e for _, e, _ in targets] + [c.args[0] for g in GUARDED + ("W",) for c in _calls(tree, g) if c.args]
    exprs += [c.args[1] for c in _calls(tree, "write_c0_tables") if len(c.args) > 1]
    for e in exprs:
        s = ast.unparse(e)
        assert "C0_ROOT" in s and not re.search(r"S45|S44|inj_dir|MATRIX|KEEP_ROOT|matrix", s), f"C0 writes {s}"


def test_write_root_guard_takes_the_c0_root(tmp_path):
    g = _helpers(tmp_path)
    W, E = g["W"], tmp_path / "drive" / "eval"
    assert g["C0_ROOT"] == E / "c0_idea1"
    for p in (E / "c0_idea1" / "inj0" / "runs" / "no_temporal_0", E / "c0_idea1" / "tables" / "x.csv"):
        assert Path(W(p)) == Path(os.path.normpath(p))
    for p in (E / "c0_idea1x" / "a.json", E / "c0_idea1" / ".." / "matrix" / "b.json"):
        with pytest.raises(RuntimeError):
            W(p)


def test_c0_error_goes_under_the_c0_root(tmp_path):
    # broken: a C0 error file written under eval/s45/errors/ (C0 writes nothing under eval/s45/)
    shell, released = _Shell(), []
    g = _helpers(tmp_path, get_ipython=lambda: shell, release=released.append)
    g["release_on_error"]("C0 idea 1")
    shell.handler(shell, ValueError, ValueError("boom"), None)
    assert len(_error_files(g["C0_ROOT"])) == 1 and not _error_files(g["S45"]) and len(released) == 1


def test_c0_cell_limits_the_source_check_and_stops_at_the_first_failed_gate():
    # broken (review 2026-12-14): C0-d with no time limit ahead of the paid cells (a silent service then uses up
    # MAX_HOURS), or the no_temporal gates read only after all three realisations were paid for
    i, src = c0_cell()
    tree = _tree(src)
    sc = _calls(tree, "run_source_check")
    assert len(sc) == 1
    kw = {k.arg: k.value for k in sc[0].keywords}
    assert isinstance(kw["max_seconds"], ast.Constant) and 0 < kw["max_seconds"].value <= 2400
    assert {"max_fail", "positive_pool", "rwdb_dois"} <= set(kw)
    assert "rows_for_parquet(" in src
    loop = next(n for n in tree.body if isinstance(n, ast.For) and _calls(n, "run_injected_cells"))
    stops = sorted(c.lineno for c in _calls(loop, "stop"))
    run_line = _calls(loop, "run_injected_cells")[0].lineno
    assert len(stops) >= 2 and stops[0] < run_line < stops[-1]  # the coupling gate before the cell, the rest after


# ----------------------------------------------------------------------------- the combined learner (idea 1, Task 7)
# Plan docs/superpowers/plans/2026-12-15-idea1-combined-learner.md, Task 7: the cells K0 to K3b, the stage S cells S1,
# S2f and S2, and the later-stage cells U0, X1, X2, X3, after one helpers cell that narrows the write guard to each
# step. tests/test_learner_cells_dry_run.py runs their text on a fake Drive; the tests here read their shape.

L_ORDER = ("L helpers", "K0", "K1", "K2", "K3a", "K3r", "K3f", "K3b", "S1", "S2f", "S2", "U0", "X1", "X2", "X3")
L_MARK = re.compile(r"# (L helpers|K0|K1|K2|K3a|K3r|K3f|K3b|S1|S2f|S2|U0|X1|X2|X3)\. ")
L_FAMILY = {"K0": "K", "K1": "K", "K2": "K", "K3a": "K", "K3r": "K", "K3f": "K", "K3b": "K", "S1": "S", "S2f": "S",
            "S2": "S", "U0": "U", "X1": "X", "X2": "X", "X3": "X"}
L_PHASE = {"K3a": "rehearsal", "K3r": "rehearsal", "K3f": "freeze", "K3b": "final", "S2f": "fit_seed", "S2": "final",
           "X3": "final"}
L_AFTER_FREEZE = ("K3b", "S1", "S2f", "S2", "U0", "X1", "X2", "X3")
L_GUARDED = GUARDED + ("save_learner_table",)
L_WRITING = L_GUARDED + ("rescore_streams", "gpu_stack", "cross_host_check")  # L helpers that write through W
L_READ_ONLY = re.compile(r"\bS45\b|\bS44\b|C0_ROOT|MATRIX|\bmatrix\b|READ_ONLY|\binj_dir\(|\bdata_inj\(|"
                         r"\binfer_inj\(|BASE_ROOT|TGN_INFER_0|TGN_RUN\b")


def l_cells() -> dict:
    """{step: (notebook cell index, source)} of the learner's code cells, in notebook order."""
    found = {}
    for i, src in indexed_code_cells():
        m = L_MARK.match(src)
        if m:
            assert m.group(1) not in found, f"two cells for {m.group(1)}"
            found[m.group(1)] = (i, src)
    return found


def l_helpers(tmp_path, **extra):
    """The D helpers cell and the L helpers cell executed with the stand-ins of _helpers."""
    g = _helpers(tmp_path, REPO_DIR=str(tmp_path / "repo"), CUTOFF=19446, **extra)
    exec(compile(runnable(l_cells()["L helpers"][1]), "50_eval L helpers", "exec"), g)
    return g


def test_learner_cells_follow_c0_in_plan_order():
    cells = l_cells()
    assert tuple(cells) == L_ORDER
    idx = [cells[s][0] for s in L_ORDER]
    assert idx == sorted(idx) and idx[0] > c0_cell()[0]
    for step, (_, src) in cells.items():
        ast.parse(runnable(src), filename=f"50_eval {step}")
    assert "T0" not in cells  # stage T's cell comes with its own addendum (section 12b)


def test_learner_step_cells_guard_their_run():
    # broken: work before the watchdog or the error release (a failed paid runtime left running), a step without its
    # write scope, or a step that does not end with the runtime release
    cells = l_cells()
    heavy = ("load_inputs(", "run_learner(", "plant_groups(", "infer_tgn(", "rescore_streams(", "run_base_cells(",
             "run_injected_cells(", "verify_manifest(", "subprocess.run(", "stream_table(", "budget_check(",
             "cross_host_check(", "check_freeze(")
    for step, family in L_FAMILY.items():
        src = cells[step][1]
        assert re.search(r"^MAX_HOURS = ", src, re.M), f"{step}: no MAX_HOURS"
        lines = [x.strip() for x in src.splitlines()]
        w = next(k for k, x in enumerate(lines) if x.startswith("watchdog = start_watchdog(MAX_HOURS"))
        assert lines[w + 1] == f'release_on_error("{step}")', f"{step}: {lines[w + 1]!r}"
        scope = src.index("learner_scope(")
        assert scope < src.index("start_watchdog(MAX_HOURS")
        assert re.match(rf'learner_scope\("{step}", family="{family}"', src[scope:]), f"{step}: {src[scope:scope + 60]}"
        first = min((src.index(h) for h in heavy if h in src), default=len(src))
        assert src.index("start_watchdog(MAX_HOURS") < first, f"{step}: work starts before the watchdog"
        code = [x for x in lines if x and not x.startswith("#")]
        assert code[-1].startswith("release("), f"{step} ends with {code[-1]!r}"
    for node in _tree(cells["L helpers"][1]).body:  # the helper cell defines; it starts and writes nothing
        assert isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign)), ast.unparse(node)[:80]


def test_learner_cells_write_only_through_the_guard():
    """Every path a learner cell writes is built on W(...) (the helper cell's scoped guard) or goes through a helper
    that applies W itself, and no write names eval/s44, eval/s45, eval/c0_idea1, eval/matrix or the stored TGN
    folders."""
    cells = l_cells()
    for step, (_, src) in cells.items():
        tree = _tree(src)
        targets = _scoped_writes(tree)
        for what, expr, derived in targets:
            assert _rooted(expr, derived), f"{step}: {what} writes to {ast.unparse(expr)!r} without W(...)"
            assert not L_READ_ONLY.search(ast.unparse(expr)), f"{step}: {what} writes {ast.unparse(expr)!r}"
        for g in L_GUARDED + ("W",):
            at = 1 if g == "save_learner_table" else 0  # the argument that names the written path
            for call in _calls(tree, g):
                if len(call.args) > at:
                    assert not L_READ_ONLY.search(ast.unparse(call.args[at])), f"{step}: {ast.unparse(call)}"
        if step != "L helpers":
            assert targets or any(_calls(tree, g) for g in L_WRITING), f"{step} writes nothing?"
    defs = {f.name: f for f in _tree(cells["L helpers"][1]).body if isinstance(f, ast.FunctionDef)}
    first = defs["save_learner_table"].args.args[1].arg
    assert any(isinstance(c.func, ast.Name) and c.func.id == "W" and ast.unparse(c.args[0]) == first
               for c in ast.walk(defs["save_learner_table"]) if isinstance(c, ast.Call) and c.args)


def test_learner_write_guard(tmp_path):
    # broken: a K cell writing a stage folder or a stored realisation's TGN folder, an S cell writing seed 0's files,
    # a U or X cell writing outside its root, or any cell writing the stored roots
    g = l_helpers(tmp_path)
    W, D, L, E = g["W"], tmp_path / "drive", tmp_path / "local", tmp_path / "drive" / "eval"
    LE = E / "learner"
    with pytest.raises(RuntimeError, match="no learner step scope"):
        W(LE / "x.json")
    cases = [
        ("K1", "K", {"realisations": [10, 11, 12, 13]},
            [LE / "inj10" / "truth.parquet", LE / "base" / "host_0a1b2c3d" / "runs" / "full_0", LE / "freeze.json",
             LE / "seed_1" / "base" / "host_0a1b2c3d" / "runs", D / "tgn" / "data_inj13" / "a.csv",
             D / "tgn" / "infer" / "TGN_full_seed0_inj10" / "done.json", L / "x.json"],
            [E / "s45" / "inj0" / "a", E / "s44" / "b", E / "c0_idea1" / "c", E / "matrix" / "real_orcdir" / "d",
             LE / "u" / "inj3" / "e", LE / "t" / "f", LE / "seed_1" / "inj10" / "g", D / "tgn" / "data_inj0" / "h",
             D / "tgn" / "infer" / "TGN_full_seed0_inj0" / "i", D / "tgn" / "infer" / "TGN_full_seed0" / "j",
             D / "tgn" / "infer" / "TGN_full_seed1_inj10" / "k", D / "tgn" / "data" / "l", D / "events.parquet",
             LE / ".." / "s45" / "m", D / "tgn" / "data_inj14" / "n"]),
        ("S2f", "S", {"k": 1, "realisations": [10, 11, 12, 0, 1, 2]},
            [LE / "seed_1" / "inj10" / "table_val.parquet", LE / "seed_1" / "base" / "host_x" / "runs",
             LE / "base" / "host_x" / "runs", D / "tgn" / "infer" / "TGN_full_seed1_inj0" / "done.json"],
            [LE / "inj10" / "table_val.parquet", LE / "seed_2" / "inj10" / "a", LE / "freeze.json",
             D / "tgn" / "infer" / "TGN_full_seed0_inj0" / "b", D / "tgn" / "data_inj0" / "c",
             D / "tgn" / "infer" / "TGN_full_seed1" / "d", E / "s45" / "e"]),
        ("U0", "U", {"root": LE / "u", "realisations": [3, 4, 5]},
            [LE / "u" / "inj3" / "truth.parquet", LE / "u" / "manifest_U0.json", D / "tgn" / "data_inj5" / "a",
             D / "tgn" / "infer" / "TGN_full_seed0_inj4" / "done.json", LE / "base" / "host_x" / "runs"],
            [LE / "inj10" / "a", LE / "t" / "b", LE / "freeze.json", D / "tgn" / "data_inj0" / "c",
             D / "tgn" / "data_inj10" / "d", E / "s45" / "manifest_D3.0.json"]),
    ]
    for step, family, kw, ok, bad in cases:
        g["learner_scope"](step, family=family, **kw)
        for p in ok:
            assert Path(W(p)) == Path(os.path.normpath(p)), (step, p)
        for p in bad:
            with pytest.raises(RuntimeError):
                W(p)
                pytest.fail(f"{step} may write {p}")
    with pytest.raises(ValueError):
        g["learner_scope"]("X1", family="X", root=E / "s45", realisations=[3])
    with pytest.raises(ValueError):
        g["learner_scope"]("S1", family="S", k=0, realisations=[0])


def test_learner_errors_go_under_the_step_root(tmp_path):
    # broken: a learner step's error file sent to eval/s45/errors/ (refused by the guard, so it would be lost)
    shell, released = _Shell(), []
    g = l_helpers(tmp_path, get_ipython=lambda: shell, release=released.append)
    LE = tmp_path / "drive" / "eval" / "learner"
    for step, family, kw, root in (("K3a", "K", {"realisations": [10]}, LE), ("S2", "S", {"k": 2}, LE / "seed_2"),
                                   ("X3", "X", {"root": LE / "u"}, LE / "u")):
        g["learner_scope"](step, family=family, **kw)
        g["_STEP"]["released"] = False
        g["release_on_error"](step)
        shell.handler(shell, ValueError, ValueError("boom"), None)
        assert len(_error_files(root)) == 1, step
    assert not _error_files(g["S45"]) and len(released) == 3


def test_learner_cells_call_their_phases_and_checks():
    # broken: a phase run by the wrong cell, K3r paying for a pipeline cell, a cell after the freeze that does not
    # check the pinned hashes first, or a cell that runs a pipeline cell without the cross-host check
    cells = l_cells()
    for step, phase in L_PHASE.items():
        assert f'"phase": "{phase}"' in cells[step][1], step
    for step in ("K0", "K1", "K2", "S1", "U0", "X1", "X2"):
        assert "run_learner(" not in cells[step][1], step
    assert "run_base_cells(" not in cells["K3r"][1] and "run_injected_cells(" not in cells["K3r"][1]
    for step in L_AFTER_FREEZE:
        src = cells[step][1]
        assert "check_freeze(" in src, step
    for step in ("K3a", "S2f", "S2", "X2"):
        src = cells[step][1]
        assert "cross_host_check(" in src, step
        runs = [src.index(c) for c in ("run_base_cells(", "run_injected_cells(") if c in src]
        assert runs and src.index("cross_host_check(") < max(runs), step
    assert '"stage": "S"' in cells["S2"][1] and '"stage": STAGE' in cells["X3"][1]
    assert "write_stage_t_freeze" not in "".join(s for _, s in cells.values())  # T0's, through its addendum


def test_u0_starts_its_exclusions_from_every_earlier_stream():
    # broken (re-check ruling R19): U0 starting from an empty exclusion set, as D3.0 did, could reuse a member of
    # inj0 to 2 or of a learning stream
    src = l_cells()["U0"][1]
    assert not re.search(r"^\s*members_before = set\(\)\s*$", src, re.M)
    assert "REALISATIONS = [3, 4, 5]" in src and "members.parquet" in src
    assert "capped_subset(" not in src and "save_capped(" not in src


def test_learner_cells_carry_the_review_fixes():
    # broken (final review, Fable 5.2, 2026-12-21): K0 not showing whether the installed tree is clean (B2); K3a or
    # K3r rewriting a learning table after the opening (B4); no cell route for the flagged second freeze (C5); S2
    # without the cross-host tolerance its seed-k table check needs (L2); K3b's cosine compared with itself (L3)
    cells = l_cells()
    assert "tree_clean(REPO_DIR)" in cells["K0"][1]
    for step in ("K3a", "K3r"):
        src = cells[step][1]
        assert '"opened.json"' in src and src.index('"opened.json"') < src.index("save_learner_table("), step
    k3f = cells["K3f"][1]
    assert re.search(r"^POST_HOC = False", k3f, re.M) and '"post_hoc": POST_HOC' in k3f
    assert '"component_tol": CROSS["tolerance"]' in cells["S2"][1]
    assert "embedding_cosine(" in cells["K3b"][1] and "cosine_recomputed" in cells["K3b"][1]
    # the tables step (C3): K3b joins the stored tables; K3b and X3 print every table for the copy to the repo
    assert '"stored_tables": str(OLD)' in cells["K3b"][1]
    for step in ("K3b", "X3"):
        assert "report_tables" in cells[step][1] and "show_file(" in cells[step][1], step
    # L3 in X3 too; B3: K3b's time limit counts the leave-one-stream-out pass; B6: K3f refuses when the installed
    # tree (what fit_inputs hashes) is not REPO_DIR (what the freeze checks for cleanliness)
    assert "embedding_cosine(" in cells["X3"][1] and "cosine_recomputed" in cells["X3"][1]
    assert "LOSO_S" in cells["K3b"][1] and "LOSO_S" in cells["K3b"][1].split("MAX_HOURS = round", 1)[0]
    assert "LD.installed_root()" in cells["K3f"][1]


def test_feature_tables_need_one_day_per_citing_work(tmp_path):
    # broken (review L4): citing_ref_count reads a citing work's rows of the whole stream, causal only while each
    # citing work cites on one day; a stream that breaks this must stop before a table is built
    import pandas as pd

    released = []
    g = l_helpers(tmp_path, release=released.append, get_ipython=lambda: _Shell())
    g["learner_scope"]("K3a", family="K")
    ok = pd.DataFrame({"event_id": [1, 2, 3], "src_id": ["a", "a", "b"], "dst_id": ["x", "y", "x"], "t": [5, 5, 7]})
    g["one_day_per_citing_work"](ok)
    with pytest.raises(RuntimeError, match="STOP: .*more than one day"):
        g["one_day_per_citing_work"](ok.assign(t=[5, 6, 7]))
    assert len(released) == 1
