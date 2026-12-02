"""CurvGAD input, masks and records (plan docs/superpowers/plans/2026-11-29-s44-s45-baselines-and-cartels.md, Task 9;
curvgad_notes.md sections 2 to 6; ledger rows G20, G23 as extended by G26).

CurvGAD runs in its own sealed environment (notebooks/55_curvgad.ipynb) and is never imported here. This module is
the citecurv side of the exchange, plain numpy and pandas:

- curvgad_input: the npz of curvgad_notes 4.1 for one capped subset (run_s44.capped_subset): the subset's own
  edge list (snapshot quota edges only, t <= t_snap; never pygod_tier.snapshot_graph, which would induce every
  snapshot edge between the selected nodes and, on an injection track, hand CurvGAD the planted edges among the
  sampled members), node features, paper-level node labels and the train / val / test masks of G26, taken from the
  subset's reserve split. Returns the class counts per mask; when a mask lacks a class (train positives under 20,
  a single-class train, val or test mask) it writes nothing and returns {"status": "not run", "reason", "counts"}.
- input_summary, mask_verdict: the same counts and rule read back from a written npz (the notebook prints them
  before any run).
- permuted_input, label_check: the leak check of the notebook. A run on a copy of the input whose test-only labels
  (test mask, outside train and val) are permuted must give node scores within the spread of a repeat run with the
  unpermuted labels.
- curvgad_configs, write_driver (DRIVER_SOURCE): the hyperparameters (configs baselines.curvgad plus the README
  example of notes section 5) and the per-run driver file the sealed python executes.
- curvgad_event_scores, curvgad_records, curvgad_not_run_record: node scores mapped to the subset's rows by the max
  rule (pygod_tier.edge_scores_from_nodes, as for PyGOD) and the records of the `capped` table (run_s44.capped_record),
  in the citecurv environment.

Labels and masks (G23, G26; notes 4.3 and R5). A node's label is 1 when the paper is in `paper_labels` (the paper-
level retraction label), else 0. The masks are the subset's: train and val hold exactly the reserve (80 / 20 per
class, seeded; reserve papers are training-period papers that are an endpoint of no val or test event, planted rows
included), test holds every other node, and on an injection track also every labelled reserve paper (CurvGAD's
internal test metric only; reserve papers are not scored rows). CurvGAD's classifier term fits on label[train_mask],
so no endpoint of a scored row can carry a fitted label. On an injection track the planted members must be given:
a member that carries a paper label raises (planted truth never reaches a fitted baseline; members are never
retraction-labelled papers by the member rule, so a hit means a wrong label set), and a member in the train or val
mask (possible only for a member without a planted event that passed the reserve's eligibility rule) makes the
subset "not run". Detectors receive node ids, edges, features, labels and masks only, never the subset's event_class,
event_group or weights.

The leak check (notebook). Test-only labels are the only labels CurvGAD should read for nothing but its internal
metric. permuted_input permutes them (seeded; class counts per mask unchanged; train and val labels untouched,
which on an injection track keeps the labelled reserve's training labels where they overlap the test mask);
label_check PASSes when max |score(base) - score(permuted)| <= max |score(base) - score(repeat)| over all nodes. A
permutation that changes no label (test-only nodes of one class) is recorded as vacuous: such labels carry no
information a leak could pass on.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

CURVGAD_COMMIT = "81a9d94a0bc023ebc1eb551e2b515819f46ba0d2"  # curvgad_notes.md section 1
MIN_TRAIN_POS = 20      # G26: train positives under 20 -> "not run"
INPUT_KEYS = ("edge_index", "node_ids", "x", "label", "train", "val", "test")
MASKS = ("train", "val", "test")
SCORES_FILE = re.compile(r"node_scores_seed(\d+)\.npz")
# README example of notes section 5; the configurable ones come from configs baselines.curvgad
TRAIN_CONFIG = {"epochs": 200, "patience": 100, "metric": "AUPRC", "inductive": False,
                "optimizer": "riemannian_adam", "use_autoencoder": True, "alpha": 1.0,
                "use_ricci_flow_weights": True}
MODEL_CONFIG = {"model": "CurvGAD", "lr": 0.01, "drop_rate": 0.0, "K": 7, "manifolds_config_str": "H32S32E32"}


# ----------------------------------------------------------------------------- small helpers


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- DGL's CUDA build (D2 GPU route)

# DGL's own conda package of dgl 2.1.0 for CUDA 12.1 and Python 3.12, as listed in the repodata.json of
# https://conda.anaconda.org/dglteam/label/cu121/linux-64/ (read 2026-12-01; uploaded 2024-03-05, has_prefix false).
# DGL's old wheel site died when its domain expired (D2 attempt 1, 2026-12-01), so the GPU route of
# notebooks/55_curvgad.ipynb installs this package into the sealed venv: fetch_checked, then install_conda_package.
# Its dependencies are all among the sealed environment's pins; torch is not one of them (DGL loads torch's own).
DGL_CONDA = {
    "url": "https://conda.anaconda.org/dglteam/label/cu121/linux-64/dgl-2.1.0.cu121-py312_0.tar.bz2",
    "size": 377_740_752,
    "sha256": "3b3db7b3b81c412b53c6d027381a01309c2831e491b183844db8782fb377ce16",
    "name": "dgl", "version": "2.1.0.cu121", "build": "py312_0", "python": "3.12",
    "depends": ["networkx", "numpy", "psutil", "python >=3.12,<3.13.0a0", "requests", "scipy", "tqdm"],
}


def fetch_checked(url, dest, size: int, sha256: str, *, timeout: int = 120, attempts: int = 1,
                  wait_s: float = 20.0) -> dict:
    """Download url to dest and keep it only when its byte count and sha256 equal the listed ones; otherwise the file
    is removed and ValueError is raised. A network error (OSError, which includes URLError and timeouts) or a
    mismatch is retried up to `attempts` times in all, `wait_s` apart; the last error is raised. Returns
    {"path", "bytes", "sha256", "attempts"}."""
    import urllib.request

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        h, n = hashlib.sha256(), 0
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(part, "wb") as f:
                for block in iter(lambda: r.read(1 << 22), b""):
                    h.update(block)
                    f.write(block)
                    n += len(block)
            if n != size or h.hexdigest() != sha256:
                raise ValueError(f"{url}: {n} bytes, sha256 {h.hexdigest()}; expected {size} bytes, sha256 {sha256}")
            os.replace(part, dest)
            return {"path": str(dest), "bytes": n, "sha256": h.hexdigest(), "attempts": attempt}
        except (OSError, ValueError) as e:
            print(f"download attempt {attempt} of {attempts} failed: {e!r}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(wait_s)
        finally:
            part.unlink(missing_ok=True)


class CondaPackageError(ValueError):
    """install_conda_package refused the package; `layout` says where its files sit (for the run record)."""

    def __init__(self, message, layout=None):
        super().__init__(message)
        self.layout = layout


def _layout(files: list[str]) -> dict:
    """Where a package's files sit, at any depth: the top-level package __init__.py files (those whose folder's
    parent holds none), the shared libraries and the metadata folders (*.egg-info, *.dist-info)."""
    pkg_dirs = {f.rsplit("/", 1)[0] for f in files if f.endswith("/__init__.py")}
    return {"n_files": len(files), "top": sorted({f.split("/")[0] for f in files}),
            "inits": sorted(d + "/__init__.py" for d in pkg_dirs if d.rsplit("/", 1)[0] not in pkg_dirs),
            "libs": [f for f in files if re.search(r"\.so(\.|$)", f)],
            "meta": sorted({m.group(1) for f in files if (m := re.match(r"(.*?\.(?:egg-info|dist-info))(/|$)", f))})}


def install_conda_package(pkg, prefix, expect: dict, *, scratch) -> dict:
    """Unpack a conda package (.tar.bz2) and copy its prefix tree (everything but info/) into `prefix`, here the
    sealed venv, whose lib/python<X.Y>/site-packages matches a conda prefix's. Every check runs before anything is
    copied: info/index.json must name expect's name, version, build and depends; the package must need no prefix
    rewriting (no info/has_prefix); lib/python<X.Y>/site-packages/<name>/__init__.py must exist; no file may already
    exist in `prefix`. Raises CondaPackageError (a ValueError) otherwise, carrying the package's layout (_layout) so
    the run record shows where its files sit. The unpacked copy in `scratch` is removed. Returns the index and the
    layout of what was installed (file count, top-level folders, package __init__ files, shared libraries, metadata
    folders)."""
    import shutil
    import tarfile

    scratch = Path(scratch)
    prefix = Path(prefix)
    shutil.rmtree(scratch, ignore_errors=True)
    try:
        with tarfile.open(pkg, "r:bz2") as t:
            t.extractall(scratch, filter="data")
        files = sorted(p.relative_to(scratch).as_posix() for p in scratch.rglob("*")
                       if p.is_file() and p.relative_to(scratch).parts[0] != "info")
        layout = _layout(files)

        def refuse(why):
            raise CondaPackageError(f"{why}; package layout {layout}", layout)

        index = json.loads((scratch / "info" / "index.json").read_text(encoding="utf-8"))
        got = {k: index.get(k) for k in ("name", "version", "build", "depends")}
        want = {k: expect[k] for k in ("name", "version", "build", "depends")}
        if got != want:
            refuse(f"conda package index {got} differs from the listing {want}")
        if (scratch / "info" / "has_prefix").exists():
            refuse("the package needs conda's prefix rewriting (info/has_prefix); not installable by copy")
        init = f"lib/python{expect['python']}/site-packages/{expect['name']}/__init__.py"
        if init not in files:
            refuse(f"no {init} in the package")
        clash = [f for f in files if (prefix / f).exists()]
        if clash:
            refuse(f"{len(clash)} package files already exist in {prefix}, e.g. {clash[:3]}")
        for f in files:
            (prefix / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(scratch / f, prefix / f)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {"index": index, **layout}


# The CUDA libraries DGL's package links to (readelf NEEDED, CPU listing of 2026-12-01): libdgl.so needs libcudart,
# libcublas and libcusparse 12; the graphbolt, dgl_sparse and tensoradapter libraries for torch 2.2.1 need libcudart,
# libnvrtc and libnvToolsExt, besides torch's own libraries and libcuda.so.1. torch 2.2.1's PyPI wheel brings them
# as nvidia-*-cu12 wheels under site-packages/nvidia/<pkg>/lib, but the loader does not search those folders and
# importing torch does not load nvrtc or nvToolsExt, so `import dgl` failed (GPU check of 2026-12-01 17:38:
# "libnvrtc.so.12: cannot open shared object file"). libcuda.so.1 is the host driver's (Colab's own loader path).
DGL_CUDA_LIBS = ("libnvToolsExt.so.1", "libnvrtc.so.12", "libcudart.so.12", "libcublas.so.12", "libcusparse.so.12")


def sealed_lib_dirs(prefix) -> list[str]:
    """The folders of the sealed venv `prefix` that hold CUDA and torch libraries: every
    lib/python3.12/site-packages/nvidia/<pkg>/lib that exists (sorted by package), then torch/lib. POSIX strings."""
    sp = Path(prefix) / "lib" / "python3.12" / "site-packages"
    dirs = sorted(p for p in (sp / "nvidia").glob("*/lib") if p.is_dir())
    if (sp / "torch" / "lib").is_dir():
        dirs.append(sp / "torch" / "lib")
    return [p.as_posix() for p in dirs]


def sealed_ld_library_path(prefix, current=None) -> str:
    """LD_LIBRARY_PATH for a sealed run: sealed_lib_dirs(prefix) first, then the entries of `current` (the runtime's
    own value, where Colab keeps the driver's libcuda.so.1) not already listed. Linux only, so ':' joins. Empty
    entries of `current` are dropped (glibc reads one as the working directory, which no sealed run should search)."""
    out = sealed_lib_dirs(prefix)
    for entry in (current or "").split(":"):
        if entry and entry not in out:
            out.append(entry)
    return ":".join(out)


def missing_cuda_libs(prefix) -> list[str]:
    """The DGL_CUDA_LIBS that none of sealed_lib_dirs(prefix) holds, in DGL_CUDA_LIBS order (recorded by the check)."""
    dirs = [Path(d) for d in sealed_lib_dirs(prefix)]
    return [so for so in DGL_CUDA_LIBS if not any((d / so).exists() for d in dirs)]


def _gate(passed, value, rule) -> dict:
    from citecurv.pipeline import gate

    return gate(bool(passed), value, rule)


def _write_npz(path, arrays: dict) -> str:
    """Write arrays to path through a temporary file (no pickle needed to read it back); returns its sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
    return file_sha256(path)


def _str_ids(ids) -> np.ndarray:
    return np.asarray(ids).astype(str)


def _in(ids: np.ndarray, members) -> np.ndarray:
    """Boolean array: ids[i] in members (both as str)."""
    return np.asarray(pd.Index(_str_ids(ids)).isin(list(map(str, members))), dtype=bool)


def mask_counts(label, masks: dict) -> dict:
    """{mask: {"n", "pos", "neg"}} of 0/1 node labels per mask."""
    label = np.asarray(label, dtype=np.int64)
    out = {}
    for k in MASKS:
        m = np.asarray(masks[k], dtype=bool)
        pos = int(label[m].sum())
        out[k] = {"n": int(m.sum()), "pos": pos, "neg": int(m.sum()) - pos}
    return out


def mask_verdict(counts: dict, min_train_pos: int = MIN_TRAIN_POS) -> list[str]:
    """Reasons CurvGAD cannot run on these masks (G26); empty when every mask has both classes and the train mask at
    least min_train_pos positives (the detector divides by the train positives; roc_auc_score needs both classes on
    val and test)."""
    reasons = []
    tr = counts["train"]
    if tr["pos"] < int(min_train_pos):
        reasons.append(f"train mask holds {tr['pos']} positives (at least {int(min_train_pos)} needed)")
    if tr["neg"] == 0:
        reasons.append("train mask holds no negative")
    for k in ("val", "test"):
        c = counts[k]
        if c["pos"] == 0 or c["neg"] == 0:
            reasons.append(f"{k} mask has one class ({c['pos']} positives, {c['neg']} negatives)")
    return reasons


def _check_g26_masks(subset, node_ids, masks, track) -> None:
    """Raise when the masks are not the subset's reserve split of G26: train and val disjoint and together exactly the
    reserve; test = every other node, plus the labelled reserve on an injection track."""
    n = len(node_ids)
    for k in MASKS:
        if masks[k].shape != (n,):
            raise ValueError(f"mask {k!r} has shape {masks[k].shape}, the subset has {n} nodes")
    res = _str_ids(subset.reserve_ids)
    rl = np.asarray(subset.reserve_labelled, dtype=bool)
    if len(rl) != len(res):
        raise ValueError("reserve_labelled must flag every reserve paper")
    is_res = _in(node_ids, res)
    lab_res = _in(node_ids, res[rl])
    tr, va, te = masks["train"], masks["val"], masks["test"]
    if (tr & va).any():
        raise ValueError("G26: the train and val masks overlap")
    if not np.array_equal(tr | va, is_res):
        raise ValueError("G26: train and val must hold exactly the reserve papers")
    want = ~is_res if track == "real" else (~is_res | lab_res)
    if not np.array_equal(te, want):
        raise ValueError("G26: the test mask must hold every non-reserve node" +
                         ("" if track == "real" else " and every labelled reserve paper (injection track)"))


# ----------------------------------------------------------------------------- the input


def curvgad_input(subset, node_features, paper_labels, path, *, members=None,
                  min_train_pos: int = MIN_TRAIN_POS) -> dict:
    """Write the CurvGAD input npz of one capped subset (module docstring; notes 4.1, G26) and return its summary.

    subset: run_s44.CappedSubset; node_features: (ids, vectors) mapped by id (zero rows for nodes without a vector,
    counted) or an array aligned with subset.node_ids (run_s44.node_feature_matrix); paper_labels: paper ids with
    the paper-level label (every labelled reserve paper among them, no unlabelled one); path: the npz to write;
    members: the planted members of the realisation (required on an injection track, none on the real track).

    npz keys: edge_index int64 (2, M) = subset.edge_index, node_ids str, x float32 (N, d), label int64, train, val,
    test bool (N,), meta (a JSON string: track, t_snap, max_edge_t, counts, n_zero_feature_rows, format).
    Returns {"status": "ok", "path", "sha256", "counts", "track", "n_nodes", "n_edges", "n_zero_feature_rows",
    "n_members_in_subset"}, or {"status": "not run", "reason", "counts", "track"} without writing anything (a mask
    lacks a class, the subset's reserve was not drawn, or a planted member is a reserve paper).
    Raises ValueError on masks that are not the subset's G26 split, a reserve that disagrees with paper_labels, a
    labelled planted member, members missing on an injection track, or an edge after t_snap.
    """
    from citecurv.eval.baselines.run_s44 import node_feature_matrix

    meta = subset.meta
    track = str(meta["track"])
    node_ids = _str_ids(subset.node_ids)
    if pd.Index(node_ids).has_duplicates:
        raise ValueError("subset node_ids must be unique")
    lab = {str(x) for x in paper_labels}
    label = _in(node_ids, lab).astype(np.int64)
    res = _str_ids(subset.reserve_ids)
    rl = np.asarray(subset.reserve_labelled, dtype=bool)
    if len(rl) != len(res):
        raise ValueError("reserve_labelled must flag every reserve paper")
    if not _in(res[rl], lab).all():
        raise ValueError(f"{int((~_in(res[rl], lab)).sum())} labelled reserve papers are not in paper_labels (the "
                         "subset was drawn with another label set)")
    if _in(res[~rl], lab).any():
        raise ValueError(f"{int(_in(res[~rl], lab).sum())} unlabelled reserve papers are in paper_labels")

    n_members = 0
    if track == "real":
        if members:
            raise ValueError("the real track has no planted members")
    else:
        if members is None:
            raise ValueError(f"track {track}: pass the planted members, so none of them can carry a label")
        mem = {str(x) for x in members}
        hit = lab & mem
        if hit:
            raise ValueError(f"track {track}: {len(hit)} planted members carry a paper label (e.g. "
                             f"{sorted(hit)[:3]}); planted truth never reaches CurvGAD's labels")
        is_mem = _in(node_ids, mem)
        n_members = int(is_mem.sum())

    masks = {k: np.asarray(subset.masks[k], dtype=bool).copy() for k in MASKS}
    _check_g26_masks(subset, node_ids, masks, track)

    counts = mask_counts(label, masks)
    reasons = []
    res_meta = meta.get("reserve") or {}
    if res_meta.get("status") == "not run":
        reasons.append(f"capped subset: {res_meta.get('reason')}")
    if track != "real":
        # a member with no planted event can pass the reserve's eligibility rule (an older recipient that got no
        # planted citation); CurvGAD would then train on it as a labelled node: not run, the case goes to Maor
        in_res = int((is_mem & (masks["train"] | masks["val"])).sum())
        if in_res:
            reasons.append(f"{in_res} planted members are reserve papers (train or val mask)")
    reasons += mask_verdict(counts, min_train_pos)
    if reasons:
        return {"status": "not run", "reason": "; ".join(reasons), "counts": counts, "track": track}

    t_snap = int(meta["t_snap"])
    max_t = meta.get("max_edge_t")
    if max_t is not None and int(max_t) > t_snap:
        raise ValueError(f"the subset has an edge at t {max_t} > t_snap {t_snap}")
    ei = np.ascontiguousarray(np.asarray(subset.edge_index, dtype=np.int64))
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError(f"edge_index must be (2, M); got {ei.shape}")
    if ei.size and (ei.min() < 0 or ei.max() >= len(node_ids)):
        raise ValueError("edge_index refers to a node outside node_ids")
    x, n_missing = node_feature_matrix(node_features, node_ids)
    info = {"format": "curvgad_notes 4.1 (plan 2026-11-29 Task 9)", "track": track, "t_snap": t_snap,
            "max_edge_t": None if max_t is None else int(max_t), "counts": counts,
            "n_zero_feature_rows": int(n_missing), "min_train_pos": int(min_train_pos)}
    sha = _write_npz(path, {"edge_index": ei, "node_ids": node_ids, "x": x.astype(np.float32), "label": label,
                            "train": masks["train"], "val": masks["val"], "test": masks["test"],
                            "meta": np.array(json.dumps(info, sort_keys=True))})
    return {"status": "ok", "path": str(path), "sha256": sha, "counts": counts, "track": track,
            "n_nodes": int(len(node_ids)), "n_edges": int(ei.shape[1]), "n_zero_feature_rows": int(n_missing),
            "n_members_in_subset": n_members}


def _same_arrays(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(np.asarray(a[k]).dtype == np.asarray(b[k]).dtype and
                                        np.array_equal(a[k], b[k]) for k in a)


def _load_input(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    missing = [k for k in INPUT_KEYS if k not in d]
    if missing:
        raise ValueError(f"{path}: not a CurvGAD input (missing {missing})")
    return d


def input_summary(path, min_train_pos: int | None = None) -> dict:
    """Track, class counts per mask (recomputed from the arrays) and the G26 verdict of a written input npz:
    {"status": "ok" | "not run", "reason", "counts", "track", "n_nodes", "n_edges", "sha256", "meta"}."""
    d = _load_input(path)
    meta = json.loads(str(d["meta"])) if "meta" in d else {}
    k = int(meta.get("min_train_pos", MIN_TRAIN_POS)) if min_train_pos is None else int(min_train_pos)
    counts = mask_counts(d["label"], {m: d[m] for m in MASKS})
    reasons = mask_verdict(counts, k)
    return {"status": "not run" if reasons else "ok", "reason": "; ".join(reasons) or None, "counts": counts,
            "track": meta.get("track"), "n_nodes": int(len(d["node_ids"])), "n_edges": int(d["edge_index"].shape[1]),
            "sha256": file_sha256(path), "meta": meta}


# ----------------------------------------------------------------------------- the leak check


def permuted_input(path, out_path, *, seed: int = 0) -> dict:
    """Copy of an input npz whose test-only labels (test mask, outside train and val) are permuted (seeded); every
    other array unchanged. Returns {"seed", "n_test_only", "n_pos_test_only", "n_changed", "sha256" (of out_path),
    "source_sha256"}."""
    d = _load_input(path)
    tr, va, te = (np.asarray(d[k], dtype=bool) for k in MASKS)
    only = np.flatnonzero(te & ~tr & ~va)
    label = np.asarray(d["label"], dtype=np.int64)
    new = label.copy()
    rng = np.random.default_rng(int(seed))
    new[only] = label[only][rng.permutation(len(only))]
    n_changed = int((new != label).sum())
    meta = json.loads(str(d["meta"])) if "meta" in d else {}
    meta["permuted_test_only_labels"] = {"seed": int(seed), "n_test_only": int(len(only)), "n_changed": n_changed}
    out = {k: v for k, v in d.items()}
    out["label"] = new
    out["meta"] = np.array(json.dumps(meta, sort_keys=True))
    # a rerun keeps an identical file as it is: np.savez stamps the time into the zip, so rewriting it would change
    # its sha256, and the permuted run (and label_check's input check) would no longer match it
    if Path(out_path).is_file() and _same_arrays(_load_input(out_path), out):
        sha = file_sha256(out_path)
    else:
        sha = _write_npz(out_path, out)
    return {"seed": int(seed), "n_test_only": int(len(only)), "n_pos_test_only": int(label[only].sum()),
            "n_changed": n_changed, "sha256": sha, "source_sha256": file_sha256(path)}


def _load_scores(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("node_ids", "score"):
        if k not in d:
            raise ValueError(f"{path}: not a CurvGAD node-score file (missing {k!r})")
    d["node_ids"] = _str_ids(d["node_ids"])
    d["score"] = np.asarray(d["score"], dtype=np.float64)
    if len(d["node_ids"]) != len(d["score"]):
        raise ValueError(f"{path}: {len(d['node_ids'])} node ids but {len(d['score'])} scores")
    if "input_sha256" in d:
        d["input_sha256"] = str(d["input_sha256"])
    return d


def label_check(base_path, repeat_path, permuted_path, perm_info=None) -> dict:
    """The permuted-label check (a pipeline.gate dict): PASS when max |base - permuted| <= max |base - repeat| over
    all nodes (three runs of one seed: base and repeat on the input, permuted on permuted_input's copy). perm_info:
    permuted_input's result; its shas must match the score files' inputs. A permutation that changed no label is
    marked vacuous (it still PASSes when the scores agree)."""
    b, r, p = (_load_scores(x) for x in (base_path, repeat_path, permuted_path))
    for name, d in (("repeat", r), ("permuted", p)):
        if not np.array_equal(d["node_ids"], b["node_ids"]):
            raise ValueError(f"the {name} run scored another node list than the base run")
    if b.get("input_sha256") is not None and r.get("input_sha256") is not None and \
            b["input_sha256"] != r["input_sha256"]:
        raise ValueError("the repeat run read another input than the base run")
    if perm_info is not None:
        if b.get("input_sha256") is not None and perm_info["source_sha256"] != b["input_sha256"]:
            raise ValueError("the permuted input was made from another input than the base run's")
        if p.get("input_sha256") is not None and perm_info["sha256"] != p["input_sha256"]:
            raise ValueError("the permuted run did not read the permuted input")
    finite = all(np.isfinite(d["score"]).all() for d in (b, r, p))
    spread = float(np.max(np.abs(b["score"] - r["score"]))) if len(b["score"]) else 0.0
    diff = float(np.max(np.abs(b["score"] - p["score"]))) if len(b["score"]) else 0.0
    vacuous = perm_info is not None and int(perm_info.get("n_changed", 0)) == 0
    passed = finite and diff <= spread
    value = {"repeat_spread": spread, "permuted_max_abs_diff": diff, "n_nodes": int(len(b["score"])),
             "finite": bool(finite), "vacuous": bool(vacuous),
             "n_changed": None if perm_info is None else int(perm_info["n_changed"]),
             "n_test_only": None if perm_info is None else int(perm_info["n_test_only"]),
             "seeds": [int(d["seed"]) if "seed" in d else None for d in (b, r, p)]}
    rule = ("max |score(base) - score(test-only labels permuted)| <= max |score(base) - score(repeat)| over all "
            "nodes, one seed; vacuous when the permutation changed no label")
    return _gate(passed, value, rule)


# ----------------------------------------------------------------------------- configs and the driver


def curvgad_configs(cfg=None) -> tuple[dict, dict]:
    """(train_config, model_config) of the driver: the README example of notes section 5, with epochs, patience,
    lr, K and the manifold string from configs baselines.curvgad (configs/default.yaml when cfg is None)."""
    if cfg is None:
        from citecurv.config import load_config

        cfg = load_config()
    c = ((cfg.get("baselines") or {}).get("curvgad")) or {}
    train = dict(TRAIN_CONFIG)
    model = dict(MODEL_CONFIG)
    for k in ("epochs", "patience"):
        if k in c:
            train[k] = int(c[k])
    if "lr" in c:
        model["lr"] = float(c["lr"])
    if "K" in c:
        model["K"] = int(c["K"])
    if "manifold_config" in c:
        model["manifolds_config_str"] = str(c["manifold_config"])
    return train, model


DRIVER_SOURCE = r'''"""CurvGAD driver for one run (written by citecurv.eval.baselines.curvgad_io.write_driver; curvgad_notes.md
section 5). Run it with the sealed environment's python: python curvgad_driver.py <job.json>.

The job names a fresh copy of the CurvGAD repository at commit 81a9d94 (the working directory: datasets/,
curvature_data/ and plots/ are relative to it), one input npz (notes section 4.1), the seed, the configs and the
output paths. This file imports CurvGAD, numpy, torch, dgl and matplotlib (for its version) only, never citecurv. It
writes the node scores (node_ids, score, seed, input_sha256, curvgad_commit) and a run log: versions, device and GPU,
per-epoch wall clock (torch's optimizer step post-hook: one step per epoch in full-batch training), peak memory,
curvature and training time, whether a Ricci-flow weight file existed (R4: without it the run is "CurvGAD as
released") and whether CurvGAD's plots drew ("plots": a failing plot is recorded and the run carries on; the plots
are drawn at the end of train() and never enter the scores, which come from the score step's own forward pass).
"""
import json
import os
import platform
import random
import resource
import sys
import time
import traceback

job = json.load(open(sys.argv[1], encoding="utf-8"))
os.chdir(job["work_dir"])
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "preprocessing"))
log = {"job": job, "status": "started", "started": time.time(), "python": platform.python_version(),
       "curvgad_commit": job["curvgad_commit"]}


def write_log():
    tmp = job["log"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, default=str)
    os.replace(tmp, job["log"])


def phase(name):
    log["phase"] = name
    log.setdefault("phases", []).append([name, time.time()])
    write_log()
    print("phase", name, flush=True)


def nonfatal(fn, key):
    """fn wrapped so that an Exception it raises is recorded, not raised: log[key] = "failed: " + repr(error) and the
    last 3000 characters of its traceback in log[key + "_traceback"]; log[key] = "ok" when it returns (its value is
    passed on). One line is printed either way. KeyboardInterrupt and SystemExit are not Exceptions: they pass."""

    def wrapped(*args, **kwargs):
        try:
            out = fn(*args, **kwargs)
        except Exception as e:
            log[key] = "failed: " + repr(e)
            log[key + "_traceback"] = traceback.format_exc()[-3000:]
            print(key, "failed (recorded, the run carries on):", repr(e)[:300], flush=True)
            return None
        log[key] = "ok"
        log.pop(key + "_traceback", None)
        print(key, "ok", flush=True)
        return out

    return wrapped


try:
    phase("import")
    import numpy as np
    import torch
    import dgl
    import matplotlib
    from dgl.data.utils import save_graphs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.update(torch=torch.__version__, dgl=dgl.__version__, numpy=np.__version__, device=device,
               gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, matplotlib=matplotlib.__version__)
    if job.get("device") and job["device"] != device:
        raise RuntimeError("the job asks for " + job["device"] + ", this process has " + device)

    phase("graph")
    z = np.load(job["input"], allow_pickle=False)
    node_ids = z["node_ids"]
    n = len(node_ids)
    ei = z["edge_index"].astype(np.int64)
    g = dgl.graph((torch.from_numpy(ei[0]), torch.from_numpy(ei[1])), num_nodes=n)
    g.ndata["feature"] = torch.from_numpy(z["x"]).float()
    g.ndata["label"] = torch.from_numpy(z["label"]).long()
    for k in ("train", "val", "test"):
        m = torch.from_numpy(z[k]).bool()
        g.ndata[k + "_mask"] = m
        g.ndata[k + "_masks"] = m.reshape(-1, 1)  # trial column 0: notes section 3 names both layouts
    for d in ("datasets", "plots", "curvature_data", "ricci_flow_data"):
        os.makedirs(d, exist_ok=True)  # train() saves a plot (R8)
    save_graphs("datasets/citecurv", [g])
    log.update(n_nodes=int(n), n_edges=int(ei.shape[1]), dim=int(z["x"].shape[1]))

    phase("curvature")
    from utils import Dataset
    from compute_curvature import compute_and_store_curvature

    data = Dataset("citecurv")
    data.split(False, 0)
    t0 = time.time()
    compute_and_store_curvature(data, "citecurv", use_accelerated=True, save_matrix=True)
    log["curvature_s"] = time.time() - t0
    log["ricci_flow_weights_file"] = os.path.exists("ricci_flow_data/citecurv_ricci_flow_adj_matrix.npz")

    phase("train")
    from models.curvgad_detector import CurvGADDetector

    seed = int(job["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_config = {**job["train_config"], "dataset_name": "citecurv", "device": device, "seed": seed}
    model_config = dict(job["model_config"])
    log.update(train_config=train_config, model_config=model_config)
    steps = {}

    def on_step(optimizer, args, kwargs):
        steps.setdefault(id(optimizer), []).append(time.time())

    try:
        from torch.optim.optimizer import register_optimizer_step_post_hook

        hook = register_optimizer_step_post_hook(on_step)
        log["epoch_clock"] = "optimizer step post-hook (one step per epoch in full-batch training)"
    except ImportError:
        hook = None
        log["epoch_clock"] = "unavailable"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    det = CurvGADDetector(train_config, model_config, data)
    # CurvGAD's plot at the end of train() (models/curvgad_detector.py line 588) reads five numpy arrays and changes
    # nothing; a matplotlib error there would end train() before any score is written, so it is recorded instead
    det.generate_plots = nonfatal(det.generate_plots, "plots")
    t_train = time.time()
    out = det.train()
    log["train_s"] = time.time() - t_train
    if hook is not None:
        hook.remove()
    log["epoch_s"] = {"optimizer_%d" % i: np.diff([t_train] + ts).round(4).tolist()
                      for i, ts in enumerate(steps.values())}
    log["n_steps"] = {"optimizer_%d" % i: len(ts) for i, ts in enumerate(steps.values())}
    try:
        log["train_return"] = json.loads(json.dumps(out, default=float))  # R8: the last epoch's test metrics
    except Exception:
        log["train_return"] = repr(out)[:2000]

    phase("score")
    det.model_curv.eval()
    det.model_adj_feat.eval()
    with torch.no_grad():
        logits_curv = det.model_curv(det.source_graph)
        h_c = det.model_curv.get_embeddings()
        det.model_adj_feat(det.rf_graph)
        h_a = det.model_adj_feat.get_embeddings()
        _, node_curv = det.model_curv.decode_curvature(h_c, det.edge_indices)
        anomaly = det.compute_combined_anomaly_scores(node_curv, det.model_adj_feat.decode_adj(h_a, det.rf_edge_indices),
                                                      det.model_adj_feat.decode_features(h_a), det.num_nodes)
        logits = det.beta * logits_curv + (1 - det.beta) * anomaly.unsqueeze(-1)
        node_scores = logits.softmax(dim=1)[:, 1].cpu().numpy().astype(np.float64)
    if len(node_scores) != n:
        raise RuntimeError("%d node scores for %d nodes" % (len(node_scores), n))
    log["n_nonfinite_scores"] = int((~np.isfinite(node_scores)).sum())
    tmp = job["out"] + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, node_ids=node_ids, score=node_scores, seed=np.int64(seed),
                 input_sha256=np.array(job["input_sha256"]), curvgad_commit=np.array(job["curvgad_commit"]))
    os.replace(tmp, job["out"])
    log["status"] = "ok"
except BaseException as e:
    log["status"] = "failed"
    log["error"] = repr(e)
    log["traceback"] = traceback.format_exc()[-6000:]
    raise
finally:
    log["wall_s"] = time.time() - log["started"]
    log["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    log["peak_rss_children_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    try:
        import torch

        if torch.cuda.is_available():
            log["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            log["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    except Exception:
        pass
    write_log()
'''


def write_driver(path) -> Path:
    """Write DRIVER_SOURCE to path (the sealed python runs it); returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DRIVER_SOURCE, encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- node scores to records


def _subset_rows(subset, events) -> pd.DataFrame:
    """(event_id, src_id, dst_id) of the subset's rows in subset.event_ids order, ids as str; raises on a gap."""
    ids = np.asarray(subset.event_ids, dtype=np.int64)
    ev = events[["event_id", "src_id", "dst_id"]]
    pos = pd.Series(np.arange(len(ev)), index=ev["event_id"].to_numpy(dtype=np.int64))
    if pos.index.has_duplicates:
        raise ValueError("events.event_id must be unique")
    at = pos.reindex(ids)
    if at.isna().any():
        raise ValueError(f"{int(at.isna().sum())} subset rows are not events")
    rows = ev.iloc[at.to_numpy(dtype=np.int64)]
    return pd.DataFrame({"event_id": ids, "src_id": rows["src_id"].astype(str).to_numpy(),
                         "dst_id": rows["dst_id"].astype(str).to_numpy()})


def curvgad_event_scores(node_scores_file, subset, events, *, input_sha256=None) -> pd.DataFrame:
    """DataFrame(event_id, score) of the subset's rows (subset.event_ids order) from one node-score file, by the max
    rule max(score(src), score(dst)) (pygod_tier.edge_scores_from_nodes). Nodes are matched by id, not position.
    Raises when the file scores another node set than the subset's, holds a non-finite score, or (input_sha256
    given) was computed from another input."""
    from citecurv.eval.baselines.pygod_tier import edge_scores_from_nodes

    d = _load_scores(node_scores_file)
    ids, score = d["node_ids"], d["score"]
    want = _str_ids(subset.node_ids)
    if pd.Index(ids).has_duplicates:
        raise ValueError(f"{node_scores_file}: repeated node ids")
    if len(ids) != len(want) or not np.array_equal(np.sort(ids), np.sort(want)):
        raise ValueError(f"{node_scores_file}: the scores belong to another node set than the subset's")
    if not np.isfinite(score).all():
        raise ValueError(f"{node_scores_file}: {int((~np.isfinite(score)).sum())} non-finite node scores")
    if input_sha256 is not None and d.get("input_sha256") is not None and d["input_sha256"] != input_sha256:
        raise ValueError(f"{node_scores_file}: computed from another input npz")
    index = {k: i for i, k in enumerate(ids.tolist())}
    return edge_scores_from_nodes(score, index, _subset_rows(subset, events))


def _score_files(node_scores_path, seeds=None) -> dict:
    p = Path(node_scores_path)
    if p.is_dir():
        files = {}
        for f in sorted(p.iterdir()):
            m = SCORES_FILE.fullmatch(f.name)
            if m:
                files[int(m.group(1))] = f
    elif p.is_file():
        d = _load_scores(p)
        m = SCORES_FILE.fullmatch(p.name)
        seed = int(d["seed"]) if "seed" in d else (int(m.group(1)) if m else 0)
        files = {seed: p}
    else:
        raise FileNotFoundError(f"no CurvGAD node scores at {p}")
    if seeds is not None:
        missing = [s for s in seeds if s not in files]
        if missing:
            raise FileNotFoundError(f"no node scores for seeds {missing} at {p}")
        files = {s: files[s] for s in seeds}
    if not files:
        raise FileNotFoundError(f"no node_scores_seed<k>.npz at {p}")
    return dict(sorted(files.items()))


def _status(gate, check) -> str:
    if gate is not None and gate.get("status") == "FAIL":
        return "shape gate failed"
    if check is None:
        return "label check not run"
    if check.get("status") != "PASS":
        return "label check failed"
    return "ok"


def _record_dir(records_dir) -> Path:
    d = Path(records_dir)
    if d.name != "runs":
        raise ValueError(f"records_dir must be a folder named 'runs' (eval.ablation.load_records reads "
                         f"runs/<name>/metrics.json), not {d}")
    return d


def curvgad_records(node_scores_path, subset, events, run_dir, *, gate=None, label_check=None, input_path=None,
                    seeds=None, ks=(100,), tags=None, records_dir=None) -> list[dict]:
    """Records of the `capped` table for CurvGAD's node scores on one subset, one per seed (run in the citecurv
    environment, D4).

    node_scores_path: the subset's output folder (node_scores_seed<k>.npz files, label_check.json and
    run_log_<track>_seed<k>.json as the notebook writes them) or one node-score file; run_dir: the `full` run whose
    scored test rows the subset was drawn from (its scores.parquet: every subset row must be one of its rows, as for
    every other method, run_s44.capped_scores); gate: the track's shape gate (run_s44.capped_label_blind);
    label_check: the notebook's gate (default: label_check.json in the folder when present); input_path: the input
    npz (its sha256 must be the one each score file records). records_dir: a folder named "runs"; each record goes to
    runs/curvgad_<track>_<seed>/metrics.json (eval.ablation.write_run) with the event frame in event_scores.parquet.

    Status: "shape gate failed", else "label check not run" (no check: e.g. an injection subset on the CPU
    fallback), "label check failed", or "ok". Each record also carries label_check, curvgad (commit, device, GPU,
    wall clock and peak memory from the run log when present) and inputs (sha256 of the files read)."""
    from citecurv.eval.ablation import write_run
    from citecurv.eval.baselines.run_s44 import capped_record, capped_scores
    from citecurv.eval.report_s45 import _read_run

    files = _score_files(node_scores_path, seeds)
    folder = Path(node_scores_path) if Path(node_scores_path).is_dir() else Path(node_scores_path).parent
    if label_check is None and (folder / "label_check.json").exists():
        label_check = json.loads((folder / "label_check.json").read_text(encoding="utf-8"))
    in_sha = file_sha256(input_path) if input_path is not None else None
    full = _read_run(run_dir)
    track = str(subset.meta["track"])
    out = []
    for seed, f in files.items():
        frame = curvgad_event_scores(f, subset, events, input_sha256=in_sha)
        s = capped_scores(full, frame, subset, method_kind="baseline")
        rec = capped_record("curvgad", "baseline", s, subset, ks=ks, gate=gate, status=_status(gate, label_check),
                            seed=seed, tags={"curvgad_commit": CURVGAD_COMMIT, **(tags or {})})
        log_path = folder / f"run_log_{track}_seed{seed}.json"
        run_log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else None
        rec["label_check"] = label_check
        rec["curvgad"] = {"commit": (run_log or {}).get("curvgad_commit", CURVGAD_COMMIT),
                          **{k: (run_log or {}).get(k) for k in ("device", "gpu", "torch", "dgl", "wall_s", "train_s",
                                                                  "curvature_s", "epoch_s", "peak_rss_bytes",
                                                                  "cuda_peak_allocated_bytes",
                                                                  "ricci_flow_weights_file")},
                          "run_log": str(log_path) if run_log is not None else None}
        inputs = {str(f): file_sha256(f), str(Path(run_dir) / "scores.parquet"): file_sha256(Path(run_dir) / "scores.parquet")}
        if input_path is not None:
            inputs[str(input_path)] = in_sha
        rec["inputs"] = inputs
        if records_dir is not None:
            d = _record_dir(records_dir) / f"curvgad_{track}_{seed}"
            d.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(d / "event_scores.parquet", index=False)
            write_run(d, rec)
        out.append(rec)
    return out


def curvgad_not_run_record(subset, result: dict, *, seed: int = 0, tags=None, records_dir=None) -> dict:
    """The `capped` table's record when CurvGAD did not run on a subset (curvgad_input's "not run" result, G26):
    status "not run", the reason and the counts, no metrics. Written like curvgad_records when records_dir is
    given."""
    if result.get("status") != "not run":
        raise ValueError("curvgad_not_run_record takes curvgad_input's 'not run' result")
    return _empty_record(subset, "not run", result.get("reason"), result.get("counts"), seed=seed, tags=tags,
                         records_dir=records_dir)


def curvgad_failed_record(subset, error, *, seed: int = 0, tags=None, records_dir=None) -> dict:
    """The `capped` table's record when D2's output for a subset could not be mapped (curvgad_records raised: a
    non-finite node score, a missing seed, another node list): status "failed", the error as the reason, no
    metrics. D4 writes it and carries on, so one bad CurvGAD file does not block the other records."""
    return _empty_record(subset, "failed", f"{type(error).__name__}: {error}", None, seed=seed, tags=tags,
                         records_dir=records_dir)


def _empty_record(subset, status, reason, counts, *, seed, tags, records_dir) -> dict:
    from citecurv.eval.ablation import write_run

    track = str(subset.meta["track"])
    snap = ("cutoff" if track == "real" else "t_end") + f":{subset.meta['t_snap']}"
    rec = {"kind": "baseline", "method": "curvgad", "seed": int(seed),
           "tags": {"group": "capped", "track": track, "level": track, "snapshot": snap,
                    "curvgad_commit": CURVGAD_COMMIT, **(tags or {})},
           "test": None, "reweighted": None, "base_rate": subset.meta.get("base_rate_natural"),
           "status": status, "reason": reason, "counts": counts, "n_rows": int(len(subset.event_ids))}
    if records_dir is not None:
        write_run(_record_dir(records_dir) / f"curvgad_{track}_{seed}", rec)
    return rec
