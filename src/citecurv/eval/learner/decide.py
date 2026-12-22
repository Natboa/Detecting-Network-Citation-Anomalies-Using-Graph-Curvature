"""The combined learner's decisions: folds, rows, the fitting phases, the freeze and its checks, and the reading rules
(plan 2026-12-15 idea 1, sections 6, 7.3, 7.4 and 12b, Task 5). This module is PINNED by the freeze (section 7.4):
any change to it after K3f needs a new freeze, and after the opening a flagged post hoc one.

Files under the learner root out_dir (Drive eval/learner/):

- inj<r>/table_val.parquet with its code record inj<r>/table_val.code.json (save_table; ruling R26), truth.parquet,
  cartels.parquet; event_labels.parquet; mask_work_ids.parquet (make_mask, once, K3a);
- rehearsal.json (the rehearsal's AUROCs and the record of the code it ran with: every pinned code file and the yaml
  without its stage_t block, ruling R33), control.json, alarm.json; alarm_ack.json (Maor's words per alarm);
- boosters/<row>__<fold>.json and boosters/learner_full__<fold>__without_<r>.json (fit_all);
- freeze.json (write_freeze), freeze_superseded_<n>.json (an ordinary new freeze before the opening),
  opened.json (mark_opened), posthoc_ack.json and freeze_posthoc_<n>.json with posthoc_<n>/boosters/ (a flagged
  second freeze after the opening, section 7.4 step 6c);
- seed_<k>/inj<r>/table_val.parquet, seed_<k>/boosters/, freeze_seed_<k>.json (phase fit_seed, step 8);
- t/manifest_T0.json and, with stage_t.status "deferred", t/freeze_t.json (stage T, section 12b).

Hashes: code files (the pinned .py and .yaml files) are hashed with their line endings normalised to LF
(features.file_sha256), so a freeze written on Colab can be checked on a CRLF checkout; data files (boosters, tables,
the mask, manifests) by their bytes.

Leak argument: the three fitting phases read only what fit_inputs loads (FIT_INPUT_KEYS; any other key raises):
validation-only learning tables whose code record matches the installed feature code, their truth and cartels, the
natural stream's event labels cut to the tables' event ids, and the mask file. No path under the test streams' roots
is accepted. The final phase (report.run_learner) loads boosters only through load_booster, which refuses a file whose
sha256 is not listed in the active freeze file.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from citecurv.eval.learner import train
from citecurv.eval.learner.features import (CODE_FILES, FEATURE_SETS, FEATURES, code_record, file_sha256)
from citecurv.eval.learner.train import LEVELS

B, C = 19254, 19446
REALISATIONS = {"learning": (10, 11, 12), "learning_reserve": (13, 14, 15), "first_test": (0, 1, 2),
                "stage_t": (20, 21, 22), "stage_t_reserve": (23, 24, 25), "stage_u": (3, 4, 5)}
FOLDS = {"lolo_blatant": ("moderate", "subtle"), "lolo_moderate": ("blatant", "subtle"),
         "lolo_subtle": ("blatant", "moderate"), "all": LEVELS}
ROWS = {"learner_full": ("full", ("ring", "real")), "learner_cheap": ("cheap", ("ring", "real")),
        "learner_tier2": ("tier2", ("ring", "real")),
        "learner_no_curv": ("no_curv", ("ring", "real")), "learner_no_curv_core": ("no_curv_core", ("ring", "real")),
        "learner_no_tgn": ("no_tgn", ("ring", "real")), "learner_no_tgn_core": ("no_tgn_core", ("ring", "real")),
        "learner_rings_only": ("full", ("ring",)), "learner_real_only": ("full", ("real",))}          # 9
LOSO_ROW = "learner_full"                # refitted with each learning stream left out, per fold
COMPARISON_A = ("full", "no_curvature", "no_temporal", "full_learned", "xgboost", "cola", "tier1_venue_gini",
                "tier1_rank_avg", "tier1_burst_z", "tier1_ref_overlap", "dst_age", "coupling_share",
                "cited_ref_count", "citing_ref_count", "text_cosine")                                 # 15
COMPARISON_T = tuple(m for m in COMPARISON_A if m not in ("no_temporal", "full_learned", "cola"))    # 12
COMPARISON_REAL = ("xgboost", "dst_age", "full", "full_learned", "no_curvature")               # claim 3
REAL_CLUSTERINGS = ("src", "dst", "batch")
COMPARISON_D = (("learner_full", "xgboost"), ("learner_full", "dst_age"), ("learner_full", "full"),
                ("learner_full", "full_learned"), ("learner_full", "no_curvature"), ("learner_full", "learner_cheap"),
                ("learner_full", "learner_tier2"), ("learner_full", "learner_real_only"), ("learner_tier2", "xgboost"))
COMPARISON_E = ("tier1_venue_gini", "text_cosine", "full", "dst_age")
CLAIMS = {"claim_1": COMPARISON_A, "claim_2": ("learner_cheap",), "claim_3": COMPARISON_REAL}
PINNED_FILES = ("configs/learner.yaml", "src/citecurv/eval/learner/features.py",
                "src/citecurv/eval/learner/train.py", "src/citecurv/eval/learner/decide.py",
                "src/citecurv/eval/baselines/tier1_stats.py", "src/citecurv/eval/baselines/tier2_xgb.py",
                "src/citecurv/eval/controls.py", "src/citecurv/curvature/overlap.py",
                "src/citecurv/curvature/screen.py", "src/citecurv/pipeline.py")
FIT_INPUT_KEYS = ("phase", "tables", "truth", "cartels", "event_labels", "mask_work_ids", "config", "out_dir",
                  "tgn_seed")
FIT_PHASES = ("rehearsal", "freeze", "fit_seed")
YAML = "configs/learner.yaml"
NTHREAD_RULE = {"probe_minutes_above": 15, "nthread": 8}
WEIGHT_SHARES = {"ring": 0.5, "real": 0.5, "single_target": 1.0}
REHEARSAL_ROWS = ("learner_full", "learner_cheap")
ALARM_RULES = {"a": {"row": "learner_cheap", "above": 0.995}, "b": {"row": "learner_full", "below": 0.55},
               "c": {"center": 0.5, "n_se": 3.0}}
SUCCESS_RULE = {"metric": "auroc", "second_reading": "ap", "view": "primary", "levels_needed": 2,
                "levels_needed_claim_3": 3, "n_draws": 1000, "seed": 0}
SHARE_CASES = ("adds", "null", "better_without", "not_established")
UNSEEN_FLOOR = {"min_events": 40, "min_clusters": 5}
NAN_GATE_POINTS = 5
MASK_EXPECTED = 1353
STAGE_S_SEEDS = (1, 2)
STAGE_T_STATUSES = ("frozen", "deferred", "withdrawn")
SEED_FREE_COLUMNS = ("s_embed", "s_curvdyn")           # the columns another TGN training may move (ruling R28)
SEED_COMPONENT_COLUMNS = ("s_geom", "s_temp")          # pipeline components that read no TGN output
SEED_FIXED_COLUMNS = tuple(f for f in FEATURES if f not in (*SEED_FREE_COLUMNS, *SEED_COMPONENT_COLUMNS))   # 13


# ----------------------------------------------------------------------------- small helpers


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _bytes_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=False, default=str), encoding="utf-8")


def _rel(path, root) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def _load_yaml(path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def installed_root() -> Path:
    """The repo root of the installed citecurv package (an editable install: <root>/src/citecurv)."""
    import citecurv

    return Path(citecurv.__file__).resolve().parents[2]


def code_record_path(table_path) -> Path:
    p = Path(table_path)
    return p.with_name(p.name.split(".")[0] + ".code.json")


def save_table(table: pd.DataFrame, path, repo_root) -> dict:
    """Write a feature table and, beside it, the record of the code that built it (features.code_record)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(p, index=False)
    rec = code_record(repo_root)
    _write_json(code_record_path(p), rec)
    return rec


def fold_for_group(group: str) -> str:
    """The fold whose boosters score a planted test group (section 6): "age_matched/<level>" -> "lolo_<level>";
    "plain/<level>" -> "all"; any other name raises (stage T's rings carry the age_matched names)."""
    kind, _, level = str(group).partition("/")
    if level not in LEVELS:
        raise ValueError(f"unknown planted group {group!r}")
    if kind == "age_matched":
        return f"lolo_{level}"
    if kind == "plain":
        return "all"
    raise ValueError(f"unknown planted group kind in {group!r}")


def half_of(src_ids) -> np.ndarray:
    """'A' or 'B' per row by a fixed hash of the citing work id (sha256 of the id's text, low bit of its first byte)."""
    ids = pd.Series(np.asarray(src_ids)).astype(str)
    uniq = ids.unique()
    half = {u: "A" if hashlib.sha256(u.encode("utf-8")).digest()[0] % 2 == 0 else "B" for u in uniq}
    return ids.map(half).to_numpy(dtype=object)


def make_mask(works: pd.DataFrame, labels: pd.DataFrame, *, expected=None) -> np.ndarray:
    """The work ids of choice 3, defined as source_check counted the 1,353: slice works with a DOI and
    is_retracted_oa true whose normalised DOI is not in the label list. Raises ValueError when the count differs from
    `expected` (the yaml's mask_expected_count; the dry run passes its own)."""
    w = works.dropna(subset=["doi_norm"]).drop_duplicates("work_id")
    label_dois = set(labels["doi_norm"].dropna().astype(str))
    lab = w["doi_norm"].astype(str).isin(label_dois).to_numpy()
    flag = w["is_retracted_oa"].fillna(False).astype(bool).to_numpy()
    ids = np.sort(w.loc[~lab & flag, "work_id"].astype(str).to_numpy())
    if expected is not None and len(ids) != int(expected):
        raise ValueError(f"make_mask: {len(ids)} works, expected {expected}")
    return ids


def nthread_from_probe(probes: dict, cfg: dict) -> int:
    """K3f's rule: nthread for every final fit from K3a's probe fit at final size (seconds in probes["fit_s"])."""
    rule = cfg["fit"]["nthread_rule"]
    return int(rule["nthread"]) if float(probes["fit_s"]) > 60.0 * float(rule["probe_minutes_above"]) \
        else int(cfg["fit"]["nthread"])


# ----------------------------------------------------------------------------- inputs of the fitting phases


def fit_inputs(spec: dict) -> dict:
    """Load the allow-listed inputs of a fitting phase (section 7.4, ruling R25). spec keys: FIT_INPUT_KEYS only
    (phase, tables {r: path}, truth {r: path}, cartels {r: path}, event_labels path, mask_work_ids path, config (a dict
    or the yaml path), out_dir (the learner root), tgn_seed (default 0)). Raises ValueError on another key, on a
    table path outside out_dir (or outside out_dir/seed_<k>/ for tgn_seed k > 0, and inside a seed folder for seed 0),
    on a table row with split != "val", and on a table whose code record differs from the installed feature code.
    Returns the loaded frames, the labels cut to the tables' event ids, the mask as a frozenset and tables_sha
    {str(r): {"path", "sha256"}} (paths relative to out_dir)."""
    extra = set(spec) - set(FIT_INPUT_KEYS)
    if extra:
        raise ValueError(f"fit_inputs: keys {sorted(extra)} are not on the allow-list {FIT_INPUT_KEYS}")
    phase = spec.get("phase")
    if phase not in FIT_PHASES:
        raise ValueError(f"fit_inputs: phase {phase!r} is not a fitting phase {FIT_PHASES}")
    out = Path(spec["out_dir"]).resolve()
    k = int(spec.get("tgn_seed", 0) or 0)
    root = out / f"seed_{k}" if k else out
    cfg = spec["config"] if isinstance(spec["config"], dict) else _load_yaml(spec["config"])
    installed = code_record(installed_root())
    tables, tables_sha, ids = {}, {}, []
    for r, path in sorted(spec["tables"].items()):
        p = Path(path).resolve()
        try:
            rel_root = p.relative_to(root)
        except ValueError:
            raise ValueError(f"fit_inputs: table {p} lies outside {root}") from None
        if k == 0 and rel_root.parts and rel_root.parts[0].startswith("seed_"):
            raise ValueError(f"fit_inputs: table {p} lies outside the seed-0 tables (in a seed folder)")
        rp = code_record_path(p)
        if not rp.exists():
            raise ValueError(f"fit_inputs: table {p} has no code record beside it")
        rec = _read_json(rp)
        if rec != installed:
            bad = sorted(f for f in CODE_FILES if rec.get(f) != installed.get(f))
            raise ValueError(f"fit_inputs: table {p} was built by other code than the installed one ({bad})")
        t = pd.read_parquet(p)
        if (t["split"].to_numpy() != "val").any():
            raise ValueError(f"fit_inputs: table {p} holds a row whose split is not 'val'")
        tables[int(r)] = t
        tables_sha[str(int(r))] = {"path": _rel(p, out), "sha256": _bytes_sha(p)}
        ids.append(t["event_id"].to_numpy(dtype=np.int64))
    truth = {int(r): pd.read_parquet(p) for r, p in spec["truth"].items()}
    cartels = {int(r): pd.read_parquet(p) for r, p in spec["cartels"].items()}
    if set(truth) != set(tables) or set(cartels) != set(tables):
        raise ValueError("fit_inputs: tables, truth and cartels must name the same streams")
    labels = pd.read_parquet(spec["event_labels"])
    all_ids = np.unique(np.concatenate(ids)) if ids else np.zeros(0, np.int64)
    labels = labels[labels["event_id"].isin(all_ids)].reset_index(drop=True)
    mask = frozenset(pd.read_parquet(spec["mask_work_ids"])["work_id"].astype(str))
    return {"phase": phase, "tables": tables, "truth": truth, "cartels": cartels, "event_labels": labels,
            "mask_work_ids": mask, "config": cfg, "out_dir": out, "tgn_seed": k, "tables_sha": tables_sha,
            "mask_sha256": _bytes_sha(spec["mask_work_ids"])}


def _fit_settings(cfg: dict, nthread=None) -> dict:
    f = cfg["fit"]
    return {"seed": int(f["seed"]), "nthread": int(f["nthread"] if nthread is None else nthread),
            "params": {k: v for k, v in f["params"].items()}, "num_boost_round": int(f["num_boost_round"])}


def _shares(cfg, targets):
    w = cfg["weights"]
    return {"ring": float(w["ring"]), "real": float(w["real"])} if len(targets) == 2 \
        else {targets[0]: float(w["single_target"])}


def _frame(inputs, cfg, row, fold, streams=None, tables=None):
    fs, targets = ROWS[row]
    tabs = tables if tables is not None else inputs["tables"]
    use = sorted(tabs) if streams is None else list(streams)
    return train.training_frame({r: tabs[r] for r in use}, inputs["truth"], inputs["event_labels"],
                                cartels=inputs["cartels"], levels=FOLDS[fold], targets=targets,
                                mask_work_ids=inputs["mask_work_ids"], shares=_shares(cfg, targets)), fs


# ----------------------------------------------------------------------------- rehearsal and control (K3a)


def _natural_mask(tab, truth, labels, mask_ids):
    ids = tab["event_id"].to_numpy(dtype=np.int64)
    planted = np.isin(ids, truth["event_id"].to_numpy(dtype=np.int64))
    pos = np.isin(ids, labels.loc[labels["label"] == 1, "event_id"].to_numpy(dtype=np.int64))
    scored = (tab["split"].to_numpy() == "val") & ~tab["cold_start"].to_numpy(dtype=bool)
    m = {str(w) for w in mask_ids}
    masked = (tab["src_id"].astype(str).isin(m) | tab["dst_id"].astype(str).isin(m)).to_numpy() if m \
        else np.zeros(len(tab), bool)
    return planted, pos, scored, masked


def rehearsal_sets(inputs: dict, cfg: dict, fold: str, *, row="learner_full"):
    """(fit frame, read rows) of one leave-one-level-out fold of the rehearsal (section 7.4 step 1, ruling R1).
    Fit: the planted rows and the half-A natural rows (by half_of of the citing work) of every learning stream but the
    last, through train.training_frame with the fold's kept levels. Read: the last stream's scored planted rows of the
    held-out level (y = 1) against its scored half-B natural rows whose cited work is a slice work (y = 0), with the
    retraction-positive and masked rows taken out. No event id is both fitted and read."""
    if fold not in FOLDS or fold == "all":
        raise ValueError(f"rehearsal_sets: {fold!r} is not a leave-one-level-out fold")
    streams = sorted(inputs["tables"])
    if len(streams) < 2:
        raise ValueError("the rehearsal needs at least two learning streams")
    *fitted, last = streams
    tabs = {}
    for r in fitted:
        t = inputs["tables"][r]
        planted = t["event_id"].isin(inputs["truth"][r]["event_id"]).to_numpy()
        tabs[r] = t[planted | (half_of(t["src_id"]) == "A")]
    frame, _ = _frame(inputs, cfg, row, fold, streams=fitted, tables=tabs)
    t = inputs["tables"][last]
    tr = inputs["truth"][last]
    level = fold.split("_", 1)[1]
    planted, pos, scored, masked = _natural_mask(t, tr, inputs["event_labels"], inputs["mask_work_ids"])
    held = t["event_id"].isin(tr.loc[tr["group"] == f"age_matched/{level}", "event_id"]).to_numpy()
    neg = ~planted & ~pos & ~masked & scored & (half_of(t["src_id"]) == "B") & t["dst_in_slice"].to_numpy(bool)
    read = t[(held & scored) | neg].copy()
    read["y"] = held[(held & scored) | neg].astype(np.int64)
    return frame, read


def rehearsal(inputs: dict, cfg: dict) -> dict:
    """{row: {level: AUROC}} for the rehearsal rows learner_full and learner_cheap, per leave-one-level-out fold
    (section 7.4 step 1). Fits are thrown away."""
    from citecurv.eval.metrics import ranking_metrics

    fs = _fit_settings(cfg)
    out = {}
    for row in REHEARSAL_ROWS:
        out[row] = {}
        for fold in ("lolo_blatant", "lolo_moderate", "lolo_subtle"):
            frame, read = rehearsal_sets(inputs, cfg, fold, row=row)
            feats = FEATURE_SETS[ROWS[row][0]]
            booster = train.fit(frame, feats, **fs)
            s = train.score(booster, read, feats, part="val").set_index("event_id")["score"]
            y = read["y"].to_numpy()
            out[row][fold.split("_", 1)[1]] = float(ranking_metrics(s.reindex(read["event_id"]).to_numpy(), y)["auroc"])
    return out


def _flag_pool(inputs):
    streams = sorted(inputs["tables"])
    t = inputs["tables"][streams[0]]
    planted, pos, scored, masked = _natural_mask(t, inputs["truth"][streams[0]], inputs["event_labels"],
                                                 inputs["mask_work_ids"])
    n_flag = int((planted & scored & t["event_id"].isin(
        inputs["truth"][streams[0]].loc[inputs["truth"][streams[0]]["group"].astype(str).str.startswith(
            "age_matched/"), "event_id"]).to_numpy()).sum())
    pool = np.sort(t.loc[~planted & ~pos & ~masked & scored, "event_id"].to_numpy(dtype=np.int64))
    return pool, n_flag


def shuffled_flags(inputs: dict, *, n_shuffles: int, seed: int = 0) -> list:
    """Per shuffle, n_flag natural scored validation event ids drawn at random (n_flag = the scored age-matched
    planted rows of the first learning stream); the streams share their natural rows, so the ids are the same in
    every stream (section 7.4 step 2)."""
    pool, n_flag = _flag_pool(inputs)
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(pool, size=min(n_flag, len(pool)), replace=False)) for _ in range(int(n_shuffles))]


def control_sets(inputs: dict, flags) -> tuple:
    """(fit frame, read rows) of one shuffle: learner_full's features on the half-A natural rows of every learning
    stream but the last with the flag as target (planted, retraction-positive and masked rows dropped; positives
    weighted to the negatives' total), read on the last stream's half-B natural rows."""
    streams = sorted(inputs["tables"])
    *fitted, last = streams
    flag = set(np.asarray(flags).tolist())
    feats = list(FEATURE_SETS["full"])

    def rows(r, half):
        t = inputs["tables"][r]
        planted, pos, scored, masked = _natural_mask(t, inputs["truth"][r], inputs["event_labels"],
                                                     inputs["mask_work_ids"])
        keep = ~planted & ~pos & ~masked & scored & (half_of(t["src_id"]) == half)
        f = t.loc[keep, ["event_id", "src_id", "split", "cold_start", *feats]].copy()
        f.insert(1, "r", int(r))
        f["y"] = f["event_id"].isin(flag).astype(np.int64)
        return f

    fit_frame = pd.concat([rows(r, "A") for r in fitted], ignore_index=True)
    n_pos, n_neg = int(fit_frame["y"].sum()), int((fit_frame["y"] == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("control_sets: a shuffle left no flagged or no unflagged fitted row")
    fit_frame["w"] = np.where(fit_frame["y"] == 1, n_neg / n_pos, 1.0)
    return fit_frame, rows(last, "B")


def shuffled_truth_control(inputs: dict, cfg: dict, *, n_shuffles: int = 20, seed: int = 0) -> dict:
    """The shuffled-truth control of section 7.4 step 2: the AUROC of a random flag per shuffle; mean and standard
    error (the standard deviation of the values over the square root of their number)."""
    from citecurv.eval.metrics import ranking_metrics

    fs = _fit_settings(cfg)
    feats = FEATURE_SETS["full"]
    values = []
    flags = shuffled_flags(inputs, n_shuffles=n_shuffles, seed=seed)
    for f in flags:
        fit_frame, read = control_sets(inputs, f)
        booster = train.fit(fit_frame, feats, **fs)
        s = train.score(booster, read, feats, part="val").set_index("event_id")["score"]
        values.append(float(ranking_metrics(s.reindex(read["event_id"]).to_numpy(), read["y"].to_numpy())["auroc"]))
    v = np.asarray(values)
    return {"values": values, "mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1
            else float("nan"), "n_flag": int(len(flags[0])) if flags else 0, "n_shuffles": int(n_shuffles)}


def alarms(rehearsal_out: dict, control_out: dict, cfg: dict) -> list:
    """The three alarms of section 7.4 step 1 and 2, one dict per alarm (name, row, level, value). Only the rehearsal
    rows are read."""
    rules = cfg["alarms"]
    out = []

    def bad(v):  # a level the rehearsal could not read (None or NaN) is an alarm too (review B1)
        return v is None or not np.isfinite(float(v))

    for name, test in (("a", lambda v: v > float(rules["a"]["above"])), ("b", lambda v: v < float(rules["b"]["below"]))):
        row = rules[name]["row"]
        got = rehearsal_out.get(row) or {}
        for level in LEVELS:
            v = got.get(level)
            if bad(v) or test(float(v)):
                out.append({"name": name, "row": row, "level": level, "value": None if v is None else float(v)})
    m, se = float(control_out["mean"]), float(control_out["se"])
    c = rules["c"]
    if not (abs(m - float(c["center"])) <= float(c["n_se"]) * se):  # a NaN standard error raises the alarm too
        out.append({"name": "c", "row": "shuffled_truth_control", "level": None, "value": m, "se": se})
    return out


def _yaml_without_stage_t(repo_root) -> str:
    cfg = _load_yaml(Path(repo_root) / YAML)
    cfg.pop("stage_t", None)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def rehearsal_record(repo_root) -> dict:
    """The code a rehearsal ran with: the sha256 of every pinned code file and of the yaml without its stage_t block
    (ruling R33: that block is set after K3a and the rehearsal reads none of it)."""
    root = Path(repo_root)
    return {"code": {rel: file_sha256(root / rel) for rel in PINNED_FILES if rel != YAML},
            "yaml_without_stage_t": _yaml_without_stage_t(root)}


def write_rehearsal(out_dir, repo_root, rehearsal_out: dict, control_out: dict, alarms_out: list) -> dict:
    """rehearsal.json (AUROCs and the code record), control.json and alarm.json (the list, empty when no alarm)."""
    out = Path(out_dir)
    rec = {"written_at": _now(), "aurocs": rehearsal_out, "record": rehearsal_record(repo_root)}
    _write_json(out / "rehearsal.json", rec)
    _write_json(out / "control.json", control_out)
    _write_json(out / "alarm.json", list(alarms_out))
    return rec


# ----------------------------------------------------------------------------- fits and the freeze (K3f)


def _posthoc_files(out: Path) -> list:
    found = []
    for p in out.glob("freeze_posthoc_*.json"):
        m = re.fullmatch(r"freeze_posthoc_(\d+)\.json", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return [p for _, p in sorted(found)]


def _booster_dir(out: Path) -> Path:
    if (out / "opened.json").exists():
        if not (out / "posthoc_ack.json").exists():
            raise ValueError("fit_all: opened.json exists and no post hoc freeze is acknowledged (posthoc_ack.json)")
        return out / f"posthoc_{len(_posthoc_files(out)) + 1}" / "boosters"
    return out / "boosters"


def _save_booster(booster, path: Path, out: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    return {"path": _rel(path, out), "sha256": _bytes_sha(path)}


def fit_all(inputs: dict, cfg: dict, out_dir, *, nthread: int) -> dict:
    """Every final booster: ROWS x FOLDS, then LOSO_ROW per fold with each learning stream left out. Returns
    {name: {path (relative to out_dir), sha256, streams, n_rows}}. Raises when opened.json exists and no post hoc
    freeze is acknowledged; under one, the boosters go to posthoc_<n>/boosters/."""
    out = Path(out_dir)
    bdir = _booster_dir(out)
    fs = _fit_settings(cfg, nthread)
    streams = sorted(inputs["tables"])
    result = {}
    for row in ROWS:
        for fold in FOLDS:
            frame, fset = _frame(inputs, cfg, row, fold)
            b = train.fit(frame, FEATURE_SETS[fset], **fs)
            name = f"{row}__{fold}"
            result[name] = {**_save_booster(b, bdir / f"{name}.json", out), "streams": streams, "n_rows": len(frame)}
    for fold in FOLDS:
        for r in streams:
            use = [s for s in streams if s != r]
            frame, fset = _frame(inputs, cfg, LOSO_ROW, fold, streams=use)
            b = train.fit(frame, FEATURE_SETS[fset], **fs)
            name = f"{LOSO_ROW}__{fold}__without_{r}"
            result[name] = {**_save_booster(b, bdir / f"{name}.json", out), "streams": use, "n_rows": len(frame)}
    return result


def _versions() -> dict:
    out = {}
    for lib in ("xgboost", "numpy", "pandas"):
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            out[lib] = None
    return out


def _stage_t_record(out: Path, repo_root: Path, st: dict) -> dict:
    rec = {"status": st.get("status")}
    if st.get("status") == "frozen":
        gen, man = st.get("generator"), out / "t" / "manifest_T0.json"
        if not gen or not (repo_root / gen).exists() or not man.exists():
            raise ValueError("stage_t.status is 'frozen' but its generator module or t/manifest_T0.json is missing")
        rec.update(generator=gen, generator_sha256=file_sha256(repo_root / gen), manifest_sha256=_bytes_sha(man))
    return rec


def _acked(alarm: dict, acks: list) -> bool:
    return any(a.get("name") == alarm.get("name") and a.get("level") == alarm.get("level")
               and all(str(a.get(k) or "").strip() for k in ("date", "words", "reason")) for a in acks)


def freeze_refusals(out_dir, repo_root, *, alarm_ack=None, post_hoc: bool = False) -> tuple:
    """The refusals of section 7.4 step 5, read before any final fit (review C4) and again by write_freeze. Raises
    ValueError when: opened.json exists and post_hoc is False; post_hoc is True without opened.json or without
    posthoc_ack.json; alarm.json holds an alarm without an entry in alarm_ack (default: alarm_ack.json); rehearsal.json
    is missing or was made with other pinned code or another yaml outside its stage_t block; stage_t.status is not one
    of STAGE_T_STATUSES. Returns (alarms, acks, the yaml's stage_t block)."""
    out, root = Path(out_dir), Path(repo_root)
    opened = (out / "opened.json").exists()
    if post_hoc:
        if not opened:
            raise ValueError("a post hoc freeze is only for a change after the opening (opened.json is missing)")
        if not (out / "posthoc_ack.json").exists():
            raise ValueError("a post hoc freeze needs posthoc_ack.json (dated, Maor's words, the reason)")
    elif opened:
        raise ValueError("the test period was opened (opened.json exists): only a flagged post hoc freeze is allowed")
    alarm_list = _read_json(out / "alarm.json") if (out / "alarm.json").exists() else []
    acks = alarm_ack if alarm_ack is not None else (
        _read_json(out / "alarm_ack.json") if (out / "alarm_ack.json").exists() else [])
    open_alarms = [a for a in alarm_list if not _acked(a, acks)]
    if open_alarms:
        raise ValueError(f"an alarm has no entry in alarm_ack.json: {open_alarms}")
    if not (out / "rehearsal.json").exists():
        raise ValueError("the code was not rehearsed (rehearsal.json is missing): run K3a or K3r first")
    if _read_json(out / "rehearsal.json").get("record") != rehearsal_record(root):
        raise ValueError("the rehearsal ran on other pinned code or another yaml than the files installed now: "
                         "run K3r (re-entry) first")
    st = _load_yaml(root / YAML).get("stage_t") or {}
    if st.get("status") not in STAGE_T_STATUSES:
        raise ValueError(f"stage_t.status is {st.get('status')!r}, not one of {STAGE_T_STATUSES}")
    return alarm_list, acks, st


def write_freeze(out_dir, repo_root, boosters: dict, *, nthread: int, tables_sha: dict, alarm_ack=None,
                 post_hoc: bool = False) -> dict:
    """The freeze of section 7.4 step 5. Refuses (ValueError) when: opened.json exists and post_hoc is False; post_hoc
    is True without opened.json or without posthoc_ack.json; alarm.json holds an alarm without an entry in alarm_ack
    (default: alarm_ack.json); rehearsal.json is missing or was made with other pinned code or another yaml outside its
    stage_t block; stage_t.status is not one of STAGE_T_STATUSES. Writes freeze.json (an earlier freeze.json is kept
    as freeze_superseded_<n>.json) or, post hoc, freeze_posthoc_<n>.json. The clean-tree check is the caller's
    (report.run_learner phase "freeze")."""
    out, root = Path(out_dir), Path(repo_root)
    alarm_list, acks, st = freeze_refusals(out, root, alarm_ack=alarm_ack, post_hoc=post_hoc)
    for name, info in boosters.items():
        if _bytes_sha(out / info["path"]) != info["sha256"]:
            raise ValueError(f"booster {name} changed between its fit and the freeze")
    freeze = {"written_at": _now(), "post_hoc": bool(post_hoc),
              "pinned": {rel: file_sha256(root / rel) for rel in PINNED_FILES},
              "boosters": {n: {"path": v["path"], "sha256": v["sha256"], "streams": v.get("streams")}
                           for n, v in boosters.items()},
              "tables": tables_sha, "mask_work_ids": {"path": "mask_work_ids.parquet",
                                                       "sha256": _bytes_sha(out / "mask_work_ids.parquet")},
              "nthread": int(nthread), "versions": _versions(), "alarm_ack": acks if alarm_list else acks,
              "alarms": alarm_list, "stage_t": _stage_t_record(out, root, st)}
    if post_hoc:
        freeze["posthoc_ack"] = _read_json(out / "posthoc_ack.json")
        name = f"freeze_posthoc_{len(_posthoc_files(out)) + 1}.json"
    else:
        name = "freeze.json"
        if (out / name).exists():
            n = 1
            while (out / f"freeze_superseded_{n}.json").exists():
                n += 1
            (out / name).rename(out / f"freeze_superseded_{n}.json")
    _write_json(out / name, freeze)
    return {**freeze, "file": name}


def _active_freeze(out: Path) -> tuple:
    posthoc = _posthoc_files(out)
    if posthoc:
        if not (out / "posthoc_ack.json").exists():
            raise ValueError(f"{posthoc[-1].name} exists without posthoc_ack.json: nothing runs")
        return posthoc[-1], _read_json(posthoc[-1])
    if not (out / "freeze.json").exists():
        raise ValueError("no freeze.json: the learner was not frozen (K3f)")
    return out / "freeze.json", _read_json(out / "freeze.json")


def check_freeze(out_dir, repo_root) -> dict:
    """Recompute every hash of the active freeze file (freeze.json, or the latest freeze_posthoc_<n>.json, accepted
    only with posthoc_ack.json): the pinned files, the boosters, mask_work_ids.parquet, the learning tables when they
    are present, and the stage T files when stage_t.status is "frozen". Raises ValueError on any difference."""
    out, root = Path(out_dir), Path(repo_root)
    path, fr = _active_freeze(out)
    diffs = []
    for rel, want in fr["pinned"].items():
        if not (root / rel).exists() or file_sha256(root / rel) != want:
            diffs.append(rel)
    for name, info in fr["boosters"].items():
        p = out / info["path"]
        if not p.exists() or _bytes_sha(p) != info["sha256"]:
            diffs.append(f"booster {name}")
    m = out / fr["mask_work_ids"]["path"]
    if not m.exists() or _bytes_sha(m) != fr["mask_work_ids"]["sha256"]:
        diffs.append("mask_work_ids.parquet")
    for r, info in fr["tables"].items():
        p = out / info["path"]
        if p.exists() and _bytes_sha(p) != info["sha256"]:
            diffs.append(f"table of stream {r}")
    cfg = _load_yaml(root / YAML)
    st = cfg.get("stage_t") or {}
    if st.get("status") != fr["stage_t"].get("status"):
        diffs.append("stage_t.status")
    elif st.get("status") == "frozen":
        gen = root / fr["stage_t"]["generator"]
        if not gen.exists() or file_sha256(gen) != fr["stage_t"]["generator_sha256"]:
            diffs.append("stage T generator")
        man = out / "t" / "manifest_T0.json"
        if not man.exists() or _bytes_sha(man) != fr["stage_t"]["manifest_sha256"]:
            diffs.append("stage T manifest_T0.json")
    if diffs:
        raise ValueError(f"check_freeze: {diffs} differs from {path.name}")
    return {"status": "PASS", "freeze_file": path.name, "post_hoc": bool(fr.get("post_hoc")),
            "freeze_sha256": _bytes_sha(path), "nthread": fr["nthread"], "versions": fr.get("versions"),
            "versions_now": _versions()}


def mark_opened(out_dir, *, stage: str, commit: str) -> None:
    """opened.json: written immediately before the first frozen booster is applied to a test-stream table; a later
    stage's opening is appended to its list."""
    p = Path(out_dir) / "opened.json"
    rec = _read_json(p) if p.exists() else {"openings": []}
    rec["openings"].append({"stage": stage, "commit": commit, "at": _now()})
    _write_json(p, rec)


def load_booster(out_dir, row: str, fold: str, *, left_out=None, tgn_seed: int = 0):
    """An xgboost.Booster listed in the active freeze file (tgn_seed 0) or in freeze_seed_<k>.json; refuses a booster
    that is not listed there ("not frozen") or whose file's sha256 differs."""
    import xgboost as xgb

    out = Path(out_dir)
    name = f"{row}__{fold}" + (f"__without_{left_out}" if left_out is not None else "")
    if int(tgn_seed):
        p = out / f"freeze_seed_{int(tgn_seed)}.json"
        if not p.exists():
            raise ValueError(f"load_booster: {p.name} is missing")
        listing = _read_json(p)["boosters"]
    else:
        listing = _active_freeze(out)[1]["boosters"]
    if name not in listing:
        raise ValueError(f"load_booster: {name} is not frozen")
    path = out / listing[name]["path"]
    if _bytes_sha(path) != listing[name]["sha256"]:
        raise ValueError(f"load_booster: the sha256 of {path.name} differs from the frozen one")
    b = xgb.Booster()
    b.load_model(str(path))
    return b


# ----------------------------------------------------------------------------- further TGN seeds (stage S)


def _col_diff(a: pd.Series, b: pd.Series) -> float:
    x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    nan_x, nan_y = np.isnan(x), np.isnan(y)
    if (nan_x != nan_y).any():
        return float("inf")
    d = np.abs(x[~nan_x] - y[~nan_y])
    return float(d.max()) if d.size else 0.0


def seed_tables_differ_only_by_tgn(seed0_table: pd.DataFrame, seedk_table: pd.DataFrame, *, tol: float,
                                   component_tol) -> dict:
    """Gate (ruling R28): the seed-k table holds the seed-0 table's rows (event ids, order, split, cold flags); the
    thirteen columns no pipeline component feeds agree within tol; s_geom and s_temp within component_tol (a number
    or {column: number}, the cross-host tolerance of Task 7); only s_embed and s_curvdyn may move."""
    from citecurv.pipeline import gate

    diffs = {}
    keys_same = (len(seed0_table) == len(seedk_table)
                 and np.array_equal(seed0_table["event_id"].to_numpy(), seedk_table["event_id"].to_numpy())
                 and np.array_equal(seed0_table["split"].to_numpy(), seedk_table["split"].to_numpy())
                 and np.array_equal(seed0_table["cold_start"].to_numpy(), seedk_table["cold_start"].to_numpy()))
    if not keys_same:
        return gate(False, {"rows": "the two tables hold other rows"}, "seed-k table rows equal seed 0's")
    a, b = seed0_table.reset_index(drop=True), seedk_table.reset_index(drop=True)
    for col in SEED_FIXED_COLUMNS:
        d = _col_diff(a[col], b[col])
        if d > tol:
            diffs[col] = d
    for col in SEED_COMPONENT_COLUMNS:
        lim = component_tol[col] if isinstance(component_tol, dict) else component_tol
        d = _col_diff(a[col], b[col])
        if d > float(lim):
            diffs[col] = d
    return gate(not diffs, {"differs": diffs},
                "a seed-k table differs from seed 0's only in s_embed and s_curvdyn (13 columns within tol, s_geom "
                "and s_temp within the cross-host tolerance)")


def fit_seed(inputs: dict, cfg: dict, out_dir, repo_root, *, k: int, component_tol) -> dict:
    """Phase fit_seed (section 7.4 step 8): check_freeze first; every seed-k learning table against the pinned
    seed-0 table (seed_tables_differ_only_by_tgn; a FAIL raises); ROWS x FOLDS fitted with the frozen nthread into
    seed_<k>/boosters/; freeze_seed_<k>.json. Allowed after the opening (the recipe is pinned)."""
    out, k = Path(out_dir), int(k)
    if k < 1 or int(inputs["tgn_seed"]) != k:
        raise ValueError(f"fit_seed: the inputs are of TGN seed {inputs['tgn_seed']}, not {k}")
    chk = check_freeze(out, repo_root)
    fr = _active_freeze(out)[1]
    if sorted(str(r) for r in inputs["tables"]) != sorted(fr["tables"]):
        raise ValueError(f"fit_seed: the seed-{k} streams {sorted(inputs['tables'])} are not the frozen learning "
                         f"streams {sorted(fr['tables'])}")
    for r, table in inputs["tables"].items():
        seed0 = pd.read_parquet(out / fr["tables"][str(r)]["path"])
        g = seed_tables_differ_only_by_tgn(seed0, table, tol=1e-12, component_tol=component_tol)
        if g["status"] != "PASS":
            raise ValueError(f"fit_seed: stream {r}'s seed-{k} table differs from seed 0's beyond the TGN columns: "
                             f"{g['value']}")
    fs = _fit_settings(cfg, fr["nthread"])
    bdir = out / f"seed_{k}" / "boosters"
    boosters = {}
    for row in ROWS:
        for fold in FOLDS:
            frame, fset = _frame(inputs, cfg, row, fold)
            b = train.fit(frame, FEATURE_SETS[fset], **fs)
            boosters[f"{row}__{fold}"] = _save_booster(b, bdir / f"{row}__{fold}.json", out)
    rec = {"written_at": _now(), "k": k, "boosters": boosters, "tables": inputs["tables_sha"],
           "nthread": int(fr["nthread"]), "freeze_file": chk["freeze_file"], "freeze_sha256": chk["freeze_sha256"]}
    _write_json(out / f"freeze_seed_{k}.json", rec)
    return rec


def check_seed_freeze(out_dir, k: int) -> dict:
    """Recompute the hashes of freeze_seed_<k>.json's boosters; raises ValueError on a missing file or a difference."""
    out = Path(out_dir)
    p = out / f"freeze_seed_{int(k)}.json"
    if not p.exists():
        raise ValueError(f"check_seed_freeze: {p.name} is missing")
    fr = _read_json(p)
    diffs = [n for n, v in fr["boosters"].items()
             if not (out / v["path"]).exists() or _bytes_sha(out / v["path"]) != v["sha256"]]
    diffs += [f"table of stream {r}" for r, v in fr["tables"].items()
              if not (out / v["path"]).exists() or _bytes_sha(out / v["path"]) != v["sha256"]]
    apath = _active_freeze(out)[0]
    if fr.get("freeze_file") != apath.name or fr.get("freeze_sha256") != _bytes_sha(apath):
        diffs.append(f"the freeze it was made under ({fr.get('freeze_file')}) is not the active one")
    if diffs:
        raise ValueError(f"check_seed_freeze: {diffs} differs from {p.name}")
    return {"status": "PASS", "file": p.name, "n_boosters": len(fr["boosters"])}


# ----------------------------------------------------------------------------- stage T


def _stage_t_files(out: Path, repo_root: Path, st: dict) -> tuple:
    gen, man = st.get("generator"), out / "t" / "manifest_T0.json"
    if not gen or not (repo_root / gen).exists():
        raise ValueError("stage T: the generator module named in the yaml is missing")
    if not man.exists():
        raise ValueError("stage T: t/manifest_T0.json is missing")
    return file_sha256(repo_root / gen), _bytes_sha(man)


def check_stage_t(out_dir, repo_root, cfg: dict) -> dict:
    """Stage T's guard (section 12b): raises when the status is "withdrawn"; with "frozen" the generator module and
    t/manifest_T0.json must match freeze.json; with "deferred" they must match t/freeze_t.json, which must exist."""
    out, root = Path(out_dir), Path(repo_root)
    st = cfg["stage_t"]
    status = st.get("status")
    if status == "withdrawn":
        raise ValueError("stage T is withdrawn: it does not run in this form")
    if status == "frozen":
        want = _active_freeze(out)[1]["stage_t"]
    elif status == "deferred":
        p = out / "t" / "freeze_t.json"
        if not p.exists():
            raise ValueError("stage T is deferred and t/freeze_t.json is missing (cell T0 writes it)")
        want = _read_json(p)
    else:
        raise ValueError(f"stage T: status {status!r} is not one of {STAGE_T_STATUSES}")
    gen_sha, man_sha = _stage_t_files(out, root, st)
    if gen_sha != want.get("generator_sha256"):
        raise ValueError("stage T: the generator module differs from its frozen sha256")
    if man_sha != want.get("manifest_sha256"):
        raise ValueError("stage T: manifest_T0.json differs from its frozen sha256")
    return {"status": "PASS", "stage_t_status": status}


def write_stage_t_freeze(out_dir, repo_root, cfg: dict) -> dict:
    """t/freeze_t.json for the status "deferred" only (written by T0 before any model scores a stage T stream)."""
    st = cfg["stage_t"]
    if st.get("status") != "deferred":
        raise ValueError(f"write_stage_t_freeze is for the status 'deferred' only, not {st.get('status')!r}")
    out = Path(out_dir)
    gen_sha, man_sha = _stage_t_files(out, Path(repo_root), st)
    rec = {"written_at": _now(), "status": "deferred", "generator": st["generator"], "generator_sha256": gen_sha,
           "manifest_sha256": man_sha,
           "label": "its generator was designed after the first result was known"}
    _write_json(out / "t" / "freeze_t.json", rec)
    return rec


# ----------------------------------------------------------------------------- reading rules (section 7.3, 12b)


def _holds0(c) -> bool:
    return float(c["lo"]) <= 0.0 <= float(c["hi"])


def better_than(intervals: dict, *, levels_needed: int = 2) -> str:
    """One comparison on one metric, {level: {point, lo, hi}} (claim 3: {clustering: ...}): "established" when the
    lower bound is above 0 on at least levels_needed keys and every point is positive; "contradicted" when the upper
    bound is below 0 on at least levels_needed keys; else "not established"."""
    if len(intervals) != 3:
        raise ValueError(f"better_than needs the three levels (or the three clusterings), got {sorted(intervals)}")
    cells = list(intervals.values())
    if sum(float(c["lo"]) > 0 for c in cells) >= levels_needed and all(float(c["point"]) > 0 for c in cells):
        return "established"
    if sum(float(c["hi"]) < 0 for c in cells) >= levels_needed:
        return "contradicted"
    return "not established"


def claim_outcome(by_comparator, *, levels_needed: int = 2) -> dict:
    """The three outcomes of section 7.3 (ruling R6) over a claim's comparators {comparator: intervals}; None gives
    "not testable" (claim 3 below the unseen-identities floor)."""
    if by_comparator is None:
        return {"outcome": "not testable", "failed": [], "contradicted_by": []}
    if not by_comparator:
        raise ValueError("claim_outcome: a claim without any comparator")
    per = {c: better_than(iv, levels_needed=levels_needed) for c, iv in by_comparator.items()}
    contradicted = [c for c, o in per.items() if o == "contradicted"]
    failed = [c for c, o in per.items() if o != "established"]
    outcome = "contradicted" if contradicted else ("established" if not failed else "not established")
    return {"outcome": outcome, "failed": failed, "contradicted_by": contradicted, "per_comparator": per}


def share_reading(upper: dict, lower: dict) -> str:
    """The four ordered cases of section 7.3 for a share bracket: "adds" (the lower bound's comparison passes the
    better-than rule), "null" (the upper bound's interval holds 0 on every level), "better_without" (the upper
    bound's interval lies wholly below 0 on at least two levels), else "not_established"."""
    if len(upper) != 3:
        raise ValueError(f"share_reading needs the three levels, got {sorted(upper)}")
    if better_than(lower) == "established":
        return "adds"
    if all(_holds0(c) for c in upper.values()):
        return "null"
    if sum(float(c["hi"]) < 0 for c in upper.values()) >= 2:
        return "better_without"
    return "not_established"


def seed_stability(first: dict, points_by_seed: dict, *, levels_needed: int = 2) -> dict:
    """Stage S (section 12b, ruling R6). first: {comparator: intervals} on seed 0; points_by_seed: {seed:
    {comparator: {level: point}}}. For a claim established on seed 0: "not stable across TGN trainings" when a point
    lies below the lower bound of seed 0's interval of that cell (a key seed 0 does not have, as claim 3's single
    point, is read against the lowest of seed 0's lower bounds), else "stable"; otherwise "not applicable". The count
    of cells whose sign differs from seed 0 is description only."""
    outcome0 = claim_outcome(first, levels_needed=levels_needed)["outcome"]
    breaking, n_cells, n_sign = [], 0, 0
    for seed in sorted(points_by_seed):
        for comp, pts in points_by_seed[seed].items():
            f = first[comp]
            for level, point in pts.items():
                n_cells += 1
                bound = float(f[level]["lo"]) if level in f else min(float(c["lo"]) for c in f.values())
                if level in f and np.sign(point) != np.sign(float(f[level]["point"])):
                    n_sign += 1
                if float(point) < bound:
                    breaking.append({"seed": seed, "comparator": comp, "level": level, "point": float(point),
                                     "bound": bound})
    if outcome0 != "established":
        stability = "not applicable"
    else:
        stability = "not stable across TGN trainings" if breaking else "stable"
    return {"outcome_seed0": outcome0, "stability": stability, "breaking": breaking if outcome0 == "established"
            else [], "n_sign_differs": n_sign, "n_cells": n_cells}


def stage_u_reading(first: dict, fresh: dict, pooled: dict) -> dict:
    """Stage U (section 12b, ruling R20) for claims 1 and 2: the three outcomes side by side, and only when the first
    test's outcome is established the flag "consistent" (no comparator contradicted on the fresh realisations, and
    the fresh point positive in every cell whose first-test lower bound was above 0), with the cells that break it."""
    res = {"first": claim_outcome(first), "fresh": claim_outcome(fresh), "pooled": claim_outcome(pooled)}
    breaking = []
    if res["first"]["outcome"] == "established":
        for comp in res["fresh"]["contradicted_by"]:
            breaking.append({"comparator": comp, "level": None, "reason": "contradicted on the fresh realisations"})
        for comp, iv in first.items():
            for level, c in iv.items():
                if float(c["lo"]) > 0 and float(fresh[comp][level]["point"]) <= 0:
                    breaking.append({"comparator": comp, "level": level, "reason": "fresh point not positive"})
        res["consistent"] = not breaking
    else:
        res["consistent"] = None
    res["breaking"] = breaking
    return res


# ----------------------------------------------------------------------------- the matched reading (rule v2)
#
# Stage T's replacement (fixed in writing on 2026-12-22, before any method's matched score was computed; checked on
# the first test's rows at 8cef36d: coverage 0.863 / 0.823 / 0.848, every gate passed). Each scored planted test row
# of an age-matched level is compared with 100 natural rows of its own stream: the W = ceil(0.05 N) natural rows just
# younger and the W just older in cited age (rows of its own age in neither side), and in each side the 25 nearest
# below and the 25 nearest at or above its text cosine, all within 0.01. Natural rows: the scored test rows of the
# primary view (cited work a slice work), retraction-labelled rows dropped, with a finite cosine and age.

MATCHED_READING = {"window_frac": 0.05, "quad": 25, "caliper": 0.01, "coverage_min": 2 / 3, "min_rows": 40,
                   "min_cartels": 5, "age_floor": 0.04, "age_se_mult": 2.5, "n_draws": 1000, "seed": 0}
MATCHED_REASONS = ("no_cosine", "no_age", "younger_below", "younger_above", "older_below", "older_above")
MATCHED_BY_CONSTRUCTION = ("text_cosine", "dst_age")    # "set by the matching, not a result"
MATCHED_FIRST_ONLY = "first test only; not blind for the stored methods; fresh and pooled readings follow at stage U"
MATCHED_NOT_CHECKED = "not checked: the fresh reading cannot be read"


def matched_sets(nat_cos, nat_age, plant_cos, plant_age, cfg=None, *, nat_ids) -> tuple:
    """(sets, reason): sets[i] holds 4 * quad indices into the natural arrays in the order younger-below,
    younger-above, older-below, older-above (-1 everywhere when row i is not covered); reason[i] is "covered" or the
    first reason of MATCHED_REASONS. Natural rows sort by (age, event id) and, inside a side, by (cosine, event id)."""
    cfg = MATCHED_READING if cfg is None else cfg
    nat_cos, nat_age = np.asarray(nat_cos, dtype=float), np.asarray(nat_age, dtype=float)
    plant_cos, plant_age = np.asarray(plant_cos, dtype=float), np.asarray(plant_age, dtype=float)
    nat_ids = np.asarray(nat_ids)
    q, cal = int(cfg["quad"]), float(cfg["caliper"])
    pool = np.flatnonzero(np.isfinite(nat_cos) & np.isfinite(nat_age))
    o = pool[np.lexsort((nat_ids[pool], nat_age[pool]))]
    a_s = nat_age[o]
    w = int(np.ceil(float(cfg["window_frac"]) * len(o)))
    sets = np.full((len(plant_cos), 4 * q), -1, dtype=np.int64)
    reason = np.array(["covered"] * len(plant_cos), dtype=object)
    reason[~np.isfinite(plant_cos)] = "no_cosine"
    reason[np.isfinite(plant_cos) & ~np.isfinite(plant_age)] = "no_age"
    for i in np.flatnonzero(reason == "covered"):
        c, a = plant_cos[i], plant_age[i]
        lo, hi = int(np.searchsorted(a_s, a, "left")), int(np.searchsorted(a_s, a, "right"))
        got = []
        for side, idx in (("younger", o[max(0, lo - w):lo]), ("older", o[hi:hi + w])):
            idx = idx[np.lexsort((nat_ids[idx], nat_cos[idx]))]
            cs = nat_cos[idx]
            d = cs - c
            j = int(np.searchsorted(cs, c, "left"))
            if j < q or d[j - q] < -cal:
                reason[i] = f"{side}_below"
                break
            if len(idx) - j < q or d[j + q - 1] > cal:
                reason[i] = f"{side}_above"
                break
            got += [idx[j - q:j], idx[j:j + q]]
        if reason[i] == "covered":
            sets[i] = np.concatenate(got)
    return sets, reason


def matched_u(sets, nat_score, plant_score) -> np.ndarray:
    """u(p) = (rows of p's set scored below p + half the ties) / set size, for the covered rows (sets[:, 0] >= 0).
    NaN scores rank last, as inject_run.clustered_auroc: they take the lowest finite score of the stream minus 1."""
    nat, plant = np.asarray(nat_score, dtype=float), np.asarray(plant_score, dtype=float)
    both = np.r_[nat, plant]
    fin = np.isfinite(both)
    low = (np.min(both[fin]) - 1.0) if fin.any() else 0.0
    nat, plant = np.where(np.isfinite(nat), nat, low), np.where(np.isfinite(plant), plant, low)
    sets = np.asarray(sets)
    ok = sets[:, 0] >= 0
    if not ok.any():
        return np.zeros(0)
    m = nat[sets[ok]]
    p = plant[ok][:, None]
    return ((m < p).sum(1) + 0.5 * (m == p).sum(1)) / m.shape[1]


def matched_mean(values, clusters, cfg=None) -> tuple:
    """(mean, se, lo, hi) of per-row values with whole clusters resampled (n_draws, seed; the arithmetic of
    inject_run.clustered_auroc); se, lo and hi are None with fewer than 2 clusters, everything None without rows."""
    cfg = MATCHED_READING if cfg is None else cfg
    v = np.asarray(values, dtype=float)
    if not len(v):
        return None, None, None, None
    labs, inv = np.unique(np.asarray(clusters), return_inverse=True)
    if len(labs) < 2:
        return float(v.mean()), None, None, None
    s, k = np.bincount(inv, weights=v), np.bincount(inv).astype(float)
    idx = np.random.default_rng(int(cfg["seed"])).integers(0, len(labs), size=(int(cfg["n_draws"]), len(labs)))
    b = s[idx].sum(axis=1) / k[idx].sum(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(v.mean()), float(b.std(ddof=1)), float(lo), float(hi)


def _per_stream(*args):
    """Each argument as a list of per-realisation arrays (a single array is one realisation)."""
    first = args[0]
    if isinstance(first, (list, tuple)):
        return [list(a) for a in args]
    return [[a] for a in args]


def matched_delta(sets, nat_a, nat_b, plant_a, plant_b, clusters, cfg=None) -> dict:
    """M - M': the mean over covered planted rows of u_M(p) - u_M'(p), rows pooled over the realisations (each
    argument one array, or a list with one array per realisation; clusters: one label per planted row), with the
    cluster bootstrap; the sets are held fixed. Returns point, lo, hi, se, n_rows, n_clusters."""
    cfg = MATCHED_READING if cfg is None else cfg
    sets, nat_a, nat_b, plant_a, plant_b, clusters = _per_stream(sets, nat_a, nat_b, plant_a, plant_b, clusters)
    d, cl = [], []
    for s, na_, nb_, pa_, pb_, c in zip(sets, nat_a, nat_b, plant_a, plant_b, clusters):
        ok = np.asarray(s)[:, 0] >= 0
        d.append(matched_u(s, na_, pa_) - matched_u(s, nb_, pb_))
        cl.append(np.asarray(c).astype(str)[ok])
    d, cl = np.concatenate(d) if d else np.zeros(0), np.concatenate(cl) if cl else np.zeros(0, str)
    point, se, lo, hi = matched_mean(d, cl, cfg)
    return {"point": point, "lo": lo, "hi": hi, "se": se, "n_rows": int(len(d)), "n_clusters": int(len(set(cl)))}


def _z(nat_cos, nat_age, plant_cos, plant_age):
    ok = np.isfinite(nat_cos) & np.isfinite(nat_age)
    mc, sc = float(np.mean(nat_cos[ok])), float(np.std(nat_cos[ok]))
    la_n, la_p = np.log(np.maximum(nat_age, 1.0)), np.log(np.maximum(plant_age, 1.0))
    ma, sa = float(np.mean(la_n[ok])), float(np.std(la_n[ok]))
    return (mc - nat_cos) / sc, (mc - plant_cos) / sc, (ma - la_n) / sa, (ma - la_p) / sa


def matched_gates(level_stats: dict, cfg=None) -> tuple:
    """(passes, reason) of one level: gate 1 coverage, gate 2 counts, gate 3 the two mixed scores of text and age
    each within max(age_floor, age_se_mult * SE) of 0.5; the first gate that fails names the reason."""
    cfg = MATCHED_READING if cfg is None else cfg
    if not float(level_stats["coverage"]) >= float(cfg["coverage_min"]):
        return False, "coverage"
    if int(level_stats["n_covered"]) < int(cfg["min_rows"]) or int(level_stats["n_cartels"]) < int(cfg["min_cartels"]):
        return False, "counts"
    for k in ("mix_plus", "mix_minus"):
        m, se = level_stats[k]["mean_u"], level_stats[k]["se"]
        if m is None or se is None:
            return False, "age and text"
        if abs(float(m) - 0.5) > max(float(cfg["age_floor"]), float(cfg["age_se_mult"]) * float(se)):
            return False, "age and text"
    return True, None


def matched_level(streams: list, cfg=None) -> dict:
    """One level pooled over its realisations. streams: [{sets, reason, nat_cos, nat_age, plant_cos, plant_age,
    clusters}] (clusters: one label per planted row). Counts, reasons, coverage, cartels, the age reading (exactly 0.5
    by construction: any other value raises ValueError, a code fault), the two mixed scores z_text + z_age and
    z_text - z_age (z on the stream's natural rows with a finite cosine and age) with their SE, natural rows used, and
    the gate as [passes, reason]."""
    cfg = MATCHED_READING if cfg is None else cfg
    n_pl, reasons, age_u, plus, minus, cl, used = 0, {r: 0 for r in MATCHED_REASONS}, [], [], [], [], 0
    for s in streams:
        sets, reason = np.asarray(s["sets"]), np.asarray(s["reason"])
        nc, na = np.asarray(s["nat_cos"], dtype=float), np.asarray(s["nat_age"], dtype=float)
        pc, pa = np.asarray(s["plant_cos"], dtype=float), np.asarray(s["plant_age"], dtype=float)
        n_pl += len(reason)
        for r in MATCHED_REASONS:
            reasons[r] += int((reason == r).sum())
        ok = sets[:, 0] >= 0 if len(sets) else np.zeros(0, bool)
        if not ok.any():
            continue
        zt_n, zt_p, za_n, za_p = _z(nc, na, pc, pa)
        age_u.append(matched_u(sets, -na, -pa))
        plus.append(matched_u(sets, zt_n + za_n, zt_p + za_p))
        minus.append(matched_u(sets, zt_n - za_n, zt_p - za_p))
        cl.append(np.asarray(s["clusters"]).astype(str)[ok])
        used += int(len(np.unique(sets[ok])))
    age = np.concatenate(age_u) if age_u else np.zeros(0)
    if len(age) and not np.all(age == 0.5):
        raise ValueError(f"matched_level: the age reading is not exactly 0.5 (mean {float(age.mean())!r}): code fault")
    cl = np.concatenate(cl) if cl else np.zeros(0, str)
    n_cov = int(len(age))
    out = {"n_planted": int(n_pl), "n_covered": n_cov, "coverage": n_cov / n_pl if n_pl else 0.0,
           "n_cartels": int(len(set(cl))), "reasons": reasons, "age_u": 0.5 if n_cov else None,
           "natural_rows_used": used}
    for k, parts in (("mix_plus", plus), ("mix_minus", minus)):
        mean, se, _, _ = matched_mean(np.concatenate(parts) if parts else np.zeros(0), cl, cfg)
        out[k] = {"mean_u": mean, "se": se}
    out["gate"] = list(matched_gates(out, cfg))
    return out


def _matched_one(rd) -> dict:
    if rd is None:
        return {"present": False, "readable": False, "why": "not computed"}
    bad = [f"{lv}: {rd['levels'][lv]['gate'][1]}" for lv in LEVELS
           if lv in rd["levels"] and not rd["levels"][lv]["gate"][0]]
    bad += [f"{lv}: no planted rows" for lv in LEVELS if lv not in rd["levels"]]
    if bad:
        why = "cannot be read: " + "; ".join(bad)
        return {"present": True, "readable": False, "why": why, "claims": {c: why for c in rd["claims"]},
                "shares": {b: why for b in rd["shares"]}}
    return {"present": True, "readable": True,
            "claims": {c: claim_outcome(iv) for c, iv in rd["claims"].items()},
            "shares": {b: share_reading(s["upper"], s["lower"]) for b, s in rd["shares"].items()}}


def matched_reading(first, fresh, pooled, cfg=None) -> dict:
    """The matched reading's cases (stage U's rule, ruling R20, with gates). Each reading is None (not computed) or
    {levels: {level: matched_level(...)}, claims: {claim: {comparator: {level: {point, lo, hi}}}}, shares: {block:
    {upper, lower}}}. A reading is readable when all three levels pass their gates. Evidence against a claim: only a
    CONTRADICTED outcome on a readable fresh or pooled reading. The flag "consistent", per claim, only when the first
    test's outcome is ESTABLISHED: True or False against a readable fresh reading, else MATCHED_NOT_CHECKED. With no
    fresh and no pooled reading the result carries the label MATCHED_FIRST_ONLY. Nothing raises on a missing reading."""
    res = {"first": _matched_one(first), "fresh": _matched_one(fresh), "pooled": _matched_one(pooled)}
    res["evidence_against"] = [f"{c} ({name})" for name in ("fresh", "pooled") if res[name]["readable"]
                               for c, o in res[name]["claims"].items() if o["outcome"] == "contradicted"]
    res["consistent"], res["breaking"] = {}, {}
    claims = (first or {}).get("claims") or {}
    for c in claims:
        f = res["first"]
        if not (f["readable"] and f["claims"][c]["outcome"] == "established"):
            res["consistent"][c], res["breaking"][c] = None, []
            continue
        if not res["fresh"]["readable"]:
            res["consistent"][c], res["breaking"][c] = MATCHED_NOT_CHECKED, []
            continue
        breaking = [{"comparator": m, "level": None, "reason": "contradicted on the fresh realisations"}
                    for m in res["fresh"]["claims"][c]["contradicted_by"]]
        for m, iv in claims[c].items():
            for lv, cell in iv.items():
                if float(cell["lo"]) > 0 and float(fresh["claims"][c][m][lv]["point"]) <= 0:
                    breaking.append({"comparator": m, "level": lv, "reason": "fresh point not positive"})
        res["consistent"][c], res["breaking"][c] = not breaking, breaking
    if fresh is None and pooled is None:
        res["label"] = MATCHED_FIRST_ONLY
    return res
