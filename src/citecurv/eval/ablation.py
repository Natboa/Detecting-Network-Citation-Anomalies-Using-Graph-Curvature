"""Variant x seed run matrix and results tables regenerated from run artifacts (tasks S4.3, S4.6).

VARIANTS: the ablation cells of book 4.2.1 / plan S4.3 plus the learned-combiner extra cell (L13). Each spec
fixes what the pipeline (``citecurv.pipeline.run_pipeline``) does for that cell:

==============  ==========================================================================================
cell            meaning
==============  ==========================================================================================
full            closed-form directed ORC for every event (curvature mode "closed", component variant "orc_dir":
                s_geom = -z(orc_dir), one-sided; option A, Maor 2026-11-26); all four components; calibrated
                fixed weights. Until 2026-11-26 `full` was the plan formulation, now the cell `plan_full`.
no_curvature    no curvature stage at all; s_geom and s_curvdyn off. Also serves as the "de-curvatured own
                model" baseline (plan S4.4).
forman_only     Forman screen only, no ORC escalation; s_geom = |z_F|, s_curvdyn target F.
ollivier_only   ORC on a seeded uniform random sample of the size of the screen's escalated set
                (components.matched_random_escalation); Forman values never read.
no_temporal     no TGN memory (s_embed static_cosine, static endpoint vectors for s_curvdyn) and, by default,
                s_temp off as well (pipeline.no_temporal_drop_s_temp; decision D11, PROVISIONAL).
full_learned    full components, LearnedCombiner (logistic head on the z-scores) instead of fixed weights.
plan_full       record cell outside the matrix: the plan formulation (Forman screen + ORC escalation,
                s_geom = max(|z_F|, |z_ORC|)), the `full` of the C3 run of 2026-11-25.
==============  ==========================================================================================

Run artifacts: ``<out_dir>/runs/<variant>_<seed>/`` holds metrics.json, config.json (the resolved run
configuration with its config_hash), scores.parquet, weights.json, zstats.json, thresholds.json. Baselines and
sanity checks write the same metrics.json layout (``write_run``) with ``kind`` "baseline", "control" or
"sanity", so one reader regenerates every table.

``tables(source)`` reads every metrics.json under a folder (or a compact bundle written by ``write_bundle``)
and returns all results tables as DataFrames; ``python -m citecurv.eval.ablation --tables SRC --out DIR`` writes
them as CSV plus one markdown file (plan S4.6: no hand-edited numbers anywhere).

Leak argument: this module reads finished metrics and configurations only; nothing it computes feeds back into
any score.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VariantSpec:
    """What the pipeline does for one ablation cell."""

    name: str
    component_variant: str   # value for scoring.components.score_events(variant=...)
    curvature: str           # "screen+orc" | "screen" | "random+orc" | "none"
    temporal_encoder: bool   # True: TGN outputs are used when given; False: static embeddings only
    drop_s_temp: bool | None  # True/False, or None = follow pipeline.no_temporal_drop_s_temp
    combiner: str            # "calibrated" (fixed weights, calibrated on val) | "learned"
    description: str
    # the cold-start score's components for this cell (None = scoring.cold_start_components of the config); set by
    # the injection track's cold2 cells (plan 2026-11-29, G25) and outside run_config_hash's variant_spec part
    cold_start_components: tuple | None = None

    def as_dict(self) -> dict:
        return asdict(self)


VARIANTS = {
    "full": VariantSpec("full", "orc_dir", "closed", True, False, "calibrated",
                        "closed-form directed ORC for every event (one-sided s_geom), all four components, "
                        "calibrated weights (option A, 2026-11-26)"),
    "no_curvature": VariantSpec("no_curvature", "no_curvature", "none", True, False, "calibrated",
                                "no curvature anywhere: s_geom and s_curvdyn off, no screen, no ORC"),
    "forman_only": VariantSpec("forman_only", "forman_only", "screen", True, False, "calibrated",
                               "Forman screen only, no ORC escalation"),
    "ollivier_only": VariantSpec("ollivier_only", "ollivier_only", "random+orc", True, False, "calibrated",
                                 "ORC on a random sample at the screen's escalation rate; Forman never read"),
    "no_temporal": VariantSpec("no_temporal", "orc_dir", "closed", False, None, "calibrated",
                               "no TGN memory (static embeddings); s_temp off unless the D11 flag says otherwise; "
                               "closed-form directed ORC"),
    "full_learned": VariantSpec("full_learned", "orc_dir", "closed", True, False, "learned",
                                "full components, logistic head instead of calibrated fixed weights (L13)"),
    "plan_full": VariantSpec("plan_full", "full", "screen+orc", True, False, "calibrated",
                             "the plan formulation of `full` before 2026-11-26: Forman screen + ORC escalation, "
                             "s_geom = max(|z_F|, |z_ORC|); kept for tests and records, not in the matrix"),
    # injection track only (plan 2026-11-29, G25): a cold-start score with and without curvature, so a curvature
    # delta exists on cold planted citations; the main score is the full / no_curvature one
    "full_cold2": VariantSpec("full_cold2", "orc_dir", "closed", True, False, "calibrated",
                              "as full; cold-start score from s_embed and s_geom (injection track, G25)",
                              cold_start_components=("s_embed", "s_geom")),
    "no_curvature_cold2": VariantSpec("no_curvature_cold2", "no_curvature", "none", True, False, "calibrated",
                                      "as no_curvature; cold-start score from s_embed (injection track, G25)",
                                      cold_start_components=("s_embed",)),
}
ABLATION_VARIANTS = ("full", "no_curvature", "forman_only", "ollivier_only", "no_temporal")
EXTRA_CELLS = ("full_learned", "full_cold2", "no_curvature_cold2")
COLD2_CELLS = ("full_cold2", "no_curvature_cold2")  # outside the ablation, curvature_delta and learned tables
RECORD_CELLS = ("plan_full",)  # runnable, outside the ablation table and the S4.3 matrix
# "report": derived records (eval.report_s43, eval.report_s45); "injection": one method on one planted-cartel
# realisation (eval.report_s45.injection_record)
KINDS = ("model", "baseline", "control", "sanity", "report", "injection")
# run groups with tables of their own (plan 2026-11-29): the injected streams' cells, their same-host base cells
# (shown only in the gates table) and the capped-subgraph records
TRACK_GROUPS = ("injection", "injection_base", "capped")
ALIAS_CELLS = ("no_temporal_keep_temp",)  # an S4.3 model cell stored under another name (report_s43 aliases)
CARTEL_GROUPS = tuple(f"{k}/{lv}" for k in ("plain", "age_matched") for lv in ("blatant", "moderate", "subtle"))


# ----------------------------------------------------------------- run artifacts


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, obj) -> Path:
    """JSON with sorted keys, NaN/inf as null, numpy values as Python values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_dir_name(method: str, seed: int) -> str:
    return f"{method}_{int(seed)}"


def write_run(run_dir, metrics: dict, config: dict | None = None) -> Path:
    """Write metrics.json (and config.json when given) into run_dir; returns run_dir.

    metrics must hold ``kind`` (one of KINDS), ``method`` and ``seed``; ``test`` is the evaluate() dict on the
    test events (or None), ``tags`` a dict (e.g. {"level": "moderate"}).
    """
    for key in ("kind", "method", "seed"):
        if key not in metrics:
            raise ValueError(f"metrics needs {key!r}")
    if metrics["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    run_dir = Path(run_dir)
    write_json(run_dir / "metrics.json", metrics)
    if config is not None:
        write_json(run_dir / "config.json", config)
    return run_dir


# ----------------------------------------------------------------- the matrix


def _finished(run_dir: Path):
    """metrics.json of a complete run folder, else None: every file listed under metrics["files"] must exist
    with the recorded size and sha256 (metrics.json is written last)."""
    import hashlib

    mpath = run_dir / "metrics.json"
    if not mpath.is_file():
        return None
    try:
        m = json.loads(mpath.read_text())
    except ValueError:
        return None
    files = m.get("files")
    if not files:
        return m if m.get("kind") != "model" else None
    for name, rec in files.items():
        p = run_dir / name
        if not p.is_file():
            return None
        data = p.read_bytes()
        if len(data) != rec.get("bytes") or hashlib.sha256(data).hexdigest() != rec.get("sha256"):
            return None
    return m


def run_matrix(variants, seeds, data, out_dir, *, cfg=None, orc_fn=None, tags=None, share_orc=True,
               orc_memo=None, callback=None, memos=None, resume=False, require_orc_memo=False, identity_data=None,
               **pipeline_kwargs) -> list[dict]:
    """Run every (variant, seed) cell and write ``out_dir/runs/<variant>_<seed>/``.

    data: mapping of run_pipeline inputs (events, works, embeddings, event_labels, cutoff, tgn_scores, ...)
    or a callable seed -> such a mapping (one data realisation per seed, as in the synthetic rehearsal).
    share_orc: one ORC memo per seed, shared by the variants of that seed (they see the same stream, so the
    cached ORC values are identical to recomputed ones). orc_memo: one memo used for every seed instead (the
    caller guarantees it belongs to the same stream, e.g. a rerun of one realisation in another setting).
    A per-seed EventStore (events plus pipeline_kwargs["context"]) is prebuilt only when orc_memo is None and
    require_orc_memo is off; otherwise a cell builds one itself only for ORC misses, or (require_orc_memo)
    raises pipeline.OrcMemoMiss. callback(result) receives each RunResult (to keep frames a caller needs).
    memos: optional dict that receives seed -> the ORC memo used for that seed (for follow-up runs on the same
    stream). resume: skip a cell whose folder is complete (all run files present with the sizes and hashes in
    its metrics.json) and whose config_hash, data_hash and commit tag equal this call's (pipeline.run_identity);
    an incomplete folder is rerun, another configuration, data or commit raises. identity_data: the inputs
    without TGN outputs, used for that check before data(seed) loads anything heavy. Returns the metrics dicts
    in run order.
    """
    import pandas as pd

    from citecurv.curvature import timeslice as ts_mod
    from citecurv.pipeline import run_identity, run_pipeline

    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variant(s) {unknown}")
    out = []
    for seed in seeds:
        d = None
        todo, kept = [], {}
        for v in variants:
            m = _finished(Path(out_dir) / "runs" / run_dir_name(v, seed)) if resume else None
            if m is None:
                todo.append(v)
                continue
            if identity_data is None and d is None:
                d = dict(data(seed) if callable(data) else data)
            ident = run_identity(identity_data if identity_data is not None else d, v, seed, cfg, tags,
                                 context=pipeline_kwargs.get("context"))
            stored = {"config_hash": m.get("config_hash"), "data_hash": m.get("data_hash"),
                      "commit": (m.get("tags") or {}).get("commit"), "context_hash": m.get("context_hash", "none")}
            for k in ("config_hash", "data_hash", "commit", "context_hash"):
                if stored[k] != ident[k]:
                    raise ValueError(f"resume: {run_dir_name(v, seed)} was computed with another {k.split('_')[0]} "
                                     f"({stored[k]!r}, now {ident[k]!r})")
            kept[v] = m
        if not todo:
            out.extend(kept[v] for v in variants)
            continue
        if d is None:
            d = dict(data(seed) if callable(data) else data)
        memo = orc_memo if orc_memo is not None else ({} if share_orc else None)
        if memos is not None and memo is not None:
            memos[seed] = memo
        store = None
        if orc_memo is None and not require_orc_memo and any(VARIANTS[v].curvature.endswith("orc") for v in todo):
            ctx = pipeline_kwargs.get("context")
            cols = ["src_id", "dst_id", "t"]
            rows = d["events"] if ctx is None else pd.concat([d["events"][cols], ctx[cols]], ignore_index=True)
            store = ts_mod.EventStore(rows)
        for v in variants:
            if v in kept:
                out.append(kept[v])
                continue
            res = run_pipeline(**d, variant=v, seed=seed, cfg=cfg, orc_fn=orc_fn,
                               out_dir=Path(out_dir) / "runs" / run_dir_name(v, seed), orc_memo=memo, store=store,
                               tags=tags, require_orc_memo=require_orc_memo, **pipeline_kwargs)
            out.append(res.metrics)
            if callback is not None:
                callback(res)
    return out


# ----------------------------------------------------------------- reading runs


BUNDLE_KEYS = ("kind", "method", "seed", "tags", "config_hash", "data_hash", "test", "test_n_pos_all",
               "test_n_pos_cold_start", "weights_source", "weights", "test_components", "test_top100_contribution",
               "test_views", "test_cold", "test_cold_views", "gates", "note",
               # derived records (eval.report_s43): fields the interval, view, control, ORC and shuffle tables read
               "comparison", "view", "delta", "lo", "hi", "per_key", "per_seed", "excludes_0", "n_pos", "n_rows",
               "n_clusters", "interval_method", "metric", "n_draws", "cold", "mask", "n_dropped", "n_pos_dropped",
               "inputs", "direction", "on_known", "on_cold", "n_nan_test", "nan_rule", "components",
               "auroc_interval", "n_escalated_test", "n_pos_with_orc", "n_pos_with_orc_via_src",
               "n_pos_with_orc_via_dst", "lossy_share", "src_cited_share", "n_errors",
               # S4.4 / S4.5 records (eval.report_s45, the capped-subgraph records)
               "method_kind", "groups", "family", "n_nan", "finite_rows", "scope", "realisations", "ks", "n_perm",
               "coupling_sign", "track", "status", "reweighted", "base_rate", "pooled_auroc", "gate")
EXTRA_GROUPS = ("tgn_extra", "repro")  # run groups reported outside the matrix tables


def load_records(source) -> list[dict]:
    """metrics dicts from a folder (every runs/<name>/metrics.json below it, sorted by path), a .jsonl bundle,
    or a list of dicts (returned as is)."""
    if isinstance(source, list):
        return source
    src = Path(source)
    if src.is_file():
        return [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not src.is_dir():
        raise FileNotFoundError(f"no run folder or bundle at {src}")
    # a cell run moved aside as <name>.otherhost.<n> (inject_run, rerun on another host) is kept on disk, not read
    paths = [p for p in sorted(src.rglob("metrics.json"))
             if p.parent.parent.name == "runs" and ".otherhost." not in p.parent.name]
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def _group(r) -> str:
    return str((r.get("tags") or {}).get("group", "matrix"))


def write_bundle(records, path) -> Path:
    """Compact one-line-per-run bundle, sorted for a stable diff. It keeps only what tables() reads: the
    per-component metrics of "full" model runs (the components table), and gate values with long lists
    replaced by "<n items>" (as the gates table prints them). tables(bundle) == tables(folder)."""
    rows = []
    for r in records:
        row = {k: r.get(k) for k in BUNDLE_KEYS if k in r}
        is_full = r.get("kind") == "model" and r.get("method") == "full"
        for key in ("test_components", "test_top100_contribution"):
            if key in row and not is_full:
                del row[key]
        if row.get("test_components"):
            row["test_components"] = {c: {k: v.get(k) for k in ("auroc", "ap")}
                                      for c, v in row["test_components"].items()}
        if row.get("test_top100_contribution"):
            row["test_top100_contribution"] = {k: row["test_top100_contribution"].get(k)
                                               for k in ("k", "n_pos", "mean_contribution")}
        if row.get("gates"):
            row["gates"] = {name: {**g, "value": {k: (f"<{len(v)} items>" if isinstance(v, list) and len(v) > 5
                                                      else v) for k, v in g["value"].items()}}
                            if isinstance(g.get("value"), dict) else g for name, g in row["gates"].items()}
        rows.append(row)
    rows.sort(key=lambda r: (_group(r), str((r.get("tags") or {}).get("level", "")), r["kind"], r["method"],
                             int(r["seed"])))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(_jsonable(r), sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


def collect_runs(source) -> pd.DataFrame:
    """One row per run: group, level, kind, method, seed, hashes, and the test metrics (recall@k added)."""
    rows = []
    for r in load_records(source):
        tags = r.get("tags") or {}
        test = r.get("test") or {}
        row = {"group": _group(r), "level": tags.get("level", ""), "kind": r["kind"],
               "method": r["method"], "seed": int(r["seed"]), "config_hash": r.get("config_hash"),
               "data_hash": r.get("data_hash"), "n_pos_all": r.get("test_n_pos_all"),
               "weights_source": r.get("weights_source")}
        for key, val in test.items():
            row[key] = np.nan if val is None else val
        n_pos = test.get("n_pos")
        for key in list(test):
            if key.startswith("found_at_"):
                k = key[len("found_at_"):]
                row[f"recall_at_{k}"] = (test[key] / n_pos) if n_pos else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # metric columns in sorted order (the order JSON-stored records give), so records with different test keys
    # (e.g. a capped record with another k) give the same columns whatever order they are read in
    lead = ["group", "level", "kind", "method", "seed", "config_hash", "data_hash", "n_pos_all", "weights_source"]
    df = df[lead + sorted(c for c in df.columns if c not in lead)]
    return df.sort_values(["group", "level", "kind", "method", "seed"], kind="mergesort").reset_index(drop=True)


# ----------------------------------------------------------------- tables


def _fmt(mean, sd, n, digits=3):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "n/a"
    if n > 1 and sd is not None and not math.isnan(sd):
        return f"{mean:.{digits}f} ± {sd:.{digits}f}"
    return f"{mean:.{digits}f}"


def _ms(values):
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan"), int(v.size)


LEVEL_ORDER = ("blatant", "moderate", "subtle", "clique")


def _level_rank(level):
    return (LEVEL_ORDER.index(level) if level in LEVEL_ORDER else len(LEVEL_ORDER), str(level))


def _key_rank(group, level):
    return (group != "matrix", str(group), _level_rank(level))


def _method_order(df):
    model = [v for v in VARIANTS if v in set(df["method"])]
    rest = sorted(set(df["method"]) - set(model))
    return model + rest


def _paired(df, method, ref, metric):
    a = df[df["method"] == method].set_index("seed")[metric]
    b = df[df["method"] == ref].set_index("seed")[metric]
    if not (a.index.is_unique and b.index.is_unique):
        raise ValueError(f"duplicate (method, seed) runs for {method!r} or {ref!r}")
    common = sorted(set(a.index) & set(b.index))
    return np.array([float(a[s]) - float(b[s]) for s in common]), common


METRIC_COLS = (("auroc", "AUROC"), ("ap", "AP"), ("p_at_100", "P@100"), ("recall_at_1000", "R@1000"))


def _summary_rows(df, methods, key):
    rows = []
    for m in methods:
        sub = df[df["method"] == m]
        if sub.empty:
            continue
        row = {**key, "method": m, "kind": sub["kind"].iloc[0], "n_seeds": int(sub["seed"].nunique()),
               "n_pos": round(float(sub["n_pos"].mean()), 1) if "n_pos" in sub else np.nan,
               "n": round(float(sub["n"].mean()), 1) if "n" in sub else np.nan}
        for col, label in METRIC_COLS:
            if col in sub:
                mean, sd, n = _ms(sub[col].tolist())
                row[label] = _fmt(mean, sd, n)
                row[f"_{col}_mean"] = mean
        rows.append(row)
    return rows


VIEW_ORDER = ("all", "citing_side", "cited_side", "per_citing_paper", "per_cited_paper")
VIEW_METRICS = (("auroc", "AUROC"), ("ap", "AP"), ("p_at_100", "P@100"))


def _label_view_rows(recs, key, method):
    """Rows of the label_views table for the runs of one method: the scored test events by label source and per
    paper next to their total (only when the run has views; the total alone is in the main table), then the
    cold-start test events, ranked by their own score, the same way (whenever the run has test_cold)."""
    rows = []
    for label, total_key, views_key, need in (("scored", "test", "test_views", "test_views"),
                                              ("cold-start", "test_cold", "test_cold_views", "test_cold")):
        use = [r for r in recs if r.get(need)]
        for view in VIEW_ORDER if use else ():
            dicts = [r.get(total_key) if view == "all" else (r.get(views_key) or {}).get(view) for r in use]
            dicts = [d for d in dicts if d]
            if not dicts:
                continue
            row = {**key, "method": method, "kind": use[0]["kind"], "rows": label, "view": view,
                   "n_seeds": len(dicts)}
            for col in ("n", "n_pos"):
                mean, _, n = _ms([d.get(col) for d in dicts])
                row[col] = round(mean, 1) if n else np.nan
            for col, name in VIEW_METRICS:
                mean, sd, n = _ms([d.get(col) for d in dicts])
                row[name] = _fmt(mean, sd, n)
            rows.append(row)
    return rows


def _compact(value, max_len=220):
    if isinstance(value, dict):
        value = {k: (f"<{len(v)} items>" if isinstance(v, list) and len(v) > 5 else v) for k, v in value.items()}
        text = json.dumps(_jsonable(value), sort_keys=True)
    else:
        text = str(value)
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def tables(source, *, control_method="dst_age") -> dict:
    """Every results table as {name: DataFrame}, regenerated from run artifacts only.

    source: folder of runs (runs/<name>/metrics.json files), a .jsonl bundle, or a list of metrics dicts.
    Rows are keyed by (group, level): group is the run setting (tags["group"], default "matrix"; e.g. a fixed-
    weights sensitivity setting) and level the data condition (tags["level"]). Tables: runs (long form), main
    (model vs baselines vs controls), label_views (per method: the test metrics by label source and per paper
    next to the total, and the cold-start rows on their own lines), ablation (variants with paired deltas vs
    full), curvature_delta (full
    minus no_curvature, book test iii), obviousness (recall@k of full per level, S4.5), learned_vs_fixed (L13),
    components (which component carries the signal in full), shuffle (timestamp-shuffle line), gates (sanity
    gates PASS/FAIL), extra (groups in EXTRA_GROUPS, e.g. the single TGN run). Paired deltas match runs by
    seed. Hidden helper columns starting with "_" hold unformatted means.

    S4.4 / S4.5 (plan 2026-11-29): the groups of TRACK_GROUPS, kind "injection" and the cold2 cells (COLD2_CELLS)
    stay out of main, label_views, ablation, curvature_delta, obviousness, components and learned_vs_fixed (the
    base cells of group "injection_base" appear in gates; every record stays in runs). New tables:
    injection_main (kind "injection" records, mean ± sd over realisations per method, planted group, view and row
    part), injection_delta, injection_papers, injection_confounds (report groups of eval.report_s45), capped
    (records of group "capped": tags.track, test = raw metrics on the subset rows, reweighted = {ap, p_at_<k>}
    re-weighted to the natural base rate, base_rate, status, optional groups {group: {test, reweighted}} and
    pooled_auroc "equal group weight"), baseline_intervals (interval records with a `family` or a method outside
    the model cells; ablation_intervals keeps the comparisons of two model cells). Tables built from derived
    records are sorted on their key columns, so a folder and its bundle give equal tables.
    """
    all_records = load_records(source)
    reports = [r for r in all_records if r.get("kind") == "report"]
    records = [r for r in all_records if r.get("kind") != "report"]
    runs = collect_runs(records)
    out = {"runs": runs}
    if runs.empty:
        return out
    intervals = _report_rows(reports, "interval")
    mat = runs[~runs["group"].isin(EXTRA_GROUPS + TRACK_GROUPS) & ~runs["kind"].isin(("sanity", "injection"))
               & ~runs["method"].isin(COLD2_CELLS)]
    keys = sorted(set(zip(mat["group"], mat["level"])), key=lambda k: _key_rank(*k))

    main, abl, delta, obv, lvf, comp, views = [], [], [], [], [], [], []
    for group, level in keys:
        key = {"group": group, "level": level}
        d = mat[(mat["group"] == group) & (mat["level"] == level)]
        in_key = [r for r in records if r["kind"] != "sanity" and _group(r) == group
                  and (r.get("tags") or {}).get("level", "") == level]
        for m in _method_order(d):
            views += _label_view_rows([r for r in in_key if r["method"] == m], key, m)
        others = [m for m in _method_order(d) if m not in VARIANTS]
        base = _summary_rows(d, others, key)
        base.sort(key=lambda r: -np.nan_to_num(r.get("_ap_mean", np.nan), nan=-1.0))
        lead = [m for m in ("full", "full_learned", "no_curvature") if m in set(d["method"])]
        main += _summary_rows(d, lead, key) + base

        for m in [v for v in VARIANTS if v in set(d["method"])]:
            row = _summary_rows(d, [m], key)[0]
            row["seed varies"] = SEED_VARIES.get(m, "")
            for col, label in (("ap", "ΔAP vs full"), ("auroc", "ΔAUROC vs full"), ("p_at_100", "ΔP@100 vs full")):
                if m == "full" or col not in d or "full" not in set(d["method"]):
                    row[label] = "" if m == "full" else "n/a"
                    continue
                diffs, _ = _paired(d, m, "full", col)
                mean, sd, n = _ms(diffs.tolist())
                row[label] = _fmt(mean, sd, n)
            abl.append(row)

        if {"full", "no_curvature"} <= set(d["method"]):
            f_runs = d[d["method"] == "full"]
            prevalence = float((f_runs["n_pos"] / f_runs["n"]).mean()) if {"n_pos", "n"} <= set(d) else np.nan
            chance = {"AP": f"{prevalence:.4f}", "AUROC": "0.500", "P@100": f"{prevalence:.4f}"}
            for col, label in (("ap", "AP"), ("auroc", "AUROC"), ("p_at_100", "P@100")):
                diffs, seeds = _paired(d, "full", "no_curvature", col)
                mean, sd, n = _ms(diffs.tolist())
                f_mean, f_sd, _ = _ms(d[d["method"] == "full"][col].tolist())
                c_mean, c_sd, _ = _ms(d[d["method"] == "no_curvature"][col].tolist())
                spread = np.nanmax([f_sd, c_sd]) if n > 1 else float("nan")
                same_sign = n > 1 and (np.all(diffs > 0) or np.all(diffs < 0))
                outside = bool(same_sign and abs(mean) > spread)
                iv = [r for r in intervals if r.get("comparison") == ["full", "no_curvature"] and r.get("seed") == -1
                      and r.get("view") == f"scored:{col}" and (r.get("tags") or {}).get("level", "") == level]
                delta.append({**key, "metric": label, "full": _fmt(f_mean, f_sd, n),
                              "no_curvature": _fmt(c_mean, c_sd, n), "delta (full - no_curv)": _fmt(mean, sd, n),
                              "per-seed deltas": ", ".join(f"s{s}: {x:+.4f}" for s, x in zip(seeds, diffs)),
                              "n_seeds": n, "chance level": chance[label],
                              "verdict": ("outside seed noise" if outside else "within seed noise") if n > 1
                              else "one seed: no noise estimate",
                              "interval verdict": _interval_verdict(iv[0]) if iv else "no interval",
                              "_delta_mean": mean, "_delta_sd": sd})

        if "full" in set(d["method"]):
            f = d[d["method"] == "full"]
            row = {**key, "n_seeds": int(f["seed"].nunique())}
            for col, label in (("n_pos", "positives scored"), ("n_pos_all", "positives incl. cold start")):
                if col in f:
                    row[label] = round(float(pd.to_numeric(f[col], errors="coerce").mean()), 1)
            for col, label in (("recall_at_100", "recall@100"), ("recall_at_1000", "recall@1000"),
                               ("auroc", "AUROC"), ("ap", "AP")):
                if col in f:
                    mean, sd, n = _ms(f[col].tolist())
                    row[label] = _fmt(mean, sd, n)
            c = d[d["method"] == control_method]
            if not c.empty and "recall_at_1000" in c:
                mean, sd, n = _ms(c["recall_at_1000"].tolist())
                row[f"recall@1000 {control_method}"] = _fmt(mean, sd, n)
            obv.append(row)

            recs = [r for r in records if r["kind"] == "model" and r["method"] == "full" and _group(r) == group
                    and (r.get("tags") or {}).get("level", "") == level]
            for c in ("s_embed", "s_geom", "s_temp", "s_curvdyn"):
                tc = [((r.get("test_components") or {}).get(c) or {}) for r in recs]
                contrib = [(((r.get("test_top100_contribution") or {}).get("mean_contribution") or {}).get(c))
                           for r in recs]
                w = [(r.get("weights") or {}).get(c) for r in recs]
                crow = {**key, "component": c, "n_seeds": len(recs)}
                for name, vals in (("weight", w), ("AUROC alone", [x.get("auroc") for x in tc]),
                                   ("AP alone", [x.get("ap") for x in tc]),
                                   ("mean w*z on top-100", contrib)):
                    mean, sd, n = _ms([v for v in vals if v is not None])
                    crow[name] = _fmt(mean, sd, n)
                comp.append(crow)

        for m in [x for x in sorted(set(d["method"])) if x.startswith("full_learned")]:
            row = {**key, "cell": m}
            for col, label in (("ap", "AP"), ("auroc", "AUROC")):
                f_mean, f_sd, n_f = _ms(d[d["method"] == "full"][col].tolist())
                l_mean, l_sd, n_l = _ms(d[d["method"] == m][col].tolist())
                diffs, _ = _paired(d, m, "full", col)
                mean, sd, n = _ms(diffs.tolist())
                row[f"{label} fixed (full)"] = _fmt(f_mean, f_sd, n_f)
                row[f"{label} learned"] = _fmt(l_mean, l_sd, n_l)
                row[f"Δ{label} learned - fixed"] = _fmt(mean, sd, n)
            lvf.append(row)

    out["main"] = pd.DataFrame(main)
    out["label_views"] = pd.DataFrame(views)
    out["ablation"] = pd.DataFrame(abl)
    out["curvature_delta"] = pd.DataFrame(delta)
    out["obviousness"] = pd.DataFrame(obv)
    out["learned_vs_fixed"] = pd.DataFrame(lvf)
    out["components"] = pd.DataFrame(comp)

    san = runs[runs["kind"] == "sanity"]
    shuf = []
    for group, level in sorted(set(zip(san["group"], san["level"])), key=lambda k: _key_rank(*k)):
        s = san[(san["group"] == group) & (san["level"] == level) & san["method"].str.startswith("shuffle")]
        f = mat[(mat["group"] == group) & (mat["level"] == level) & (mat["method"] == "full")]
        if s.empty:
            continue
        f = f[f["seed"].isin(s["seed"])]
        row = {"group": group, "level": level, "seeds": ",".join(str(x) for x in sorted(s["seed"].unique()))}
        for col, label in (("ap", "AP"), ("auroc", "AUROC"), ("p_at_100", "P@100")):
            fm, fs, fn = _ms(f[col].tolist())
            sm, ss, sn = _ms(s[col].tolist())
            row[f"{label} full"] = _fmt(fm, fs, fn)
            row[f"{label} shuffled"] = _fmt(sm, ss, sn)
        prev = (s["n_pos"] / s["n"]).mean()
        row["chance AP (prevalence)"] = f"{prev:.4f}"
        row["chance AUROC"] = "0.500"
        shuf.append(row)
    out["shuffle"] = pd.DataFrame(shuf)

    gates = []
    for r in records:
        for name, g in sorted((r.get("gates") or {}).items()):
            gates.append({"group": _group(r), "level": (r.get("tags") or {}).get("level", ""), "seed": r.get("seed"),
                          "gate": name, "status": g.get("status"), "value": _compact(g.get("value")),
                          "rule": g.get("rule", "")})
    cols = ["group", "level", "seed", "gate", "status", "value", "rule"]
    g = pd.DataFrame(gates, columns=cols)
    if not g.empty:
        g["_rank"] = [_key_rank(a, b) for a, b in zip(g["group"], g["level"])]
        g["_tie"] = [f"{s}|{v}|{ru}" for s, v, ru in zip(g["status"], g["value"], g["rule"])]
        g = g.sort_values(["gate", "_rank", "seed", "_tie"], kind="mergesort").drop(columns=["_rank", "_tie"])
    out["gates"] = g.reset_index(drop=True)

    extra = runs[runs["group"].isin(EXTRA_GROUPS)]
    rows = []
    for (group, level, method), sub in extra.groupby(["group", "level", "method"], sort=True):
        row = {"group": group, "level": level, "method": method, "kind": sub["kind"].iloc[0],
               "n_seeds": int(sub["seed"].nunique()), "n_pos": float(sub["n_pos"].mean()) if "n_pos" in sub else None}
        for col, label in METRIC_COLS:
            if col in sub:
                mean, sd, n = _ms(sub[col].tolist())
                row[label] = _fmt(mean, sd, n)
        rows.append(row)
    out["extra"] = pd.DataFrame(rows)

    # S4.3 derived records (eval.report_s43); every row says whether its inputs changed since it was written
    iv_cols = ["level", "comparison", "view", "seed", "delta", "lo", "hi", "cluster", "excludes 0", "n_pos"]

    def iv_row(r):
        return {"level": (r.get("tags") or {}).get("level", ""), "comparison": r["method"], "view": r.get("view"),
                "seed": "pooled" if r.get("seed") == -1 else r.get("seed"), "delta": r.get("delta"),
                "lo": r.get("lo"), "hi": r.get("hi"), "cluster": _widest_key(r),
                "excludes 0": bool(r.get("excludes_0")), "n_pos": r.get("n_pos")}

    out["ablation_intervals"] = _sorted_frame(
        [{**iv_row(r), "stale": _stale(r)} for r in intervals if not _baseline_interval(r)], iv_cols + ["stale"],
        ["level", "comparison", "view", "seed"])
    out["baseline_intervals"] = _sorted_frame(
        [{**iv_row(r), "family": r.get("family"), "n_nan": r.get("n_nan"), "stale": _stale(r)}
         for r in intervals if _baseline_interval(r)], iv_cols + ["family", "n_nan", "stale"],
        ["level", "comparison", "view", "seed"])
    out["ablation_views"] = _sorted_frame([
        {"level": (r.get("tags") or {}).get("level", ""), "mask": r.get("mask"), "method": r["method"],
         "seed": r["seed"], "AP": (r.get("test") or {}).get("ap"), "AUROC": (r.get("test") or {}).get("auroc"),
         "n_dropped": r.get("n_dropped"), "n_pos_dropped": r.get("n_pos_dropped"), "note": r.get("note"),
         "stale": _stale(r)} for r in _report_rows(reports, "masked_view")], None, ["level", "mask", "method", "seed"])
    out["orc_coverage"] = _sorted_frame([
        {"level": (r.get("tags") or {}).get("level", ""), "method": r["method"], "seed": r["seed"],
         **{k: r.get(k) for k in ("n_escalated_test", "n_pos_with_orc", "n_pos_with_orc_via_src",
                                  "n_pos_with_orc_via_dst", "lossy_share", "src_cited_share", "n_errors")},
         "stale": _stale(r)} for r in _report_rows(reports, "orc_coverage")], None, ["level", "method", "seed"])
    out["shuffle_components"] = _sorted_frame([
        {"seed": r["seed"], "component": c, "AUROC base": (v.get("base") or {}).get("auroc"),
         "AUROC shuffled": (v.get("shuffled") or {}).get("auroc"), "AP base": (v.get("base") or {}).get("ap"),
         "AP shuffled": (v.get("shuffled") or {}).get("ap"), "stale": _stale(r)}
        for r in _report_rows(reports, "shuffle_components") for c, v in (r.get("components") or {}).items()],
        None, ["seed", "component"])
    out["controls"] = _sorted_frame([
        {"group": _group(r), "level": (r.get("tags") or {}).get("level", ""), "control": r["method"],
         "seed": r["seed"], "direction": r.get("direction"), "AP": (r.get("test") or {}).get("ap"),
         "AUROC": (r.get("test") or {}).get("auroc"),
         "AP known refs": ((r.get("on_known") or {}).get("control") or {}).get("ap"),
         "AP full known refs": ((r.get("on_known") or {}).get("full") or {}).get("ap"),
         "AP cold": ((r.get("on_cold") or {}).get("control") or {}).get("ap"),
         "AP full cold (total_cold)": ((r.get("on_cold") or {}).get("full") or {}).get("ap")}
        for r in records if r.get("kind") == "control" and "direction" in r], None, ["group", "level", "control", "seed"])
    out.update(_injection_tables(all_records, records, reports))
    return out


# ----------------------------------------------------------------- S4.4 / S4.5 tables (plan 2026-11-29)


def _sort_key(x):
    if isinstance(x, bool) or x is None:
        return (2, str(x))
    if isinstance(x, (int, float, np.integer, np.floating)) and not (isinstance(x, float) and math.isnan(x)):
        return (0, float(x))
    return (1, str(x))


def _sorted_frame(rows, columns, keys) -> pd.DataFrame:
    """DataFrame of rows sorted on `keys` (mixed types allowed), so the table does not depend on record order."""
    df = pd.DataFrame(rows, columns=columns) if columns is not None else pd.DataFrame(rows)
    if df.empty:
        return df
    order = sorted(range(len(df)), key=lambda i: tuple(_sort_key(df[k].iat[i]) for k in keys if k in df))
    return df.iloc[order].reset_index(drop=True)


def _baseline_interval(r) -> bool:
    """An interval against a baseline or control (eval.report_s45.real_track_records marks them with `family`), or
    one naming a method outside the model cells; ablation_intervals keeps the rest."""
    if r.get("family") is not None:
        return True
    return not all(m in VARIANTS or m in ALIAS_CELLS for m in (r.get("comparison") or []))


def _group_rank(g):
    return (CARTEL_GROUPS.index(g) if g in CARTEL_GROUPS else len(CARTEL_GROUPS), str(g))


def _method_rank(m):
    names = list(VARIANTS)
    return (names.index(m) if m in names else len(names), str(m))


def _num(x):
    return np.nan if x is None else float(x)


def _injection_tables(all_records, records, reports) -> dict:
    out = {}
    long = []
    for r in records:
        if r.get("kind") != "injection":
            continue
        tags = r.get("tags") or {}
        for g, ge in (r.get("groups") or {}).items():
            for part, key in (("scored", "views"), ("cold", "cold")):
                for view, vv in (ge.get(key) or {}).items():
                    test = vv.get("test") or {}
                    hit = vv.get("cartels_hit_at_1000") or {}
                    long.append({"method": r["method"], "kind": r.get("method_kind"), "group": g, "view": view,
                                 "rows": part, "r": tags.get("injection_seed"), "snapshot": tags.get("snapshot"),
                                 "n_pos": vv.get("n_pos"), "n_pos_cold": ge.get("n_pos_cold"),
                                 "auroc": test.get("auroc"), "ap": test.get("ap"), "p_at_100": test.get("p_at_100"),
                                 "recall": (vv.get("recall_at_n") or {}).get("recall"), "hit": hit.get("hit"),
                                 "of": hit.get("of"), "n_nan": vv.get("n_nan"),
                                 "auroc_finite": (vv.get("finite") or {}).get("auroc"),
                                 "orient": (vv.get("orientation_reading") or {}).get("auroc"),
                                 "direction": r.get("direction"), "short": bool(ge.get("short")) and part == "scored",
                                 "stale": _stale(r)})
    rows = []
    keyf = ("method", "kind", "group", "view", "rows")
    for key in sorted({tuple(x[k] for k in keyf) for x in long},
                      key=lambda k: (_method_rank(k[0]), _group_rank(k[2]),
                                     VIEW_ORDER_INJ.index(k[3]) if k[3] in VIEW_ORDER_INJ else 9, k[4] != "scored")):
        sub = [x for x in long if tuple(x[k] for k in keyf) == key]
        row = dict(zip(("method", "method kind", "cartel group", "view", "rows"), key))
        row["realisations"] = len(sub)
        row["snapshot"] = ", ".join(sorted({str(x["snapshot"]) for x in sub}))
        for col, label in (("n_pos", "n_pos"), ("n_pos_cold", "n_pos_cold"), ("n_nan", "n_nan")):
            mean, _, n = _ms([_num(x[col]) for x in sub])
            row[label] = round(mean, 1) if n else np.nan
        for col, label in (("auroc", "AUROC"), ("ap", "AP"), ("p_at_100", "P@100"), ("recall", "recall@n"),
                           ("auroc_finite", "AUROC finite rows"),
                           ("orient", "orientation AUROC (planted truth, not a method)")):
            mean, sd, n = _ms([_num(x[col]) for x in sub])
            row[label] = _fmt(mean, sd, n)
        hm, _, n_h = _ms([_num(x["hit"]) for x in sub])
        om, _, _ = _ms([_num(x["of"]) for x in sub])
        row["cartels hit@1000"] = f"{hm:.1f} of {om:.1f}" if n_h else "n/a"
        row["direction"] = ", ".join(sorted({str(x["direction"]) for x in sub if x["direction"] is not None}))
        row["mark"] = "too few scored rows" if any(x["short"] for x in sub) else ""
        row["stale"] = any(x["stale"] for x in sub)
        rows.append(row)
    out["injection_main"] = pd.DataFrame(rows)

    rows = []
    for r in _report_rows(reports, "injection_delta"):
        for g, gv in (r.get("groups") or {}).items():
            for view, vv in gv.items():
                for metric, label in (("auroc", "AUROC"), ("ap", "AP")):
                    m = vv.get(metric) or {}
                    rows.append({"comparison": r["method"], "scope": r.get("scope"), "cartel group": g, "view": view,
                                 "metric": label, "delta": m.get("delta"), "lo": m.get("lo"), "hi": m.get("hi"),
                                 "excludes 0": bool(m.get("excludes_0")), "n_clusters": vv.get("n_clusters"),
                                 "cartels left out": vv.get("n_left_out"), "n_pos": vv.get("n_pos"),
                                 "realisations": ",".join(str(x) for x in (r.get("realisations") or [])),
                                 "note": vv.get("note"), "stale": _stale(r)})
    out["injection_delta"] = _sorted_frame(rows, None, ["comparison", "scope", "cartel group", "view", "metric"])

    rows = []
    for r in _report_rows(reports, "injection_papers"):
        tags = r.get("tags") or {}
        for g, gv in (r.get("groups") or {}).items():
            for view, vv in gv.items():
                null = vv.get("null") or {}
                rows.append({"method": r["method"], "injection_seed": tags.get("injection_seed"), "cartel group": g,
                             "view": view, "AUROC (bin-matched)": vv.get("auroc_bin_matched"),
                             "null mean": null.get("mean"), "null p95": null.get("p95"),
                             "p (null >= observed)": null.get("p_value"),
                             "AUROC pooled (not count-matched)": (vv.get("pooled") or {}).get("auroc"),
                             "AUROC max (count-biased)": (vv.get("max") or {}).get("auroc"),
                             "n_members": vv.get("n_members"), "n_nonmembers": vv.get("n_nonmembers"),
                             "labelled papers excluded": vv.get("n_labelled_excluded"), "stale": _stale(r)})
    out["injection_papers"] = _sorted_frame(rows, None, ["method", "injection_seed", "cartel group", "view"])

    rows = []
    for r in _report_rows(reports, "injection_confounds"):
        tags = r.get("tags") or {}
        for g, gv in (r.get("groups") or {}).items():
            for view, vv in gv.items():
                key = {"injection_seed": tags.get("injection_seed"), "cartel group": g, "view": view}
                for i, b in enumerate(vv.get("cosine_bins") or []):
                    rows.append({**key, "reading": f"cosine bin {i + 1}", "cosine from": b.get("lo"),
                                 "cosine to": b.get("hi"), "n_planted": b.get("n_planted"),
                                 "n_natural": b.get("n_natural"), "ΔAUROC full - no_curv": b.get("delta_auroc"),
                                 "ΔAP full - no_curv": b.get("delta_ap"), "note": vv.get("note"), "stale": _stale(r)})
                nul = vv.get("null_pairs") or {}
                rows.append({**key, "reading": "null pairs", "n_planted": nul.get("n_planted"),
                             "n_natural": nul.get("n_natural"),
                             "AUROC planted vs natural": nul.get("auroc_planted_vs_natural"),
                             "AUROC null vs natural": nul.get("auroc_null_vs_natural"), "n_null": nul.get("n_null"),
                             "n_null_missing": nul.get("n_null_missing"), "note": vv.get("note"),
                             "stale": _stale(r)})
    out["injection_confounds"] = _sorted_frame(rows, None, ["injection_seed", "cartel group", "view", "reading"])

    rows = []
    for r in all_records:
        if _group(r) != "capped":
            continue
        tags = r.get("tags") or {}

        def capped_row(g, test, rw):
            test, rw = test or {}, rw or {}
            return {"track": tags.get("track", tags.get("level", "")), "method": r["method"], "kind": r["kind"],
                    "seed": r.get("seed"), "cartel group": g, "AUROC": test.get("auroc"), "AP": test.get("ap"),
                    "AP re-weighted": rw.get("ap"), "P@100": test.get("p_at_100"),
                    "P@100 re-weighted": rw.get("p_at_100"), "n": test.get("n"), "n_pos": test.get("n_pos"),
                    "base rate": r.get("base_rate"), "status": r.get("status"), "stale": _stale(r)}

        rows.append(capped_row("all", r.get("test"), r.get("reweighted")))
        for g, gv in (r.get("groups") or {}).items():
            rows.append(capped_row(g, gv.get("test"), gv.get("reweighted")))
        if r.get("pooled_auroc") is not None:
            rows.append({**capped_row("pooled (equal group weight)", None, None), "AUROC": r.get("pooled_auroc")})
    out["capped"] = _sorted_frame(rows, None, ["track", "method", "kind", "seed", "cartel group"])
    return out


VIEW_ORDER_INJ = ("primary", "all")


SEED_VARIES = {
    "full": "TGN checkpoint, s_curvdyn subsample", "no_curvature": "TGN checkpoint",
    "forman_only": "TGN checkpoint, s_curvdyn subsample", "full_learned": "TGN checkpoint, s_curvdyn subsample",
    "ollivier_only": "TGN checkpoint, random ORC set, s_curvdyn subsample",
    "no_temporal": "s_curvdyn subsample only",
}


def _report_rows(reports, group):
    return [r for r in reports if (r.get("tags") or {}).get("group") == group]


def _widest_key(r) -> str:
    per = r.get("per_key") or {}
    return max(per, key=lambda k: per[k].get("hi", 0) - per[k].get("lo", 0)) if per else ""


def _interval_verdict(r) -> str:
    word = "interval excludes 0" if r.get("excludes_0") else "interval spans 0"
    lo, hi = r.get("lo"), r.get("hi")
    if lo is None or hi is None:
        return word
    return f"{word} [{lo:+.4f}, {hi:+.4f}]"


_STALE_MEMO: dict = {}


def _stale(r) -> bool:
    """True when a file a derived record read has changed since (missing files are not judged). Hashes are
    memoized per (path, size, mtime), so many records on the same large file cost one read."""
    import hashlib

    for path, digest in (r.get("inputs") or {}).items():
        p = Path(path)
        if not p.is_file():
            continue
        st = p.stat()
        key = (str(p), st.st_size, st.st_mtime_ns)
        if key not in _STALE_MEMO:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 22), b""):
                    h.update(block)
            _STALE_MEMO[key] = h.hexdigest()
        if _STALE_MEMO[key] != digest:
            return True
    return False


def _md_table(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if not str(c).startswith("_")]
    if df.empty or not cols:
        return "_(no rows)_\n"

    def cell(x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        if isinstance(x, float):
            return f"{x:.0f}" if x.is_integer() or abs(x) >= 1000 else f"{x:.4g}"
        return str(x).replace("|", "\\|")

    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join(cell(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


TABLE_TITLES = {
    "main": "Main comparison: full model vs baselines and trivial controls (test events, mean ± sd over seeds)",
    "label_views": ("Results by label source and per paper, next to the total (ledger G10). rows = scored: the "
                    "test events of the main table; rows = cold-start: the cold-start test events ranked by their "
                    "own score (G11), never mixed with the scored ones. citing_side / cited_side: the positives "
                    "labelled through the citing / only the cited paper against the same negatives; per_*_paper: "
                    "one row per paper, score = mean over its events (n and n_pos count papers)"),
    "ablation": "Ablation: variants with paired deltas vs full (same data realisation per seed)",
    "curvature_delta": ("Curvature-removal delta: full minus no_curvature (book test iii). Verdict rule: outside seed "
                        "noise when every per-seed delta has the same sign and |mean delta| exceeds the larger "
                        "seed sd of the two arms; compare with the chance level"),
    "obviousness": "Recall vs obviousness: full model per injection level (S4.5)",
    "learned_vs_fixed": "Learned combiner (L13) vs calibrated fixed weights",
    "components": "Which component carries the signal (full model: weight, standalone test metrics, top-100 w*z)",
    "shuffle": "Timestamp-shuffle sanity check",
    "gates": "Sanity gates",
    "extra": "Runs outside the matrix",
    "baseline_intervals": ("Baseline intervals: full minus each baseline or control on the same scored test rows "
                           "(paired cluster bootstrap; *_finite views: rows finite on both sides, n_nan rows left out)"),
    "injection_main": ("Planted cartels (S4.5): every method per planted group, view and row part, mean ± sd over "
                       "realisations; primary view = natural negatives citing slice works; recall@n at n = the "
                       "view's scored planted rows; cold rows ranked on their own line"),
    "injection_delta": ("Planted cartels: paired cartel-clustered intervals (clusters = realisation x cartel with "
                        "the cartel's planted rows and the natural rows touching its members)"),
    "injection_papers": ("Planted cartels per paper: member papers against non-members of the same natural "
                         "event-count bin, with a permutation null"),
    "injection_confounds": ("Planted cartels, confound readings: curvature delta within SPECTER2 cosine bins, and "
                            "null pairs of the same pool and cited age outside every cartel"),
    "capped": ("Capped subgraph: every method on the same label-blind subset rows (AUROC headline; AP and P@100 "
               "raw and re-weighted to the natural base rate)"),
    "runs": "All runs (long form)",
}


def write_tables(tbls: dict, out_dir, *, title="Results tables", banner=None) -> list[Path]:
    """Write <name>.csv for every table (helper columns dropped) and tables.md with all of them."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    parts = [f"# {title}\n"]
    if banner:
        parts.append(f"> {banner}\n")
    parts.append("Generated by `python -m citecurv.eval.ablation --tables` from run artifacts only; "
                 "do not edit by hand.\n")
    for name in [n for n in TABLE_TITLES if n in tbls] + sorted(set(tbls) - set(TABLE_TITLES)):
        df = tbls[name]
        cols = [c for c in df.columns if not str(c).startswith("_")]
        p = out / f"{name}.csv"
        df[cols].to_csv(p, index=False, lineterminator="\n")
        paths.append(p)
        if name == "runs":
            continue  # long form stays in CSV only
        parts.append(f"\n## {TABLE_TITLES.get(name, name)}\n\n{_md_table(df)}")
    md = out / "tables.md"
    md.write_text("".join(parts), encoding="utf-8")
    return [md, *paths]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Regenerate every results table from run artifacts (S4.6).")
    ap.add_argument("--tables", required=True, nargs="+", metavar="SRC",
                    help="one or more runs folders or .jsonl bundles (their records are read together)")
    ap.add_argument("--out", required=True, help="output folder for tables.md and the CSV files")
    ap.add_argument("--bundle", default=None, help="also write the compact .jsonl bundle of all runs here")
    ap.add_argument("--title", default="Results tables")
    ap.add_argument("--banner", default=None, help="line shown under the title (e.g. a SYNTHETIC DATA notice)")
    a = ap.parse_args(argv)
    records = [r for src in a.tables for r in load_records(src)]
    if a.bundle:
        write_bundle(records, a.bundle)
    synthetic = any((r.get("tags") or {}).get("synthetic") for r in records)
    banner = a.banner or ("SYNTHETIC DATA: every number below comes from synthetic streams with planted cartels; "
                          "none is a measurement on real citations." if synthetic else None)
    paths = write_tables(tables(records), a.out, title=a.title, banner=banner)
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
