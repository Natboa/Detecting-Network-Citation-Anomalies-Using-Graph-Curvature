"""The combined learner's features: one table builder for every stream (plan 2026-12-15 idea 1, section 4, Task 3).

Seventeen features per citation event e = (src cites dst at t), raw values (a tree needs no z-scores):

================  ==============================================================================================
block             features (source)
================  ==============================================================================================
tgn               s_embed: TGN link surprise, -ln p_link (the stream's `full` run, scores.parquet)
curvature         s_geom: -z(orc_dir) in the causal reference cell (scores.parquet); overlap_share: the share of
                  the cited work's references the citing work also cites (reference_overlap; under option A the
                  project's curvature orc_dir = -(1 - alpha)(1 - share) is an affine function of it); forman_f:
                  the Forman screen value 2 - in-degree of src - reference count of dst, NaN where dst has no known
                  reference at t (forman_screen with the context rows, G13)
curvdyn           s_curvdyn: ridge residual of orc_dir on PCA-reduced TGN endpoint representations (scores.parquet).
                  A mixed feature: it carries the curvature and the TGN at once (rulings R3, R18)
rate              s_temp: citation-rate jump of the cited work (scores.parquet)
cheap             cited_age_days (counting_controls' dst_age with its sign undone, NaN where the cited work's first
                  reference day is after t, ruling R5); in_deg_src, out_deg_src, in_deg_dst, out_deg_dst
                  (tier2_xgb.degree_features); venue_gini, burst_z, ref_overlap (tier1_stats.compute_features);
                  emb_cosine (tier2_xgb.embedding_cosine, or a stored cosine frame); cited_ref_count,
                  citing_ref_count (counting_controls)
================  ==============================================================================================

Not features: event id, t, any year, any label, any planted truth. KEYS travel with the table and are never handed to
a fit (train.fit takes the feature names explicitly). dst_in_slice (the cited work is a slice work, read from works)
is a key: it marks the primary view (negatives = natural citations of slice works) that the rehearsal reads from the
allow-listed tables alone (section 7.4 step 1).

Timestamp policy and leak argument: every feature of a row reads only rows with ts <= t, the scored row excluded, as
each source function's docstring argues; the builder adds no computation of its own beyond the sign of the age and
its NaN rule, and is tested for causality as a whole (tests/test_learner_features.py, test_table_is_causal). The
train-fitted objects inside the four pipeline components (z-statistics, screen thresholds, the s_curvdyn ridge and
its PCA) are fitted once on training rows, the stated exception.

code_record: the sha256 of this module and of the six modules the features come from, written beside every saved
table (ruling R26). Line endings are normalised to LF before hashing, so a record written on Colab (LF checkout) and
one taken on the laptop (CRLF checkout) agree for the same code.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

OURS_TGN = ("s_embed",)
OURS_CURV = ("s_geom", "overlap_share", "forman_f")
OURS_CURVDYN = ("s_curvdyn",)                       # mixed: curvature x TGN (rulings R3, R18)
OURS_RATE = ("s_temp",)
CHEAP = ("cited_age_days", "in_deg_src", "out_deg_src", "in_deg_dst", "out_deg_dst", "venue_gini", "burst_z",
         "ref_overlap", "emb_cosine", "cited_ref_count", "citing_ref_count")
TIER2 = ("in_deg_src", "out_deg_src", "in_deg_dst", "out_deg_dst", "venue_gini", "burst_z", "ref_overlap",
         "emb_cosine")                              # the stored xgboost row's usable features
FEATURES = (*OURS_TGN, *OURS_CURV, *OURS_CURVDYN, *OURS_RATE, *CHEAP)       # 17
FEATURE_SETS = {"full": FEATURES, "cheap": CHEAP, "tier2": TIER2,
                "no_curv": tuple(f for f in FEATURES if f not in (*OURS_CURV, *OURS_CURVDYN)),   # 13
                "no_curv_core": tuple(f for f in FEATURES if f not in OURS_CURV),                # 14
                "no_tgn": tuple(f for f in FEATURES if f not in (*OURS_TGN, *OURS_CURVDYN)),    # 15
                "no_tgn_core": tuple(f for f in FEATURES if f not in OURS_TGN)}                 # 16
FEATURE_SOURCES = {
    "s_embed": frozenset({"tgn"}),
    "s_geom": frozenset({"curvature"}),
    "overlap_share": frozenset({"curvature"}),
    "forman_f": frozenset({"curvature", "counts"}),
    "s_curvdyn": frozenset({"curvature", "tgn"}),
    "s_temp": frozenset({"rate"}),
    "cited_age_days": frozenset({"counts"}),
    "in_deg_src": frozenset({"counts"}),
    "out_deg_src": frozenset({"counts"}),
    "in_deg_dst": frozenset({"counts"}),
    "out_deg_dst": frozenset({"counts"}),
    "venue_gini": frozenset({"venue"}),
    "burst_z": frozenset({"rate"}),
    "ref_overlap": frozenset({"counts"}),
    "emb_cosine": frozenset({"text"}),
    "cited_ref_count": frozenset({"counts"}),
    "citing_ref_count": frozenset({"counts"}),
}
KEYS = ("event_id", "src_id", "dst_id", "t", "split", "cold_start", "dst_in_slice")
COMPONENTS = ("s_embed", "s_geom", "s_curvdyn", "s_temp")
CODE_FILES = ("src/citecurv/eval/learner/features.py", "src/citecurv/eval/baselines/tier1_stats.py",
              "src/citecurv/eval/baselines/tier2_xgb.py", "src/citecurv/eval/controls.py",
              "src/citecurv/curvature/overlap.py", "src/citecurv/curvature/screen.py", "src/citecurv/pipeline.py")
TIER_DEFAULTS = {"window_days": 365, "min_venue_citers": 3, "max_ref_candidates": 20}


def file_sha256(path) -> str:
    """sha256 of a text file with its line endings normalised to LF (module docstring)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_record(repo_root) -> dict:
    """{relative path: sha256} of this module and the six feature-source modules (CODE_FILES; ruling R26)."""
    root = Path(repo_root)
    return {rel: file_sha256(root / rel) for rel in CODE_FILES}


def _keyed(frame: pd.DataFrame, ids: np.ndarray, name: str) -> pd.DataFrame:
    """frame indexed by event_id after checking it holds exactly the events' ids, once each."""
    if "event_id" not in frame.columns:
        raise ValueError(f"{name} has no event_id column")
    f = frame.set_index(frame["event_id"].to_numpy(dtype=np.int64))
    if f.index.has_duplicates or len(f) != len(ids) or not np.isin(ids, f.index.to_numpy()).all():
        raise ValueError(f"{name} must hold exactly the events' event ids, once each (another stream's frame?)")
    return f.reindex(ids)


def build_table(events, works, run_scores, *, context, coupling, embeddings=None, cosine=None,
                tier_cfg=None) -> pd.DataFrame:
    """KEYS + FEATURES for every event, one row each, in canonical (t, event_id) order (module docstring).

    events: (event_id, src_id, dst_id, t) of the stream; works: the slice works with venue_id; run_scores: the
    stream's `full_0/scores.parquet` frame; context: the cited works' reference rows (pipeline.build_context) or
    None; coupling: reference_overlap's frame for the same events and context; embeddings: (ids, vectors) for the
    text cosine, or cosine: a stored frame (event_id, cosine) that replaces the embedding pass; tier_cfg: the tier-1
    settings (window_days, min_venue_citers, max_ref_candidates; defaults TIER_DEFAULTS).
    Raises ValueError when run_scores, coupling or cosine does not hold exactly the events' ids, when run_scores
    lacks a component column, when both embeddings and cosine are None, and when works has no venue_id column (each
    would give a silently empty or misaligned feature)."""
    from citecurv.curvature.screen import forman_screen
    from citecurv.eval.baselines import tier1_stats as t1
    from citecurv.eval.baselines import tier2_xgb as t2
    from citecurv.eval.controls import counting_controls
    from citecurv.pipeline import _canonical_events

    if embeddings is None and cosine is None:
        raise ValueError("build_table needs embeddings or a cosine frame (emb_cosine would be empty)")
    if "venue_id" not in works.columns:
        raise ValueError("works has no venue_id column (venue_gini would be empty)")
    missing = [c for c in (*COMPONENTS, "split", "cold_start") if c not in run_scores.columns]
    if missing:
        raise ValueError(f"run_scores lacks the columns {missing}")
    tcfg = {**TIER_DEFAULTS, **(tier_cfg or {})}
    ev = _canonical_events(events)
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    sc = _keyed(run_scores, ids, "run_scores")
    _keyed(coupling, ids, "coupling")
    scr = forman_screen(ev, unknown_without_refs=False, context=context, return_degrees=True)
    ctl = counting_controls(ev, context, coupling, screen=scr)  # checks the coupling against this graph
    ctl = {k: v.set_index(v["event_id"].to_numpy(dtype=np.int64))["score"].reindex(ids).to_numpy(dtype=float)
           for k, v in ctl.items()}
    scr = scr.set_index(scr["event_id"].to_numpy(dtype=np.int64)).reindex(ids)
    out = pd.DataFrame({"event_id": ids, "src_id": ev["src_id"].to_numpy(), "dst_id": ev["dst_id"].to_numpy(),
                        "t": ev["t"].to_numpy(dtype=np.int64), "split": sc["split"].to_numpy(dtype=object),
                        "cold_start": sc["cold_start"].to_numpy(dtype=bool),
                        "dst_in_slice": ev["dst_id"].astype(str).isin(set(works["work_id"].astype(str))).to_numpy()})
    for c in COMPONENTS:
        out[c] = sc[c].to_numpy(dtype=float)
    out["overlap_share"] = -ctl["coupling_share"]
    out["forman_f"] = np.where(scr["ref_known"].to_numpy(dtype=bool), scr["forman"].to_numpy(dtype=float), np.nan)
    age = -ctl["dst_age"]
    out["cited_age_days"] = np.where(age < 0, np.nan, age)  # ruling R5: no age read from later rows
    deg = t2.degree_features(ev)
    for c in t2.DEGREE_FEATURES:
        out[c] = deg[c].to_numpy(dtype=float)
    t1f = t1.compute_features(ev, works, None, window_days=int(tcfg["window_days"]),
                              min_venue_citers=int(tcfg["min_venue_citers"]),
                              max_ref_candidates=int(tcfg["max_ref_candidates"]))
    for c in ("venue_gini", "burst_z", "ref_overlap"):
        out[c] = t1f[c].to_numpy(dtype=float)
    if cosine is not None:
        out["emb_cosine"] = _keyed(cosine, ids, "cosine")["cosine"].to_numpy(dtype=float)
    else:
        out["emb_cosine"] = t2.embedding_cosine(ev, embeddings)
    out["cited_ref_count"] = ctl["cited_ref_count"]
    out["citing_ref_count"] = ctl["citing_ref_count"]
    return out[[*KEYS, *FEATURES]].astype({f: np.float64 for f in FEATURES})


def val_rows(table: pd.DataFrame) -> pd.DataFrame:
    """The rows with split == "val": the only rows a fit may read (section 7.4)."""
    return table[table["split"].to_numpy() == "val"].reset_index(drop=True)


def _compare(mine: np.ndarray, stored: np.ndarray, tol: float) -> dict:
    both_nan = np.isnan(mine) & np.isnan(stored)
    diff = np.abs(mine - stored)
    bad = ~both_nan & ~(diff <= tol)  # a NaN on one side only is a difference
    finite = np.isfinite(diff)
    return {"n_rows": int(len(mine)), "n_differ": int(bad.sum()),
            "max_abs_diff": float(diff[finite].max()) if finite.any() else 0.0}


def same_as_stored(table: pd.DataFrame, *, coupling=None, cosine=None, controls=None, tol: float = 1e-12) -> dict:
    """pipeline.gate dict: the table's overlap_share against a stored coupling frame (event_id, overlap), emb_cosine
    against a stored cosine frame (event_id, cosine), and against stored control frames {name: (event_id, score)}
    with their signs undone: dst_age -> cited_age_days (on rows whose stored age is not negative; the rows NaN-ed by
    ruling R5 are counted and must be NaN in the table), coupling_share -> overlap_share, cited_ref_count,
    citing_ref_count as they are. Every table row must be present in each stored frame. Raises ValueError when
    nothing is given to compare or a control name is unknown."""
    from citecurv.pipeline import gate

    if coupling is None and cosine is None and not controls:
        raise ValueError("same_as_stored: nothing to compare")
    ids = table["event_id"].to_numpy(dtype=np.int64)
    value, ok = {}, True

    def stored_col(frame, col, name):
        f = frame.set_index(frame["event_id"].to_numpy(dtype=np.int64))
        n_missing = int((~np.isin(ids, f.index.to_numpy())).sum())
        return f[col].reindex(ids).to_numpy(dtype=float), n_missing

    checks = []
    if coupling is not None:
        checks.append(("overlap_share", coupling, "overlap", 1.0))
    if cosine is not None:
        checks.append(("emb_cosine", cosine, "cosine", 1.0))
    for name, frame in (controls or {}).items():
        sign = {"dst_age": -1.0, "coupling_share": -1.0, "cited_ref_count": 1.0, "citing_ref_count": 1.0}.get(name)
        if sign is None:
            raise ValueError(f"same_as_stored: unknown control {name!r}")
        col = {"dst_age": "cited_age_days", "coupling_share": "overlap_share"}.get(name, name)
        checks.append((col, frame, "score", sign, name))
    for item in checks:
        col, frame, src_col, sign = item[:4]
        label = item[4] if len(item) > 4 else col
        stored, n_missing = stored_col(frame, src_col, label)
        stored = sign * stored
        mine = table[col].to_numpy(dtype=float)
        rec = {"n_missing": n_missing}
        if label == "dst_age":
            neg = stored < 0
            rec["n_nan_by_r5"] = int(neg.sum())
            rec["n_nan_by_r5_not_nan"] = int((neg & ~np.isnan(mine)).sum())
            value["n_cited_age_nan"] = int(neg.sum())
            rec.update(_compare(mine[~neg], stored[~neg], tol))
            ok &= rec["n_nan_by_r5_not_nan"] == 0
        else:
            rec.update(_compare(mine, stored, tol))
        ok &= rec["n_differ"] == 0 and n_missing == 0
        value[label] = rec
    value.setdefault("n_cited_age_nan", int(np.isnan(table["cited_age_days"].to_numpy(dtype=float)).sum()))
    return gate(bool(ok), value, f"the table's features equal the stored frames (signs undone) within {tol}")
