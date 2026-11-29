"""G7 counting controls as one function (plan docs/superpowers/plans/2026-11-29-s44-s45-baselines-and-cartels.md,
Task 1).

The formulas are those of notebooks/50_eval.ipynb cell 22 at 47b8ec8 (S4.3 C6), moved here so the planted-cartel
checks (D3.0) and the S4.5 report score exactly the quantity C6 reported. Every frame is (event_id, score), higher
= more suspicious before the validation sign rule of report_s43 (control_records):

- coupling_share: minus the reference overlap (the share of the cited work's references the citing work also
  cites, citecurv.curvature.overlap); NaN where the cited work has no known reference at t.
- cited_ref_count: the cited work's reference count at t (out-degree of dst in the Forman screen with the context
  rows), NaN where it has no known reference.
- citing_ref_count: the citing work's number of event rows (its reference-list length in the run).
- dst_age: minus (t - first time the cited work appears as a citer in the events or the context rows), so younger
  cited works score higher; NaN when the cited work never cites anything there.
- ref_known: 1.0 where the cited work has a known reference list at t, else 0.0.

Leak argument: the overlap and the screen read only rows with ts <= t; citing_ref_count reads the citing work's own
reference list, fixed at its publication; dst_age reads the cited work's first reference time, which precedes t
whenever it is defined at t (a later first appearance gives a negative age, as in C6, and is kept as is).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTROL_NAMES = ("coupling_share", "cited_ref_count", "citing_ref_count", "dst_age", "ref_known")


def _check_overlap(events: pd.DataFrame, overlap: pd.DataFrame, screen: pd.DataFrame) -> pd.Series:
    """overlap's share keyed by event_id, after checking that it belongs to these events and this graph: the same
    event ids, and n_refs_dst equal to the screen's out_deg_dst (as pipeline._checked_coupling does)."""
    ov = overlap.set_index(overlap["event_id"].to_numpy(dtype=np.int64))
    ids = events["event_id"].to_numpy(dtype=np.int64)
    if ov.index.has_duplicates or len(ov) != len(ids) or not np.isin(ids, ov.index.to_numpy()).all():
        raise ValueError("overlap must hold exactly the events' event ids, once each")
    deg = pd.Series(screen["out_deg_dst"].to_numpy(dtype=np.int64),
                    index=screen["event_id"].to_numpy(dtype=np.int64)).reindex(ids).to_numpy()
    nref = ov["n_refs_dst"].reindex(ids).to_numpy(dtype=np.int64)
    if not np.array_equal(deg, nref):
        bad = int((deg != nref).sum())
        raise ValueError(f"overlap n_refs_dst differs from the screen's out_deg_dst on {bad} rows "
                         "(an overlap of another stream or context)")
    return pd.Series(ov["overlap"].reindex(ids).to_numpy(dtype=float), index=ids)


def counting_controls(events: pd.DataFrame, context: pd.DataFrame | None, overlap: pd.DataFrame,
                      screen: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """The five counting controls of C6 (module docstring) for the rows of ``events``.

    events: (event_id, src_id, dst_id, t); context: the cited works' reference rows (pipeline.build_context) or
    None; overlap: a frame keyed by event_id with n_refs_dst and overlap (reference_overlap's output, or C6's
    overlap_cache.parquet layout event_id, n_refs_dst, n_shared, overlap); screen: forman_screen(events,
    unknown_without_refs=False, context=context, return_degrees=True) when already computed.
    Raises ValueError when the overlap does not belong to these events and context.
    """
    from citecurv.curvature.screen import forman_screen
    from citecurv.pipeline import _canonical_events

    ev = _canonical_events(events)
    scr = screen if screen is not None else forman_screen(ev, unknown_without_refs=False, context=context,
                                                          return_degrees=True)
    share = _check_overlap(ev, overlap, scr)
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    out = {"coupling_share": pd.DataFrame({"event_id": ids, "score": -share.to_numpy()})}
    out["cited_ref_count"] = pd.DataFrame({"event_id": scr["event_id"].to_numpy(dtype=np.int64),
                                           "score": np.where(scr["ref_known"], scr["out_deg_dst"], np.nan)})
    n_refs = ev.groupby("src_id")["dst_id"].transform("size")
    out["citing_ref_count"] = pd.DataFrame({"event_id": ids, "score": n_refs.to_numpy(dtype=float)})
    citers = [ev[["src_id", "t"]].rename(columns={"src_id": "w"})]
    if context is not None and len(context):
        citers.append(context[["src_id", "t"]].rename(columns={"src_id": "w"}))
    first_seen = pd.concat(citers).groupby("w")["t"].min()
    age = ev["t"].to_numpy() - ev["dst_id"].map(first_seen).to_numpy(dtype=float)
    out["dst_age"] = pd.DataFrame({"event_id": ids, "score": -age})
    out["ref_known"] = pd.DataFrame({"event_id": scr["event_id"].to_numpy(dtype=np.int64),
                                     "score": scr["ref_known"].astype(float).to_numpy()})
    return out
