"""Counting controls as a function (citecurv.eval.controls; plan 2026-11-29 S4.4/S4.5, Task 1).

The expected frames below are the expressions of notebooks/50_eval.ipynb cell 22 at 47b8ec8, computed inline,
so a change to the formulas inside counting_controls fails here.
"""

import numpy as np
import pandas as pd
import pytest

from citecurv.curvature.overlap import reference_overlap
from citecurv.curvature.screen import forman_screen
from citecurv.eval.controls import CONTROL_NAMES, counting_controls


def _frame(rows, start_id=0):
    return pd.DataFrame([{"event_id": start_id + i, "src_id": s, "dst_id": d, "t": t}
                         for i, (s, d, t) in enumerate(rows)], columns=["event_id", "src_id", "dst_id", "t"])


@pytest.fixture()
def stream():
    events = _frame([("a", "x", 10), ("a", "y", 10), ("b", "x", 12), ("b", "a", 12), ("c", "a", 15),
                     ("c", "x", 15), ("c", "b", 15), ("d", "z", 16), ("d", "c", 18)])
    # context rows: reference lists of cited works x and y (x cites q, r; y cites q), ids after the events
    context = _frame([("x", "q", 5), ("x", "r", 5), ("y", "q", 7)], start_id=100)
    return events, context


def _cell22(ev, context, ov):
    exp = {"coupling_share": pd.DataFrame({"event_id": ov["event_id"], "score": -ov["overlap"]})}
    scr = forman_screen(ev, unknown_without_refs=False, context=context, return_degrees=True)
    exp["cited_ref_count"] = pd.DataFrame({"event_id": scr["event_id"],
                                           "score": np.where(scr["ref_known"], scr["out_deg_dst"], np.nan)})
    n_refs = ev.groupby("src_id")["dst_id"].transform("size")
    exp["citing_ref_count"] = pd.DataFrame({"event_id": ev["event_id"], "score": n_refs.to_numpy(dtype=float)})
    first_seen = pd.concat([ev[["src_id", "t"]].rename(columns={"src_id": "w"}),
                            context[["src_id", "t"]].rename(columns={"src_id": "w"})]).groupby("w")["t"].min()
    age = ev["t"].to_numpy() - ev["dst_id"].map(first_seen).to_numpy(dtype=float)
    exp["dst_age"] = pd.DataFrame({"event_id": ev["event_id"], "score": -age})
    exp["ref_known"] = pd.DataFrame({"event_id": scr["event_id"], "score": scr["ref_known"].astype(float)})
    return exp


def _by_id(frame):
    return frame.set_index("event_id")["score"].sort_index()


def test_controls_equal_the_c6_formulas(stream):
    events, context = stream
    ov = reference_overlap(events, context=context)
    got = counting_controls(events, context, ov)
    exp = _cell22(events, context, ov)
    assert set(got) == set(CONTROL_NAMES) == set(exp)
    for name in CONTROL_NAMES:
        pd.testing.assert_series_equal(_by_id(got[name]), _by_id(exp[name]), check_names=False, obj=name)
    # the fixture exercises both NaN sources: an unknown cited reference list and an undated cited work
    assert got["cited_ref_count"]["score"].isna().any()
    assert got["dst_age"]["score"].isna().any()


def test_controls_accept_the_overlap_cache_layout(stream):
    events, context = stream
    ov = reference_overlap(events, context=context)
    cache = ov[["event_id", "n_refs_dst", "n_shared", "overlap"]].sample(frac=1.0, random_state=3)
    got = counting_controls(events, context, cache)
    pd.testing.assert_series_equal(_by_id(got["coupling_share"]), -_by_id(ov.rename(columns={"overlap": "score"})),
                                   check_names=False)


def test_controls_refuse_a_stale_overlap(stream):
    events, context = stream
    ov = reference_overlap(events, context=context)
    with pytest.raises(ValueError, match="event ids"):
        counting_controls(events, context, ov.iloc[1:])
    stale = ov.copy()
    stale.loc[stale.index[0], "n_refs_dst"] += 1  # an overlap of another graph
    with pytest.raises(ValueError, match="n_refs_dst"):
        counting_controls(events, context, stale)


def test_controls_reuse_a_given_screen(stream):
    events, context = stream
    ov = reference_overlap(events, context=context)
    scr = forman_screen(events, unknown_without_refs=False, context=context, return_degrees=True)
    a = counting_controls(events, context, ov)
    b = counting_controls(events, context, ov, screen=scr)
    for name in CONTROL_NAMES:
        pd.testing.assert_series_equal(_by_id(a[name]), _by_id(b[name]), check_names=False)
