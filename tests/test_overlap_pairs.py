"""overlap_of_pairs: the reference overlap of pairs that are not rows of the graph (plan 2026-11-29, Task 1).

The null-pair reading of S4.5 needs the coupling share of pairs (u, v') without adding them to the stream,
since an added row would change u's reference set and every other row's counts.
"""

import numpy as np
import pandas as pd

from citecurv.curvature.overlap import overlap_of_pairs, reference_overlap


def _stream(seed=0, n=300, n_nodes=25):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_nodes, n)
    dst = rng.integers(0, n_nodes, n)
    t = np.sort(rng.integers(0, 40, n))
    ev = pd.DataFrame({"event_id": np.arange(n), "src_id": [f"n{i}" for i in src],
                       "dst_id": [f"n{i}" for i in dst], "t": t})
    ctx = pd.DataFrame({"event_id": np.arange(1000, 1060), "src_id": [f"n{i}" for i in rng.integers(0, n_nodes, 60)],
                        "dst_id": [f"c{i}" for i in rng.integers(0, 15, 60)], "t": rng.integers(0, 40, 60)})
    return ev, ctx


def test_overlap_of_pairs_equals_reference_overlap_on_removed_rows():
    ev, ctx = _stream()
    full = reference_overlap(ev, context=ctx).set_index("event_id")
    rng = np.random.default_rng(1)
    picked = rng.choice(ev["event_id"].to_numpy(), 25, replace=False)
    for eid in picked:  # one row at a time: the removed row is the only thing that differs
        row = ev[ev["event_id"] == eid]
        rest = ev[ev["event_id"] != eid]
        got = overlap_of_pairs(rest, row[["src_id", "dst_id", "t"]], context=ctx)
        exp = full.loc[eid]
        assert int(got["n_refs_dst"].iloc[0]) == int(exp["n_refs_dst"]), eid
        assert int(got["n_shared"].iloc[0]) == int(exp["n_shared"]), eid
        a, b = got["overlap"].iloc[0], exp["overlap"]
        assert (np.isnan(a) and np.isnan(b)) or a == b, eid


def test_pair_queries_leave_the_stream_unchanged():
    ev, ctx = _stream(seed=2)
    before = reference_overlap(ev, context=ctx)
    pairs = pd.DataFrame({"src_id": ev["src_id"].iloc[:40].to_numpy(), "dst_id": ev["dst_id"].iloc[40:80].to_numpy(),
                          "t": ev["t"].iloc[:40].to_numpy()})
    q = overlap_of_pairs(ev, pairs, context=ctx)
    after = reference_overlap(ev, context=ctx)
    pd.testing.assert_frame_equal(before, after)
    assert len(q) == len(pairs) and list(q.columns[:3]) == ["src_id", "dst_id", "t"]


def test_pair_queries_do_not_see_each_other():
    # two queries from the same citing paper: neither may count the other's cited work as a shared reference
    ev = pd.DataFrame({"event_id": [0, 1, 2], "src_id": ["v", "w", "u"], "dst_id": ["a", "a", "b"], "t": [1, 1, 2]})
    pairs = pd.DataFrame({"src_id": ["u", "u"], "dst_id": ["v", "w"], "t": [5, 5]})
    q = overlap_of_pairs(ev, pairs)
    # succ(u) = {b}; succ(v) = {a}; succ(w) = {a}: nothing shared, whatever the other query adds
    assert q["n_shared"].tolist() == [0, 0] and q["n_refs_dst"].tolist() == [1, 1]
    assert q["overlap"].tolist() == [0.0, 0.0]


def test_self_pair_is_nan():
    ev = pd.DataFrame({"event_id": [0], "src_id": ["u"], "dst_id": ["a"], "t": [1]})
    q = overlap_of_pairs(ev, pd.DataFrame({"src_id": ["u"], "dst_id": ["u"], "t": [3]}))
    assert np.isnan(q["overlap"].iloc[0]) and int(q["n_shared"].iloc[0]) == 0
