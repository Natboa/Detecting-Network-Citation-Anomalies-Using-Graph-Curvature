"""Stage T, text-matched rings (citecurv.eval.inject_text; addendum 2026-12-21, Task T1: vectors, pair cosines, the
bin table, donors, the candidate walk and the reach table of M0)."""

import inspect

import numpy as np
import pandas as pd
import pytest

from citecurv.data.synthetic import generate_citation_stream
from citecurv.eval import inject_run as IR
from citecurv.eval import inject_text as IT
from citecurv.eval.baselines.tier2_xgb import embedding_cosine
from citecurv.eval.inject import _pick_recipients

CUTOFF = int((pd.Timestamp("2023-03-30") - pd.Timestamp("1970-01-01")).days)


def _vectors(n, d=16, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"W{i}" for i in range(n)])
    vec = rng.normal(size=(n, d)).astype(np.float32)
    return ids, vec


# ----------------------------------------------------------------------------- constants


def test_constants_match_the_first_test_groups():
    assert len(IT.BIN_QUANTILES) == 13 and len(IT.BIN_SHARES) == 14
    assert IT.DAY_CAP == 30
    assert IT.TEXT_GROUPS == (("age_matched", "blatant"), ("age_matched", "moderate"), ("age_matched", "subtle"))
    for kind, level in IT.TEXT_GROUPS:
        assert IR.GROUPS.index((kind, level)) == IT.GROUP_INDEX[level]


# ----------------------------------------------------------------------------- cosines


def test_pair_cosine_equals_embedding_cosine():
    ids, vec = _vectors(50)
    vec[7] = 0.0                                     # one zero vector
    ids = np.append(ids, "W3")                       # a repeated id keeps its last row, as embedding_cosine
    vec = np.vstack([vec, np.random.default_rng(9).normal(size=(1, 16)).astype(np.float32)])
    table = IT.vector_table(ids, vec)
    rng = np.random.default_rng(1)
    pool = np.append(np.unique(ids), "MISSING")       # one id with no vector
    src, dst = rng.choice(pool, 500), rng.choice(pool, 500)
    src[:3], dst[3:6] = "W7", "MISSING"
    got = IT.pair_cosine(table, src, dst)
    want = embedding_cosine(pd.DataFrame({"src_id": src, "dst_id": dst}), (ids, vec))
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.isnan(got[:6]).all()
    fin = np.isfinite(want)
    assert np.max(np.abs(got[fin] - want[fin])) <= 1e-12
    assert table.has(["W3", "MISSING", "W7"]).tolist() == [True, False, True]
    assert table.row_of(["W3", "MISSING"]).tolist() == [50, -1]


def test_mean_cosine_uses_later_donors():
    ids, vec = _vectors(10)
    table = IT.vector_table(ids, vec)
    donors, donor_days = np.array(["W0", "W1", "W2"]), np.array([10, 20, 30])
    cand = np.array(["W5", "W6", "W7", "W8"])
    days = np.array([25, 5, 30, 15])
    got = IT.mean_cosine_to(table, cand, days, donors, donor_days)
    pc = lambda a, b: IT.pair_cosine(table, [a], [b])[0]
    assert abs(got[0] - pc("W2", "W5")) <= 1e-12                                   # one later donor
    assert abs(got[1] - np.mean([pc(d, "W6") for d in donors])) <= 1e-12           # all three
    assert np.isnan(got[2])                                                         # on the last donor's day: none
    assert abs(got[3] - np.mean([pc("W1", "W8"), pc("W2", "W8")])) <= 1e-12


def test_reference_cosine_keeps_scored_slice_rows_only():
    ids, vec = _vectors(20)
    vec[9] = 0.0                                                     # W9: zero norm -> NaN cosine, left out
    table = IT.vector_table(ids, vec)
    rows = []
    for dst, base in (("W1", 0), ("X", 100), ("W9", 200)):           # X is not a slice work
        rows += [(base + i, f"W{10 + i}", dst, 100 + i) for i in range(5)]
    ev = pd.DataFrame(rows, columns=["event_id", "src_id", "dst_id", "t"])
    slice_ids = {f"W{i}" for i in range(20)}
    ref = IT.reference_cosine(ev, slice_ids, table, k_cold=3)
    assert list(ref.columns) == ["t", "cosine"]
    assert ref["t"].tolist() == [103, 104]                           # W1's 4th and 5th citation; cold rows out
    want = IT.pair_cosine(table, ["W13", "W14"], ["W1", "W1"])
    assert np.allclose(ref["cosine"].to_numpy(), want, atol=1e-15)


def test_bin_edges_use_the_pre_window_year():
    w0 = 1000
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"t": rng.integers(w0 - 364, w0 - 1, 300), "cosine": rng.uniform(0.5, 0.9, 300)})
    e0 = IT.bin_edges(base, w0)
    assert e0.shape == (13,)
    assert np.allclose(e0, np.quantile(base["cosine"], IT.BIN_QUANTILES))
    outside = pd.DataFrame({"t": [w0 - 366] * 50 + [w0] * 50 + [w0 + 5] * 50, "cosine": [0.0] * 75 + [1.0] * 75})
    assert np.array_equal(IT.bin_edges(pd.concat([base, outside]), w0), e0)
    for day in (w0 - 365, w0 - 1):
        inside = pd.DataFrame({"t": [day] * 100, "cosine": [0.99] * 100})
        assert not np.array_equal(IT.bin_edges(pd.concat([base, inside]), w0), e0)
    with pytest.raises(ValueError):
        IT.bin_edges(base.iloc[:99], w0)


def test_bins_keep_equal_deciles():
    assert abs(sum(IT.BIN_SHARES) - 1.0) < 1e-12
    dec = IT.decile_of_bin(np.arange(14))
    assert dec.tolist() == [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9]
    per = np.bincount(dec, weights=np.array(IT.BIN_SHARES))
    assert np.allclose(per, 0.10)
    edges = np.linspace(0.1, 0.9, 13)
    b = IT.bin_of(np.array([0.0, edges[0], edges[5], 0.95, np.nan]), edges)
    assert b.tolist() == [0, 1, 6, 13, -1]                            # an edge value goes to the upper bin
    assert IT.decile_of_bin(np.array([-1])).tolist() == [-1]


# ----------------------------------------------------------------------------- donors and the walk


def _window_frame():
    """12 papers on day 100 (one window), two later papers on day 500, one paper on day 100 without a vector."""
    ids = [f"P{i:02d}" for i in range(12)] + ["L0", "L1", "NOVEC"]
    t = [100] * 12 + [500, 500, 100]
    cand = pd.DataFrame({"work_id": ids, "t": t}).sort_values(["t", "work_id"], kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(4)
    vec = rng.normal(size=(14, 8)).astype(np.float32)
    table = IT.vector_table(np.array(ids[:14]), vec)
    return cand, table


def test_donors_come_from_the_neighbourhood():
    cand, table = _window_frame()
    for seed in range(30):
        out = IT.pick_donors(np.random.default_rng(seed), cand, 3, 20, 600, table, neighbourhood=5)
        assert out is not None
        w0, anchor, donors = out
        assert w0 == 100 and len(donors) == 3 and len(set(donors)) == 3
        window = [f"P{i:02d}" for i in range(12)]
        cos = IT.pair_cosine(table, [anchor] * 12, window)
        near = {window[i] for i in np.argsort(-cos, kind="stable")[:5]}
        assert anchor in near and set(donors) <= near
    seen = set()
    for seed in range(300):
        w0, anchor, donors = IT.pick_donors(np.random.default_rng(seed), cand, 3, 20, 600, table, neighbourhood=None)
        assert set(donors) <= {f"P{i:02d}" for i in range(12)}        # never outside the window, never vectorless
        seen |= set(donors)
    assert seen == {f"P{i:02d}" for i in range(12)}
    assert IT.pick_donors(np.random.default_rng(0), cand, 13, 20, 600, table, neighbourhood=None) is None
    with pytest.raises(ValueError):
        IT.pick_donors(np.random.default_rng(0), cand, 3, 20, 600, table, neighbourhood=2)


def test_candidate_walk_cap_and_order():
    days = np.array([0, 10, 20, 20, 30, 40, 75])
    assert IT.candidate_walk(days, 25, k=100).tolist() == [3, 2, 4, 1, 5, 0]   # 75 lies beyond 30 days
    assert IT.candidate_walk(days, 25, k=3).tolist() == [3, 2, 4]
    assert IT.candidate_walk(days, 25, k=100, day_cap=12).tolist() == [3, 2, 4]
    assert IT.candidate_walk(days, 25, k=100, day_cap=np.inf).tolist() == [3, 2, 4, 1, 5, 0, 6]
    assert IT.candidate_walk(days, 500, k=5).tolist() == []
    # the walk order of inject._pick_recipients, on a random case with repeated days
    rng = np.random.default_rng(2)
    d = np.sort(rng.integers(0, 60, 40))
    cand = pd.DataFrame({"work_id": [f"C{i:02d}" for i in range(40)], "t": d})
    for target in (-5.0, 17.0, 30.5, 59.0, 80.0):
        walk = IT.candidate_walk(d, target, k=40, day_cap=np.inf)
        a = 1000.0
        ids, _ = _pick_recipients(np.random.default_rng(0), cand, 40, target + a, np.array([a]), None, set())
        assert [f"C{i:02d}" for i in walk] == list(ids)


# ----------------------------------------------------------------------------- the reach table (M0)


@pytest.fixture(scope="module")
def stream():
    s = generate_citation_stream(n_works=4000, n_fields=3, years=(2015, 2023), refs_mean=8, emb_dim=8, seed=11)
    works, events = s["works"], s["events"][["event_id", "src_id", "dst_id", "t"]].copy()
    table = IT.vector_table(*s["embeddings"])
    node_ids = set(events["src_id"]) | set(events["dst_id"])
    slice_ids = set(works["work_id"].astype(str)) & node_ids
    return {"works": works, "events": events, "table": table, "node_ids": node_ids,
            "ref": IT.reference_cosine(events, slice_ids, table)}


def test_reach_table_reads_no_label_or_score():
    params = set(inspect.signature(IT.reach_table).parameters)
    assert not params & {"event_labels", "labels", "scores", "run_dir"}


def test_reach_table_shape(stream):
    ladder = [("all", 50), (20, 200)]
    out = IT.reach_table(stream["events"], stream["works"], node_ids=stream["node_ids"], exclude_ids=set(),
                         table=stream["table"], ref=stream["ref"], cutoff=CUTOFF, ladder=ladder, n_cartels=5, seed=0)
    assert set(out) >= {"concept_shares", "settings", "drift", "reach_rule", "seconds", "n_cartels"}
    cs = out["concept_shares"]
    assert len(cs["top10"]) <= 10 and abs(sum(s for _, s in cs["top10"]) - 1.0) < 1e-9  # three fields
    assert "C41008148" in cs
    assert [(s["neighbourhood"], s["n_candidates"]) for s in out["settings"]] == ladder
    for s in out["settings"]:
        assert set(s["levels"]) == {"blatant", "moderate", "subtle"}
        for row in s["levels"].values():
            for key in ("n_cartels", "n_recipients", "share_reach_decile1", "share_reach_decile10",
                        "pair_decile_shares", "n_pairs", "day_gap_median", "day_gap_p90",
                        "share_cartels_fewer_than_k", "share_fallback"):
                assert key in row
            assert len(row["pair_decile_shares"]) == 10
            assert row["n_cartels"] == 5
            assert row["day_gap_p90"] is None or row["day_gap_p90"] <= IT.DAY_CAP or row["share_fallback"] > 0
        assert s["reaches"] == all(r["share_reach_decile1"] >= 0.10 and r["share_reach_decile10"] >= 0.10
                                   for r in s["levels"].values())
    assert [d["w0"] for d in out["drift"]] == [CUTOFF + 1, CUTOFF + 90, CUTOFF + 180]
    for d in out["drift"]:
        assert len(d["reference_deciles"]) == 9 and len(d["test_deciles"]) == 9
    import json
    json.dumps(out)                                                   # printable as JSON between FILE marks


def test_reach_table_is_reproducible(stream):
    kw = dict(node_ids=stream["node_ids"], exclude_ids=set(), table=stream["table"], ref=stream["ref"],
              cutoff=CUTOFF, ladder=[(20, 200)], n_cartels=3, seed=5)
    a = IT.reach_table(stream["events"], stream["works"], **kw)
    b = IT.reach_table(stream["events"], stream["works"], **kw)
    assert a["settings"] == b["settings"]
