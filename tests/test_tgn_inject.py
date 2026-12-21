"""Planted events in a DyGLib dataset and the injected TGN outputs (plan 2026-11-29 S4.4/S4.5, Tasks 4 and 5)."""

import tracemalloc

import numpy as np
import pandas as pd
import pytest

from citecurv.tgn.convert import inject_dyglib_dataset, load_idmap, to_jodie
from citecurv.tgn.infer import batch_boundaries, injected_tgn_outputs

CUTOFF = 100


def _events():
    rows = []
    eid = 0
    # pre-cutoff: papers p0..p5 cite each other on days 10..90
    for d, (s, t) in enumerate([("p1", "p0"), ("p2", "p0"), ("p2", "p1"), ("p3", "p1"), ("p4", "p2"), ("p5", "p3")]):
        rows.append((eid, s, t, 10 + 15 * d))
        eid += 1
    # test day 120: twelve citing papers q0..q11 with 2 references each (24 rows); day 130: two rows
    for k in range(12):
        for ref in ("p0", "p1"):
            rows.append((eid, f"q{k}", ref, 120))
            eid += 1
    rows.append((eid, "r0", "p2", 130)); eid += 1
    rows.append((eid, "r1", "p3", 130)); eid += 1
    return pd.DataFrame(rows, columns=["event_id", "src_id", "dst_id", "t"])


@pytest.fixture()
def dataset(tmp_path):
    ev = _events()
    works = sorted(set(ev["src_id"]) | set(ev["dst_id"]))
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((len(works), 4)).astype(np.float32)  # distinct node vectors
    d = tmp_path / "data"
    to_jodie(ev, (np.array(works), vecs), d, "toy")
    return ev, (np.array(works), vecs), d


def _planted():
    # q3 and q7 plant references to p4 and p5 on their own day 120; r0 plants one on day 130; r1 plants one on day
    # 121, before its first natural row (day 130), so a to_jodie rerun would move r1's node index
    return pd.DataFrame({"event_id": [1000, 1001, 1002, 1003, 1004, 1005],
                         "src_id": ["q3", "q3", "q7", "q7", "r0", "r1"],
                         "dst_id": ["p4", "p5", "p4", "p5", "p4", "p4"], "t": [120, 120, 120, 120, 130, 121]})


def _read(d, name):
    df = pd.read_csv(d / f"ml_{name}.csv", index_col=0)
    edge = np.load(d / f"ml_{name}.npy")
    nodes, emap = load_idmap(d, name)
    return df, edge, nodes, emap


def test_injected_dataset_keeps_node_indices(dataset, tmp_path):
    ev, emb, d = dataset
    out = tmp_path / "inj"
    meta = inject_dyglib_dataset(d, "toy", _planted(), out, "toy_inj", cutoff=CUTOFF, batch_size=2,
                                 max_batch_size=5, planted_sha256="abc")
    assert (out / "ml_toy_inj_node.npy").read_bytes() == (d / "ml_toy_node.npy").read_bytes()
    df0, _, nodes0, emap0 = _read(d, "toy")
    df1, edge1, nodes1, emap1 = _read(out, "toy_inj")
    assert nodes1.equals(nodes0)
    idx = dict(zip(nodes0["work_id"], nodes0["node_idx"]))
    by_eid0 = pd.DataFrame({"event_id": emap0["event_id"], "u": df0["u"].to_numpy(), "i": df0["i"].to_numpy()})
    by_eid1 = pd.DataFrame({"event_id": emap1["event_id"], "u": df1["u"].to_numpy(), "i": df1["i"].to_numpy()})
    merged = by_eid1.merge(by_eid0, on="event_id", how="left", suffixes=("", "_0"))
    nat = merged["u_0"].notna()
    assert (merged.loc[nat, "u"] == merged.loc[nat, "u_0"]).all() and (merged.loc[nat, "i"] == merged.loc[nat, "i_0"]).all()
    p = _planted().set_index("event_id")
    for _, row in merged[~nat].iterrows():
        assert row["u"] == idx[p.loc[row["event_id"], "src_id"]] and row["i"] == idx[p.loc[row["event_id"], "dst_id"]]
    assert meta["n_planted"] == 6 and meta["planted_sha256"] == "abc" and meta["n_events"] == len(ev) + 6
    assert (edge1[1:, 0] == 1.0).all() and edge1.shape == (len(ev) + 7, 1)
    assert (df1["label"] == 0).all() and list(df1["idx"]) == list(range(1, len(df1) + 1))
    # the test can fail: a to_jodie rerun on the union stream gives another node file (first-appearance order)
    union = pd.concat([ev, _planted()], ignore_index=True)
    to_jodie(union, emb, tmp_path / "rerun", "toy_u")
    assert (tmp_path / "rerun" / "ml_toy_u_node.npy").read_bytes() != (d / "ml_toy_node.npy").read_bytes()


def test_pre_cutoff_rows_are_a_common_prefix(dataset, tmp_path):
    _, _, d = dataset
    inject_dyglib_dataset(d, "toy", _planted(), tmp_path / "inj", "toy_inj", cutoff=CUTOFF, batch_size=2,
                          max_batch_size=5, planted_sha256="x")
    df0, edge0, _, emap0 = _read(d, "toy")
    df1, edge1, _, emap1 = _read(tmp_path / "inj", "toy_inj")
    n_pre = int((df0["ts"] <= CUTOFF).sum())
    assert n_pre == 6
    pd.testing.assert_frame_equal(df1.iloc[:n_pre][["u", "i", "ts", "label", "idx"]].reset_index(drop=True),
                                  df0.iloc[:n_pre][["u", "i", "ts", "label", "idx"]].reset_index(drop=True))
    assert np.array_equal(emap1["event_id"].to_numpy()[:n_pre], emap0["event_id"].to_numpy()[:n_pre])
    assert np.array_equal(edge1[: n_pre + 1], edge0[: n_pre + 1])
    assert (np.diff(df1["ts"].to_numpy()) >= 0).all()


def test_planted_blocks_do_not_cross_chunk_boundaries(dataset, tmp_path):
    _, _, d = dataset
    meta = inject_dyglib_dataset(d, "toy", _planted(), tmp_path / "inj", "toy_inj", cutoff=CUTOFF, batch_size=2,
                                 max_batch_size=5, planted_sha256="x")
    df1, _, nodes, emap1 = _read(tmp_path / "inj", "toy_inj")
    bounds = batch_boundaries(df1["ts"].to_numpy(), 2, True, 5)
    chunk = np.empty(len(df1), dtype=np.int64)
    for k, (s, e) in enumerate(bounds):
        chunk[s:e] = k
    planted_ids = set(_planted()["event_id"])
    eids = emap1["event_id"].to_numpy()
    for u in df1.loc[np.isin(eids, list(planted_ids)), "u"].unique():
        on_day = (df1["u"].to_numpy() == u) & (df1["ts"].to_numpy() == df1.loc[df1["u"] == u, "ts"].max())
        assert len(set(chunk[on_day])) == 1, u  # the citing paper's whole day block is one chunk
    # day 120 holds 28 rows: more than one chunk of 5, so the test exercises the rule
    assert (df1["ts"] == 120).sum() == 28 and len({c for c, t in zip(chunk, df1["ts"]) if t == 120}) > 1
    assert meta["n_long_blocks"] == 0 and meta["max_batch_size"] == 5 and meta["batch_size"] == 2


def test_rejects_unknown_works_and_id_collisions(dataset, tmp_path):
    _, _, d = dataset
    bad = _planted()
    bad.loc[0, "dst_id"] = "nowhere"
    with pytest.raises(ValueError, match="node index"):
        inject_dyglib_dataset(d, "toy", bad, tmp_path / "a", "a", cutoff=CUTOFF, planted_sha256="x")
    clash = _planted()
    clash.loc[0, "event_id"] = 3  # an id the dataset already holds
    with pytest.raises(ValueError, match="collide"):
        inject_dyglib_dataset(d, "toy", clash, tmp_path / "b", "b", cutoff=CUTOFF, planted_sha256="x")
    early = _planted()
    early.loc[0, "t"] = CUTOFF  # a planted row at the cutoff would change the pre-cutoff stream
    with pytest.raises(ValueError, match="after the cutoff"):
        inject_dyglib_dataset(d, "toy", early, tmp_path / "c", "c", cutoff=CUTOFF, planted_sha256="x")


# ----------------------------------------------------------------------------- Task 5


def _outputs(n_pre, n_post, d, seed=0, extra=0):
    rng = np.random.default_rng(seed)
    ids = np.arange(n_pre + n_post + extra, dtype=np.int64)
    scores = pd.DataFrame({"event_id": ids, "p_link": rng.random(len(ids)), "neg_p_link": rng.random(len(ids))})
    emb = {"event_id": ids.copy(), "z_src": rng.standard_normal((len(ids), d)).astype(np.float32),
           "z_dst": rng.standard_normal((len(ids), d)).astype(np.float32)}
    t = np.concatenate([np.full(n_pre, 50), np.full(n_post + extra, 150)])
    events = pd.DataFrame({"event_id": ids, "t": t})
    return scores, emb, events


def _injected_from(orig_scores, orig_emb, n_pre, n_planted, seed=1):
    """An injected scoring: the same pre-cutoff rows, other post-cutoff values, n_planted extra rows."""
    rng = np.random.default_rng(seed)
    n = len(orig_scores) + n_planted
    ids = np.concatenate([orig_scores["event_id"].to_numpy(), PLANTED_BASE + np.arange(n_planted)])
    s = pd.DataFrame({"event_id": ids, "p_link": rng.random(n), "neg_p_link": rng.random(n)})
    s.loc[: n_pre - 1, "p_link"] = orig_scores["p_link"].to_numpy()[:n_pre]
    d = orig_emb["z_src"].shape[1]
    e = {"event_id": ids.copy(), "z_src": rng.standard_normal((n, d)).astype(np.float32),
         "z_dst": rng.standard_normal((n, d)).astype(np.float32)}
    e["z_src"][:n_pre] = orig_emb["z_src"][:n_pre]
    e["z_dst"][:n_pre] = orig_emb["z_dst"][:n_pre]
    return s, e


PLANTED_BASE = 10**9


def _events_inj(events, n_planted):
    return pd.concat([events, pd.DataFrame({"event_id": PLANTED_BASE + np.arange(n_planted), "t": 160})],
                     ignore_index=True)


TOL = {"p_link": 1e-12, "z_src": 1e-12, "z_dst": 1e-12}


def test_injected_outputs_gate_embeddings_not_negatives():
    o_s, o_e, ev = _outputs(40, 20, 3)
    i_s, i_e = _injected_from(o_s, o_e, 40, 5)
    i_s.loc[:39, "neg_p_link"] = o_s["neg_p_link"].to_numpy()[:40] + 0.5  # the negative pool changed
    _, _, rep = injected_tgn_outputs(o_s, o_e, i_s, i_e, _events_inj(ev, 5), 100, drift_tol=TOL, chunk_rows=7)
    assert rep["pre_max_abs_diff_neg_p_link"] == pytest.approx(0.5) and rep["gated"] == sorted(TOL)
    i_s2, i_e2 = _injected_from(o_s, o_e, 40, 5)
    i_e2["z_src"][3, 1] += 1e-5  # visible in float32 (1e-9 would round away)
    with pytest.raises(ValueError, match="z_src"):
        injected_tgn_outputs(o_s, o_e, i_s2, i_e2, _events_inj(ev, 5), 100, drift_tol=TOL, chunk_rows=7)


def test_injected_outputs_take_pre_cutoff_rows_from_the_original():
    o_s, o_e, ev = _outputs(40, 20, 3)
    i_s, i_e = _injected_from(o_s, o_e, 40, 5)
    i_e["z_dst"][5] += 1e-14  # inside the tolerance: the original value is what the cells see
    s, e, rep = injected_tgn_outputs(o_s, o_e, i_s, i_e, _events_inj(ev, 5), 100, drift_tol=TOL, chunk_rows=7)
    assert np.array_equal(e["z_dst"][:40], o_e["z_dst"][:40]) and np.array_equal(e["z_src"][:40], o_e["z_src"][:40])
    assert np.array_equal(s["p_link"].to_numpy()[:40], o_s["p_link"].to_numpy()[:40])
    assert np.array_equal(s["neg_p_link"].to_numpy()[:40], o_s["neg_p_link"].to_numpy()[:40])
    assert rep["n_pre"] == 40 and rep["n_test"] == 20 and rep["n_planted"] == 5
    assert len(s) == 65 and np.array_equal(e["event_id"], s["event_id"].to_numpy())


def test_injected_outputs_gate_peak_memory():
    o_s, o_e, ev = _outputs(150_000, 50_000, 64)
    i_s, i_e = _injected_from(o_s, o_e, 150_000, 1_000)
    tracemalloc.start()
    injected_tgn_outputs(o_s, o_e, i_s, i_e, _events_inj(ev, 1_000), 100, drift_tol=TOL, chunk_rows=10_000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # inputs are allocated before tracing starts; the per-row score columns and id lookups take about 25 MB here
    # (a few 200,000-row arrays); one whole-array float32 difference of z would add 150,000 x 64 x 4 B = 38.4 MB
    # more, and its abs() as much again, so 45 MB separates the chunked path from a whole-array one
    assert peak < 45_000_000, peak


def test_injected_outputs_need_every_event():
    o_s, o_e, ev = _outputs(40, 20, 3)
    i_s, i_e = _injected_from(o_s, o_e, 40, 5)
    with pytest.raises(ValueError, match="missing"):
        injected_tgn_outputs(o_s, o_e, i_s.iloc[:-1], {k: v[:-1] for k, v in i_e.items()}, _events_inj(ev, 5), 100,
                             drift_tol=TOL)
    shuffled = i_s.copy()
    shuffled.loc[[0, 1], "event_id"] = shuffled.loc[[1, 0], "event_id"].to_numpy()
    with pytest.raises(ValueError, match="pre-cutoff"):
        injected_tgn_outputs(o_s, o_e, shuffled, i_e, _events_inj(ev, 5), 100, drift_tol=TOL)


# ----------------------------------------------------------------------------- idea 1 plan, Task 2: a boundary
# inside the pre-cutoff span (learning streams: rows planted in the validation period, cutoff=B)

BOUNDARY = 40  # natural rows on days 10, 25, 40 lie at or before it; days 55, 70, 85 after it


def _planted_inner():
    # p4 (natural row on day 70) and p5 (day 85) plant references on their own days, after the boundary
    return pd.DataFrame({"event_id": [2000, 2001], "src_id": ["p4", "p5"], "dst_id": ["p0", "p1"], "t": [70, 85]})


def test_inject_dataset_with_inner_boundary(dataset, tmp_path):
    _, _, d = dataset
    meta = inject_dyglib_dataset(d, "toy", _planted_inner(), tmp_path / "inj", "toy_inj", cutoff=BOUNDARY,
                                 batch_size=2, max_batch_size=5, planted_sha256="x")
    assert meta["n_planted"] == 2
    df0, edge0, nodes0, emap0 = _read(d, "toy")
    df1, edge1, nodes1, emap1 = _read(tmp_path / "inj", "toy_inj")
    assert (tmp_path / "inj" / "ml_toy_inj_node.npy").read_bytes() == (d / "ml_toy_node.npy").read_bytes()
    assert nodes1.equals(nodes0)
    n_pre = int((df0["ts"] <= BOUNDARY).sum())
    assert n_pre == 3
    cols = ["u", "i", "ts", "label", "idx"]
    pd.testing.assert_frame_equal(df1.iloc[:n_pre][cols].reset_index(drop=True),
                                  df0.iloc[:n_pre][cols].reset_index(drop=True))
    assert np.array_equal(emap1["event_id"].to_numpy()[:n_pre], emap0["event_id"].to_numpy()[:n_pre])
    planted_rows = np.isin(emap1["event_id"].to_numpy(), [2000, 2001])
    assert (df1["ts"].to_numpy()[planted_rows] > BOUNDARY).all()
    assert (np.diff(df1["ts"].to_numpy()) >= 0).all()
    at = _planted_inner()
    at.loc[0, "t"] = BOUNDARY  # a planted row at the boundary would change the shared prefix
    with pytest.raises(ValueError, match="after the cutoff"):
        inject_dyglib_dataset(d, "toy", at, tmp_path / "bad", "bad", cutoff=BOUNDARY, planted_sha256="x")


def _three_spans(n_a=20, n_b=20, n_c=20, dim=3, seed=0):
    """Original outputs over rows before the boundary (t 30), between it and the cutoff (t 70), after (t 150)."""
    rng = np.random.default_rng(seed)
    n = n_a + n_b + n_c
    ids = np.arange(n, dtype=np.int64)
    scores = pd.DataFrame({"event_id": ids, "p_link": rng.random(n), "neg_p_link": rng.random(n)})
    emb = {"event_id": ids.copy(), "z_src": rng.standard_normal((n, dim)).astype(np.float32),
           "z_dst": rng.standard_normal((n, dim)).astype(np.float32)}
    t = np.concatenate([np.full(n_a, 30), np.full(n_b, 70), np.full(n_c, 150)])
    return scores, emb, pd.DataFrame({"event_id": ids, "t": t})


def test_injected_outputs_with_inner_boundary():
    o_s, o_e, ev = _three_spans()
    i_s, i_e = _injected_from(o_s, o_e, 20, 4)  # equal on the first 20 rows (t 30) only
    events = pd.concat([ev, pd.DataFrame({"event_id": PLANTED_BASE + np.arange(4), "t": 70})], ignore_index=True)
    i_e["z_dst"][25] += 0.5  # a row between the boundary and the cutoff may move: it is the learning period
    s, e, rep = injected_tgn_outputs(o_s, o_e, i_s, i_e, events, 50, drift_tol=TOL, chunk_rows=7)
    assert rep["n_pre"] == 20 and rep["n_test"] == 40 and rep["n_planted"] == 4
    assert np.array_equal(s["p_link"].to_numpy()[:20], o_s["p_link"].to_numpy()[:20])
    assert np.array_equal(e["z_src"][:20], o_e["z_src"][:20]) and np.array_equal(e["z_dst"][:20], o_e["z_dst"][:20])
    # rows after the boundary keep the injected scoring's values: exactly the rows with t <= boundary are copied
    assert not np.array_equal(s["p_link"].to_numpy()[20:40], o_s["p_link"].to_numpy()[20:40])
    assert e["z_dst"][25, 0] != o_e["z_dst"][25, 0]
    i_s2, i_e2 = _injected_from(o_s, o_e, 20, 4)
    i_s2.loc[5, "p_link"] += 1e-6  # drift on the shared prefix above the tolerance
    with pytest.raises(ValueError, match="p_link"):
        injected_tgn_outputs(o_s, o_e, i_s2, i_e2, events, 50, drift_tol=TOL, chunk_rows=7)
