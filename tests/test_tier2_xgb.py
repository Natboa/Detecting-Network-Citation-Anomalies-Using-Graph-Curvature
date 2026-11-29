"""Chunked embedding cosine of the tier-2 features (plan 2026-11-29 S4.4/S4.5, Task 1).

At full size the unchunked version gathered two float64 arrays of events x 768 (about 49 GB each); the chunked
one keeps float32 vectors and bounds the per-event work by chunk_events.
"""

import tracemalloc

import numpy as np
import pandas as pd

from citecurv.eval.baselines.tier2_xgb import embedding_cosine


def _toy(n_nodes, n_events, dim, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"w{i}" for i in range(n_nodes)])
    vecs = rng.standard_normal((n_nodes, dim)).astype(np.float32)
    vecs[3] = 0.0  # a zero-norm vector gives NaN
    src = rng.integers(0, n_nodes + 5, n_events)  # ids >= n_nodes are missing from the embeddings
    dst = rng.integers(0, n_nodes + 5, n_events)
    ev = pd.DataFrame({"event_id": np.arange(n_events), "src_id": [f"w{i}" for i in src],
                       "dst_id": [f"w{i}" for i in dst], "t": np.zeros(n_events, dtype=np.int64)})
    return ev, (ids, vecs)


def _reference(ev, emb):
    ids, vecs = emb
    row = {k: i for i, k in enumerate(ids.tolist())}
    out = np.full(len(ev), np.nan)
    for j, (s, d) in enumerate(zip(ev["src_id"], ev["dst_id"])):
        if s in row and d in row:
            a, b = vecs[row[s]].astype(np.float64), vecs[row[d]].astype(np.float64)
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 0 and nb > 0:
                out[j] = float(a @ b) / (na * nb)
    return out


def test_embedding_cosine_chunked_equals_unchunked():
    ev, emb = _toy(40, 1000, 16)
    ref = _reference(ev, emb)
    for chunk in (1, 3, 7, 1000, 5000):
        got = embedding_cosine(ev, emb, chunk_events=chunk)
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7, equal_nan=True)
    assert np.isnan(ref).any() and np.isfinite(ref).any()


def test_embedding_cosine_peak_memory():
    ev, emb = _toy(2_000, 200_000, 64, seed=1)
    tracemalloc.start()
    embedding_cosine(ev, emb, chunk_events=10_000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # an unchunked float64 gather would hold 2 x 200,000 x 64 x 8 B = 204.8 MB; the bound leaves room for the
    # id lookups (a few int64 arrays of n events) and one chunk
    assert peak < 40_000_000, peak
