"""Citation events to DyGLib's JODIE-format files (task S1.7).

``to_jodie(edges_df, node_emb, out_dir, name)`` writes, under ``out_dir``:

- ``ml_{name}.csv``: columns ``u, i, ts, label, idx`` (plus pandas' unnamed index column, as
  upstream ``preprocess_data.py`` writes it). One row per citation event, ordered by
  ``(t, event_id)``; ``u`` cites ``i`` at day ``ts``. Node and edge indices start at 1 because
  DyGLib reserves index 0 for padding (neighbour slots that are empty point at node 0 / edge 0).
  ``label`` is always 0: DyGLib's link-prediction task does not read it, and keeping weak labels
  out of the training files removes one way for them to leak into the encoder.
- ``ml_{name}.npy``: edge features, shape ``(M + 1, 1)`` float32. Row 0 is zero padding; column
  ``DIRECTION_FEAT_INDEX`` holds the citation-direction indicator, +1 on every event ("u cites i").
- ``ml_{name}_node.npy``: node features, shape ``(N + 1, d)`` float32. Row 0 is zero padding and
  row k holds the embedding of the node with index k (SPECTER2 on real data). A node without an
  embedding gets a zero row (``on_missing="zero"``, counted in the meta file) or raises
  (``on_missing="raise"``).
- ``ml_{name}_idmap.npz``: ``work_id[k - 1]`` is the work behind node index k and
  ``event_id[idx - 1]`` the event behind edge index idx (``load_idmap`` returns both as frames),
  so TGN outputs join back to ``event_id``.
- ``ml_{name}_meta.json``: counts, dimensions, the direction column, file names.

Why a constant direction column is not enough on stock DyGLib. DyGLib's TGN
(``models/MemoryModel.py``) turns each event (u, i, t, x_e) into two raw messages, one per
endpoint, both laid out from the receiver's side: ``m_u = [s_u, s_i, phi(t - t_u), x_e]`` and
``m_i = [s_i, s_u, phi(t - t_i), x_e]``. Both carry the same edge-feature row ``x_e``. The
graph-attention embedding reads neighbours from an undirected adjacency list
(``utils/utils.py:get_neighbor_sampler`` files every event under both endpoints with the same edge
id), so attention keys also see the same ``x_e`` from either side. Upstream zero-padding of edge
features to 172 columns changes nothing here. A column that is +1 on every row is therefore
identical in the citing and in the cited endpoint's message: it acts as a constant bias, and the
memory updater cannot tell whether the receiving paper cited or was cited. Bidirectional
messaging erases direction unless the indicator is read relative to the receiver.

Vendored patch P5 (``third_party/DyGLib/PATCHES.md``) does that when DyGLib runs with
``--direction_feat_index 0`` (``citecurv.tgn.train`` passes it from the meta file): the cited
endpoint's message, and every attention key in which the centre node is the cited endpoint of the
neighbouring event, see the column negated. The citing paper sees +1 and the cited paper -1. With
the flag off (upstream default) the column is inert. The decoder (``MergeLayer`` on
``[z_src, z_dst]``) is order-sensitive on its own and needs no patch.

Leak argument (NFR3). Conversion re-indexes; it computes no statistic across events, so no row
carries information from another row. Node features are per-paper text embeddings, fixed at
publication; DyGLib reads a node's features only when that node takes part in an event or appears
as a temporal neighbour with ts < t (``NeighborSampler.find_neighbors_before`` is strict), both of
which happen at or after the paper exists. The label column is constant, so no weak label reaches
training. Index assignment (first appearance in time order) depends only on the order of events,
not on their outcome.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

DIRECTION_FEAT_INDEX = 0
EDGE_FEATURE_NAMES = ("direction",)
REQUIRED_COLUMNS = ("event_id", "src_id", "dst_id", "t")


def _split_embeddings(node_emb):
    """Return (ids, vectors) from a tuple/list or an npz-style mapping with 'ids' and 'vectors'."""
    if isinstance(node_emb, Mapping) or hasattr(node_emb, "files"):
        ids, vectors = node_emb["ids"], node_emb["vectors"]
    else:
        ids, vectors = node_emb
    ids = np.asarray(ids).astype(str)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(ids) != len(vectors):
        raise ValueError(f"embeddings must be ids (N,) and vectors (N, d); got {ids.shape} and {vectors.shape}")
    return ids, vectors


DEFAULT_CHUNK_ROWS = 65536


def _pca_fit(get_rows, n_rows: int, k: int, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (mean, components (d, k), explained variance share) of a PCA over ``n_rows`` fit rows.

    ``get_rows(lo, hi)`` returns fit rows lo..hi-1 as an (hi - lo, d) array; it is called for
    consecutive ranges of at most ``chunk_rows`` rows, twice over (mean, then centred covariance),
    so only one chunk is held as float64 at a time and the working memory is O(chunk_rows * d + d^2)
    whatever ``n_rows`` is. Uses the d x d covariance (float64) rather than an SVD of the rows.
    Each component's sign is fixed (largest-magnitude entry positive) so the output bytes do not
    depend on the eigensolver's sign choice. With all rows in one chunk the arithmetic is that of
    the first version (mean, x - mean, xc.T @ xc / (n - 1)); with several chunks only the order of
    the float64 additions differs.
    """
    bounds = [(lo, min(lo + chunk_rows, n_rows)) for lo in range(0, n_rows, chunk_rows)]
    total = 0.0
    for lo, hi in bounds:
        total = total + get_rows(lo, hi).astype(np.float64).sum(axis=0)
    mean = total / n_rows
    cov = 0.0
    for lo, hi in bounds:
        xc = get_rows(lo, hi).astype(np.float64) - mean
        cov = cov + xc.T @ xc
    cov = cov / max(n_rows - 1, 1)
    eigval, eigvec = np.linalg.eigh(cov)  # ascending
    order = np.argsort(eigval)[::-1][:k]
    comps = eigvec[:, order]
    flip = np.sign(comps[np.abs(comps).argmax(axis=0), np.arange(k)])
    comps = comps * np.where(flip == 0, 1.0, flip)
    total = float(np.clip(eigval, 0, None).sum())
    explained = float(np.clip(eigval[order], 0, None).sum() / total) if total > 0 else 1.0
    return mean, comps, explained


def pca_fit_ids(events: pd.DataFrame, train_end_t):
    """Works whose text may shape the PCA on a dated split, for ``to_jodie(fit_ids=...)``.

    Both endpoints of every event with ``t <= train_end_t``, as a str array in order of first
    appearance by (t, event_id), citing before cited. ``None`` for ``train_end_t`` returns ``None``
    (no split dates: ``to_jodie`` then fits on every embedded work).

    Leak argument. The citing work of such an event is published at t <= train_end_t. The cited
    work is cited at t, so it existed by then and its title and abstract are older than the split
    date; taking it adds no text from the validation or test period. This matters since cited
    works carry text (decided 2026-11-12): on the pilot 299,539 of 309,425 nodes are cited-only
    works. With the first 70 % of the pilot's events as training, a fit on citing works alone (the
    notebook's rule until 2026-11-16) uses 7,189 works; this rule uses 232,209 (counted
    2026-11-16). Works that appear only in later events stay out. A work
    whose recorded publication date is later than an event that cites it (date errors, preprints)
    is still taken: the rule goes by event time.
    """
    if train_end_t is None:
        return None
    tr = events.loc[events["t"] <= train_end_t, ["event_id", "src_id", "dst_id", "t"]]
    tr = tr.sort_values(["t", "event_id"], kind="mergesort")
    interleaved = np.column_stack([tr["src_id"].astype(str).to_numpy(), tr["dst_id"].astype(str).to_numpy()]).ravel()
    return pd.unique(interleaved)


def to_jodie(
    edges_df: pd.DataFrame,
    node_emb,
    out_dir,
    name: str,
    *,
    node_feat_dim: int | None = None,
    on_missing: str = "zero",
    reduce_to: int | None = None,
    fit_ids=None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict:
    """Write the DyGLib dataset ``name`` for the citation events in ``edges_df``.

    Args:
        edges_df: contract ``events`` frame (``event_id``, ``src_id``, ``dst_id``, ``t``); any row
            order. ``event_id`` must be unique.
        node_emb: ``(ids, vectors)``, a mapping/npz with ``ids`` and ``vectors``, or ``None`` for
            all-zero node features (upstream DyGLib's behaviour; needs ``node_feat_dim``).
        out_dir: directory to write into (created if missing).
        name: dataset name; DyGLib's ``--dataset_name``.
        node_feat_dim: required with ``node_emb=None``; otherwise, if given, must equal the
            embedding width (a guard against feeding the wrong embedding file).
        on_missing: ``"zero"`` (zero row, counted in the meta) or ``"raise"`` (KeyError) for a
            work that appears in an event but has no embedding.
        reduce_to: if given, project the embeddings of the works in the graph onto their top
            ``reduce_to`` principal components before writing (PCA, centred on the fitted works).
            DyGLib's TGN sizes each node's memory to the node-feature width
            (``models/MemoryModel.py``: ``memory_dim = node_feat_dim``), so 768-d SPECTER2 vectors
            give a 768-d memory per node; the 2026-11-11 pilot (309,425 nodes) ran out of T4
            memory that way. Works without an embedding keep a zero row, which after centring
            means "the average fitted paper". Recorded in the meta as ``node_feat_reduction``.
        fit_ids: with ``reduce_to``, fit the PCA only on these works (those without an embedding
            or outside the graph are ignored). Pass the training-period works on a dated split so
            the projection uses no text from validation or test papers (``pca_fit_ids``); ``None``
            fits on every embedded work in the graph.
        chunk_rows: works per step when the node features are filled, and fit rows per step of the
            PCA (see ``_pca_fit``). Beyond the embedding array itself and the output, memory is
            one chunk, so millions of 768-d vectors fit (2026-11-16; the first version held two
            float64 copies of every fit row and of every projected row). It changes no result
            beyond float rounding, and nothing at all while the works fit in one chunk.

    Returns:
        The meta dict, also written to ``ml_{name}_meta.json``.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in edges_df.columns]
    if missing_cols:
        raise ValueError(f"edges_df lacks columns {missing_cols}")
    if edges_df["event_id"].duplicated().any():
        raise ValueError("edges_df has duplicate event_id values")
    if on_missing not in ("zero", "raise"):
        raise ValueError("on_missing must be 'zero' or 'raise'")
    chunk_rows = int(chunk_rows)
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1; got {chunk_rows}")

    ev = edges_df.loc[:, list(REQUIRED_COLUMNS)].copy()
    ev["event_id"] = ev["event_id"].astype(np.int64)
    ev["t"] = ev["t"].astype(np.int64)
    ev["src_id"] = ev["src_id"].astype(str)
    ev["dst_id"] = ev["dst_id"].astype(str)
    ev = ev.sort_values(["t", "event_id"], kind="mergesort").reset_index(drop=True)

    # node index = first appearance in canonical order, src before dst within a row
    interleaved = np.column_stack([ev["src_id"].to_numpy(), ev["dst_id"].to_numpy()]).ravel()
    work_ids = pd.unique(interleaved)
    node_index = {w: k + 1 for k, w in enumerate(work_ids)}

    n_events, n_nodes = len(ev), len(work_ids)
    jodie = pd.DataFrame(
        {
            "u": ev["src_id"].map(node_index).to_numpy(np.int64),
            "i": ev["dst_id"].map(node_index).to_numpy(np.int64),
            "ts": ev["t"].to_numpy(np.int64),
            "label": np.zeros(n_events, dtype=np.int64),
            "idx": np.arange(1, n_events + 1, dtype=np.int64),
        }
    )

    edge_feat = np.zeros((n_events + 1, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
    edge_feat[1:, DIRECTION_FEAT_INDEX] = 1.0

    n_missing = 0
    reduction = None
    if node_emb is None:
        if reduce_to is not None:
            raise ValueError("reduce_to needs embeddings; got node_emb=None")
        if node_feat_dim is None:
            raise ValueError("node_feat_dim is required when node_emb is None")
        node_feat = np.zeros((n_nodes + 1, int(node_feat_dim)), dtype=np.float32)
    else:
        ids, vectors = _split_embeddings(node_emb)
        if node_feat_dim is not None and int(node_feat_dim) != vectors.shape[1]:
            raise ValueError(f"node_feat_dim={node_feat_dim} but embeddings have width {vectors.shape[1]}")
        row_of = pd.Series(np.arange(len(ids)), index=pd.Index(ids))
        if row_of.index.has_duplicates:
            raise ValueError("embedding ids are not unique")
        rows = row_of.reindex(work_ids)
        absent = rows.isna().to_numpy()
        if absent.any() and on_missing == "raise":
            raise KeyError(f"no embedding for {int(absent.sum())} works, e.g. {list(work_ids[absent][:5])}")
        n_missing = int(absent.sum())
        present = np.flatnonzero(~absent)                     # node positions (0-based) that have a vector
        src_rows = rows.to_numpy()[present].astype(np.int64)  # their rows in `vectors`
        mean = comps = None
        out_dim = vectors.shape[1]
        if reduce_to is not None:
            k = int(reduce_to)
            if not 0 < k < vectors.shape[1]:
                raise ValueError(f"reduce_to={reduce_to} must be between 1 and the width {vectors.shape[1]} (exclusive)")
            fit_rows = src_rows
            if fit_ids is not None:
                # both sides as str arrays: with an object array on either side numpy's isin loops in
                # Python over every pair (1.4 million fit ids x 1.8 million works never finished, 2026-11-23)
                fit_rows = src_rows[np.isin(np.asarray(work_ids[present]).astype(str),
                                            np.asarray(list(fit_ids)).astype(str))]
            n_fit = len(fit_rows)
            if k > n_fit:
                raise ValueError(f"reduce_to={k} needs at least {k} fitted works; got {n_fit}")
            mean, comps, explained = _pca_fit(lambda lo, hi: vectors[fit_rows[lo:hi]], n_fit, k, chunk_rows)
            out_dim = k
            reduction = {
                "method": "pca",
                "from_dim": int(vectors.shape[1]),
                "to_dim": k,
                "n_fit": n_fit,
                "fit_restricted": fit_ids is not None,
                "explained_variance": explained,
            }
        node_feat = np.zeros((n_nodes + 1, out_dim), dtype=np.float32)
        for lo in range(0, len(present), chunk_rows):
            block = vectors[src_rows[lo:lo + chunk_rows]]
            if comps is not None:
                block = ((block.astype(np.float64) - mean) @ comps).astype(np.float32)
            node_feat[present[lo:lo + chunk_rows] + 1] = block

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "csv": f"ml_{name}.csv",
        "edge_feat": f"ml_{name}.npy",
        "node_feat": f"ml_{name}_node.npy",
        "idmap": f"ml_{name}_idmap.npz",
    }
    jodie.to_csv(out / files["csv"])
    np.save(out / files["edge_feat"], edge_feat)
    np.save(out / files["node_feat"], node_feat)
    np.savez(
        out / files["idmap"],
        work_id=np.asarray(work_ids, dtype=str),
        event_id=ev["event_id"].to_numpy(np.int64),
    )

    meta = {
        "name": name,
        "n_events": n_events,
        "n_nodes": n_nodes,
        "node_feat_dim": int(node_feat.shape[1]),
        "edge_feat_dim": int(edge_feat.shape[1]),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "direction_feat_index": DIRECTION_FEAT_INDEX,
        "n_missing_embeddings": n_missing,
        "node_feat_reduction": reduction,
        "t_min": int(ev["t"].min()) if n_events else None,
        "t_max": int(ev["t"].max()) if n_events else None,
        "files": files,
    }
    (out / f"ml_{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def shuffle_dyglib_dataset(data_dir, name: str, shuffled_t: pd.DataFrame, out_dir, out_name: str) -> dict:
    """Write ``ml_<out_name>.*`` in ``out_dir``: the DyGLib dataset ``name`` of ``data_dir`` with new event times
    (the S4.3 timestamp-shuffle check scores this stream with a checkpoint trained on the original).

    shuffled_t: frame ``event_id, t`` covering exactly the dataset's events (e.g. the output of
    ``pipeline.shuffle_test_timestamps``). The node feature file and the idmap's ``work_id`` array are copied
    unchanged: the checkpoint reads node features by node index, so a re-run of ``to_jodie`` (node index = first
    appearance, which the new times change) would feed it other nodes' features. Events are re-sorted by
    (t, event_id) with their new t; each keeps its ``u``, ``i`` and edge-feature row; ``idx`` is renumbered
    1..M; the idmap's ``event_id`` follows the new order. Raises ValueError when the event id sets differ.
    Returns the new meta (``n_moved`` = events whose t changed, ``source_name``).
    """
    import shutil

    data_dir, out = Path(data_dir), Path(out_dir)
    df = pd.read_csv(data_dir / f"ml_{name}.csv", index_col=0)
    edge = np.load(data_dir / f"ml_{name}.npy")
    with np.load(data_dir / f"ml_{name}_idmap.npz", allow_pickle=False) as z:
        work_id, eid = z["work_id"], z["event_id"].astype(np.int64)
    new = pd.Series(shuffled_t["t"].to_numpy(dtype=np.int64), index=shuffled_t["event_id"].to_numpy(dtype=np.int64))
    if new.index.has_duplicates or len(new) != len(eid) or not np.isin(eid, new.index.to_numpy()).all():
        raise ValueError("shuffled_t must hold exactly the dataset's event ids, once each")
    new_t = new.reindex(eid).to_numpy(dtype=np.int64)
    order = np.lexsort((eid, new_t))  # by t, then event_id
    out_df = pd.DataFrame({"u": df["u"].to_numpy()[order], "i": df["i"].to_numpy()[order], "ts": new_t[order],
                           "label": df["label"].to_numpy()[order], "idx": np.arange(1, len(df) + 1, dtype=np.int64)})
    out_edge = np.concatenate([edge[:1], edge[1:][order]], axis=0)
    out.mkdir(parents=True, exist_ok=True)
    files = {"csv": f"ml_{out_name}.csv", "edge_feat": f"ml_{out_name}.npy", "node_feat": f"ml_{out_name}_node.npy",
             "idmap": f"ml_{out_name}_idmap.npz"}
    out_df.to_csv(out / files["csv"])
    np.save(out / files["edge_feat"], out_edge)
    shutil.copyfile(data_dir / f"ml_{name}_node.npy", out / files["node_feat"])
    np.savez(out / files["idmap"], work_id=work_id, event_id=eid[order])
    meta_path = data_dir / f"ml_{name}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    old_t = df["ts"].to_numpy(dtype=np.int64)
    meta.update({"name": out_name, "source_name": name, "n_events": int(len(out_df)),
                 "n_moved": int((new_t != old_t).sum()),
                 "t_min": int(new_t.min()) if len(new_t) else None, "t_max": int(new_t.max()) if len(new_t) else None,
                 "files": files})
    (out / f"ml_{out_name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _day_order(day_rows: pd.DataFrame, cap: int, rng) -> tuple[np.ndarray, int, int]:
    """Row order of one post-cutoff day (Design notes of plan 2026-11-29, "Row placement"): each citing paper's
    natural and planted rows form one block; for a day longer than one inference chunk (cap rows), blocks holding
    planted rows are placed first-fit into the day's chunks and natural rows fill the remaining room in order,
    a natural block being split only where a chunk must be filled exactly. Returns (positions into day_rows,
    n_long_blocks, n_split_natural_blocks)."""
    u = day_rows["u"].to_numpy()
    planted = day_rows["_planted"].to_numpy()
    first = pd.unique(u[~planted])
    only_planted = [x for x in pd.unique(u[planted]) if x not in set(first)]
    order_u = list(first)
    for x in only_planted:  # a citing paper with no natural row that day: a seeded position in the day
        order_u.insert(int(rng.integers(0, len(order_u) + 1)), x)
    pos_of = {x: [] for x in order_u}
    for k in np.flatnonzero(~planted):
        pos_of[u[k]].append(int(k))
    for k in np.flatnonzero(planted):
        pos_of[u[k]].append(int(k))
    blocks = [(x, pos_of[x], bool(planted[pos_of[x]].any())) for x in order_u]
    n = len(day_rows)
    if n <= cap:
        return np.array([p for _, ps, _ in blocks for p in ps], dtype=np.int64), 0, 0
    n_bins = -(-n // cap)
    sizes = [cap] * (n_bins - 1) + [n - cap * (n_bins - 1)]
    bins = [[] for _ in range(n_bins)]
    free = list(sizes)
    rest, n_long = [], 0
    for _, ps, _ in sorted((b for b in blocks if b[2]), key=lambda b: -len(b[1])):
        k = next((j for j in range(n_bins) if free[j] >= len(ps)), None)
        if k is None:
            n_long += 1
            rest.append(ps)  # longer than any room left: filled in below, across chunks
            continue
        bins[k].extend(ps)
        free[k] -= len(ps)
    # what is left (long planted blocks, then natural blocks in order) fills the remaining room chunk by chunk, so
    # every chunk but the last is exactly full and the chunk boundaries stay where batch_boundaries puts them
    fill = [*rest, *(ps for _, ps, has in blocks if not has)]
    flat = [p for ps in fill for p in ps]
    ends = np.cumsum([len(ps) for ps in fill])
    i, cuts = 0, []
    for j in range(n_bins):
        if free[j]:
            bins[j].extend(flat[i:i + free[j]])
            i += free[j]
            cuts.append(i)
    n_split = int(sum(1 for c in cuts[:-1] if c not in set(ends.tolist())))
    return np.array([p for b in bins for p in b], dtype=np.int64), n_long, n_split


def inject_dyglib_dataset(data_dir, name: str, planted: pd.DataFrame, out_dir, out_name: str, *, cutoff: int,
                          batch_size: int = 200, max_batch_size: int | None = None, planted_sha256: str,
                          seed: int = 0) -> dict:
    """Write ``ml_<out_name>.*`` in ``out_dir``: the DyGLib dataset ``name`` of ``data_dir`` plus the planted events
    of S4.5 (plan 2026-11-29, Task 4), to be scored with a checkpoint trained on the original.

    planted: frame ``event_id, src_id, dst_id, t`` with every t after ``cutoff`` and ids the dataset does not hold.
    The node feature file is copied byte for byte and the idmap's ``work_id`` array is kept, so each work keeps its
    node index (a rerun of ``to_jodie`` would renumber nodes by first appearance); a planted row takes its works'
    node indices, ``label`` 0 and the edge feature ``to_jodie`` writes for every event (``direction`` = 1.0).
    Pre-cutoff rows are copied unchanged as a common prefix; each post-cutoff day is ordered by ``_day_order`` with
    the inference chunk ``max_batch_size or 10 * batch_size`` (the same ``batch_boundaries`` settings as
    ``infer_tgn``), so a planted row lands in its citing paper's chunk. ``idx`` is 1..M in file order and the
    idmap's ``event_id`` follows it. Raises ValueError when a planted work has no node index, an id collides, or a
    planted t is not after the cutoff. Returns the new meta.
    """
    import shutil

    from citecurv.tgn.infer import batch_boundaries  # noqa: F401  (the chunk rule this layout matches)

    data_dir, out = Path(data_dir), Path(out_dir)
    df = pd.read_csv(data_dir / f"ml_{name}.csv", index_col=0)
    edge = np.load(data_dir / f"ml_{name}.npy")
    with np.load(data_dir / f"ml_{name}_idmap.npz", allow_pickle=False) as z:
        work_id, eid = z["work_id"].astype(str), z["event_id"].astype(np.int64)
    ts = df["ts"].to_numpy(dtype=np.int64)
    if np.any(np.diff(ts) < 0):
        raise ValueError(f"ml_{name}.csv is not time-sorted")
    p = planted[["event_id", "src_id", "dst_id", "t"]].copy()
    p_ids = p["event_id"].to_numpy(dtype=np.int64)
    if np.isin(p_ids, eid).any() or pd.Series(p_ids).duplicated().any():
        raise ValueError("planted event ids collide with the dataset's or with each other")
    if (p["t"].to_numpy(dtype=np.int64) <= int(cutoff)).any():
        raise ValueError("every planted event must lie after the cutoff")
    node_of = pd.Series(np.arange(1, len(work_id) + 1, dtype=np.int64), index=work_id)
    pu = node_of.reindex(p["src_id"].astype(str).to_numpy()).to_numpy()
    pi = node_of.reindex(p["dst_id"].astype(str).to_numpy()).to_numpy()
    if np.isnan(pu.astype(float)).any() or np.isnan(pi.astype(float)).any():
        raise ValueError("a planted work has no node index in the dataset")
    template = np.zeros((1, edge.shape[1]), dtype=edge.dtype)
    template[0, DIRECTION_FEAT_INDEX] = 1.0
    nat = pd.DataFrame({"u": df["u"].to_numpy(np.int64), "i": df["i"].to_numpy(np.int64), "ts": ts,
                        "event_id": eid, "_src": np.arange(1, len(df) + 1), "_planted": False})
    pl = pd.DataFrame({"u": pu.astype(np.int64), "i": pi.astype(np.int64), "ts": p["t"].to_numpy(np.int64),
                       "event_id": p_ids, "_src": 0, "_planted": True}).sort_values("event_id", kind="stable")
    pre = nat[nat["ts"] <= int(cutoff)]
    post = pd.concat([nat[nat["ts"] > int(cutoff)], pl], ignore_index=True)
    cap = int(max_batch_size or 10 * batch_size)
    rng = np.random.default_rng(seed)
    parts, n_long, n_split = [pre], 0, 0
    for _, day in post.groupby("ts", sort=True):
        day = day.reset_index(drop=True)
        order, nl, ns = _day_order(day, cap, rng)
        parts.append(day.iloc[order])
        n_long += nl
        n_split += ns
    rows = pd.concat(parts, ignore_index=True)
    m = len(rows)
    out_df = pd.DataFrame({"u": rows["u"].to_numpy(np.int64), "i": rows["i"].to_numpy(np.int64),
                           "ts": rows["ts"].to_numpy(np.int64), "label": np.zeros(m, dtype=np.int64),
                           "idx": np.arange(1, m + 1, dtype=np.int64)})
    src = rows["_src"].to_numpy(np.int64)
    out_edge = np.concatenate([edge[:1], np.where(src[:, None] > 0, edge[np.maximum(src, 0)], template)], axis=0)
    out.mkdir(parents=True, exist_ok=True)
    files = {"csv": f"ml_{out_name}.csv", "edge_feat": f"ml_{out_name}.npy", "node_feat": f"ml_{out_name}_node.npy",
             "idmap": f"ml_{out_name}_idmap.npz"}
    out_df.to_csv(out / files["csv"])
    np.save(out / files["edge_feat"], out_edge)
    shutil.copyfile(data_dir / f"ml_{name}_node.npy", out / files["node_feat"])
    np.savez(out / files["idmap"], work_id=work_id, event_id=rows["event_id"].to_numpy(np.int64))
    meta_path = data_dir / f"ml_{name}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update({"name": out_name, "source_name": name, "n_events": int(m), "n_planted": int(len(pl)),
                 "n_long_blocks": int(n_long), "n_split_natural_blocks": int(n_split), "batch_size": int(batch_size),
                 "max_batch_size": int(cap), "planted_sha256": str(planted_sha256), "cutoff": int(cutoff),
                 "t_min": int(out_df["ts"].min()) if m else None, "t_max": int(out_df["ts"].max()) if m else None,
                 "files": files})
    (out / f"ml_{out_name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_idmap(out_dir, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(nodes, events)``: ``nodes`` has ``node_idx, work_id``; ``events`` has ``idx, event_id``."""
    with np.load(Path(out_dir) / f"ml_{name}_idmap.npz", allow_pickle=False) as z:
        work_id, event_id = z["work_id"], z["event_id"]
    nodes = pd.DataFrame({"node_idx": np.arange(1, len(work_id) + 1, dtype=np.int64), "work_id": work_id.astype(str)})
    events = pd.DataFrame({"idx": np.arange(1, len(event_id) + 1, dtype=np.int64), "event_id": event_id})
    return nodes, events
