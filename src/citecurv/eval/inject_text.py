"""Stage T: age-matched rings whose text similarity follows the natural citations (plan addendum
docs/superpowers/plans/2026-12-21-stage-t-addendum.md; idea 1 plan section 12b, ruling R21).

Task T1 (this part): the text vectors, the pair cosine, the fourteen-bin target table, the donor rule, the candidate
walk of the recipients, and `reach_table`, the read-only reach check M0 (addendum section 4.4) that runs this code
before the generator itself is built.

- Every cosine has the arithmetic of `tier2_xgb.embedding_cosine` (float64 dot products of the float32 rows, divided
  by float64 norms per node; NaN where a vector is missing or has zero norm).
- Bins (addendum 3.2): the cosine quantiles at 1, 5, 10, 20, ..., 90, 95 and 99 % of the scored natural citations of
  slice works in the 365 days before a cartel's window cut the axis into fourteen bins; deciles 1 and 10 are split
  into three bins in natural proportions, so every decile keeps a share of 0.10. Bin and decile numbers are 0-based.
- Donors (3.1): a field and a window start as `inject._pick_members`; an anchor drawn uniformly among the window's
  papers with a vector; the neighbourhood is the M papers of the window nearest the anchor ("all" or None: the whole
  window); the donors are drawn uniformly from it.
- Candidates (3.3 step 3): the walk of `inject._pick_recipients` outward from the target day (on equal gaps the
  earlier paper first), at most K papers and only those within DAY_CAP days of the target day.

Leak boundary: nothing here reads a label, a model score or a run folder; `reach_table` reads natural events, works,
the vectors and the scored natural cosines, and returns counts and shares only. It computes no reference overlap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from citecurv.eval.inject import (OBVIOUSNESS, _eligible_works, _field_ages, _first_concept, _natural_ages,
                                  _pub_days)
from citecurv.eval.inject_run import WINDOW_FRACTIONS

BIN_QUANTILES = (0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
BIN_SHARES = (0.01, 0.04, 0.05, *(0.10,) * 8, 0.05, 0.04, 0.01)            # 14 bins, each decile 0.10
TEXT_GROUPS = (("age_matched", "blatant"), ("age_matched", "moderate"), ("age_matched", "subtle"))
GROUP_INDEX = {"blatant": 3, "moderate": 4, "subtle": 5}                     # k of inject_run.GROUPS
DAY_CAP = 30
REF_DAYS = 365
MIN_REF_ROWS = 100
CS_CONCEPT = "C41008148"                                                     # OpenAlex level-0 "Computer science"
_DECILE_OF_BIN = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9], dtype=np.int64)
_CHUNK = 500_000


# ----------------------------------------------------------------------------- vectors and cosines


@dataclass
class VectorTable:
    ids: np.ndarray          # str, as given (a repeated id maps to its last row)
    vectors: np.ndarray      # the rows, in their own dtype (float32 on the full run)
    norms: np.ndarray        # float64 norm of every row
    _pos: pd.Series = None   # id -> row

    def row_of(self, ids) -> np.ndarray:
        """Row of each id, -1 when the id has no vector."""
        return self._pos.reindex(np.asarray(ids).astype(str)).fillna(-1).to_numpy(dtype=np.int64)

    def has(self, ids) -> np.ndarray:
        return self.row_of(ids) >= 0


def vector_table(ids, vectors) -> VectorTable:
    """The text vectors with their float64 norms (a repeated id keeps its last row, as embedding_cosine)."""
    vectors = np.asarray(vectors)
    if not np.issubdtype(vectors.dtype, np.floating):
        vectors = vectors.astype(np.float32)
    index = pd.Index(np.asarray(ids).astype(str))
    pos = pd.Series(np.arange(len(index), dtype=np.int64), index=index)
    pos = pos[~pos.index.duplicated(keep="last")]
    norms = np.empty(len(index), dtype=np.float64)
    for lo in range(0, len(index), _CHUNK):
        hi = min(lo + _CHUNK, len(index))
        norms[lo:hi] = np.linalg.norm(vectors[lo:hi].astype(np.float64), axis=1)
    return VectorTable(ids=np.asarray(index), vectors=vectors, norms=norms, _pos=pos)


def pair_cosine(table: VectorTable, src_ids, dst_ids) -> np.ndarray:
    """Cosine of each (src, dst) pair, with embedding_cosine's arithmetic; NaN where a vector is missing or of zero
    norm."""
    si, di = table.row_of(src_ids), table.row_of(dst_ids)
    out = np.full(len(si), np.nan)
    rows = np.flatnonzero((si >= 0) & (di >= 0))
    for lo in range(0, len(rows), _CHUNK):
        r = rows[lo:lo + _CHUNK]
        a = table.vectors[si[r]].astype(np.float64)
        b = table.vectors[di[r]].astype(np.float64)
        norm = table.norms[si[r]] * table.norms[di[r]]
        dot = np.einsum("ij,ij->i", a, b)
        nz = norm > 0
        cos = np.full(len(r), np.nan)
        cos[nz] = dot[nz] / norm[nz]
        out[r] = cos
    return out


def _cos_matrix(table: VectorTable, a_ids, b_ids) -> np.ndarray:
    """Cosines of every (a, b) pair as a len(a) x len(b) matrix: the same float64 arithmetic as pair_cosine, with the
    dot products taken as one matrix product (equal to pair_cosine within float rounding, about 1e-16)."""
    ra, rb = table.row_of(a_ids), table.row_of(b_ids)
    out = np.full((len(ra), len(rb)), np.nan)
    ia, ib = np.flatnonzero(ra >= 0), np.flatnonzero(rb >= 0)
    if not len(ia) or not len(ib):
        return out
    a = table.vectors[ra[ia]].astype(np.float64)
    b = table.vectors[rb[ib]].astype(np.float64)
    dot = a @ b.T
    norm = np.outer(table.norms[ra[ia]], table.norms[rb[ib]])
    cos = np.full(dot.shape, np.nan)
    nz = norm > 0
    cos[nz] = dot[nz] / norm[nz]
    out[np.ix_(ia, ib)] = cos
    return out


def _later_cos(table, cand_ids, cand_days, donor_ids, donor_days):
    """(cosine matrix candidates x donors, mask of donors published strictly after each candidate)."""
    cos = _cos_matrix(table, cand_ids, donor_ids)
    later = np.asarray(donor_days, dtype=float)[None, :] > np.asarray(cand_days, dtype=float)[:, None]
    return cos, later


def mean_cosine_to(table: VectorTable, cand_ids, cand_days, donor_ids, donor_days) -> np.ndarray:
    """Each candidate's mean pair cosine to the donors published after it (3.3 step 4); NaN when no donor is later
    (no donor can cite it) or when one of those cosines is NaN."""
    cos, later = _later_cos(table, cand_ids, cand_days, donor_ids, donor_days)
    n = later.sum(axis=1)
    s = np.where(later, cos, 0.0).sum(axis=1)
    out = np.full(len(n), np.nan)
    out[n > 0] = s[n > 0] / n[n > 0]
    return out


# ----------------------------------------------------------------------------- the target table


def reference_cosine(events, slice_ids, table: VectorTable, *, k_cold: int = 3) -> pd.DataFrame:
    """t and cosine of the natural rows that cite a slice work and are scored (not cold at k_cold on `events`),
    rows with a NaN cosine left out, sorted by t. `events` is the natural stream."""
    from citecurv.data.cited import prior_citation_counts

    ev = events.reset_index(drop=True)
    scored = np.asarray(prior_citation_counts(ev)) >= int(k_cold)
    in_slice = ev["dst_id"].astype(str).isin({str(w) for w in slice_ids}).to_numpy()
    m = scored & in_slice
    cos = pair_cosine(table, ev.loc[m, "src_id"].astype(str).to_numpy(), ev.loc[m, "dst_id"].astype(str).to_numpy())
    out = pd.DataFrame({"t": ev.loc[m, "t"].to_numpy(dtype=np.int64), "cosine": cos})
    out = out[np.isfinite(out["cosine"].to_numpy())]
    return out.sort_values("t", kind="stable").reset_index(drop=True)


def bin_edges(ref: pd.DataFrame, w0, *, ref_days: int = REF_DAYS) -> np.ndarray:
    """The 13 inner bin edges for a window starting at w0: the BIN_QUANTILES (numpy's linear rule) of the reference
    cosines with w0 - ref_days <= t < w0. Raises ValueError on fewer than MIN_REF_ROWS rows."""
    t = ref["t"].to_numpy()
    m = (t >= int(w0) - int(ref_days)) & (t < int(w0))
    c = ref["cosine"].to_numpy(dtype=float)[m]
    if len(c) < MIN_REF_ROWS:
        raise ValueError(f"bin_edges: {len(c)} reference rows in the {ref_days} days before {w0}, "
                         f"fewer than {MIN_REF_ROWS}")
    return np.quantile(c, BIN_QUANTILES)


def bin_of(cos, edges) -> np.ndarray:
    """Bin 0..13 of each cosine (a value equal to an edge goes to the upper bin); NaN -> -1."""
    c = np.asarray(cos, dtype=float)
    out = np.searchsorted(np.asarray(edges, dtype=float), c, side="right").astype(np.int64)
    out[~np.isfinite(c)] = -1
    return out


def decile_of_bin(b) -> np.ndarray:
    """Decile 0..9 of each bin 0..13; -1 stays -1."""
    b = np.asarray(b, dtype=np.int64)
    out = np.full(b.shape, -1, dtype=np.int64)
    ok = b >= 0
    out[ok] = _DECILE_OF_BIN[b[ok]]
    return out


# ----------------------------------------------------------------------------- donors and candidates


def candidate_walk(cand_days, target_day, *, k, day_cap=DAY_CAP) -> np.ndarray:
    """Positions of cand_days (ascending) in the walk order of inject._pick_recipients outward from target_day (on
    equal gaps the earlier paper first), at most k of them and only those within day_cap days of target_day."""
    d = np.asarray(cand_days, dtype=float)
    target = float(target_day)
    pos = int(np.searchsorted(d, target))
    lo = int(np.searchsorted(d, target - day_cap, "left")) if np.isfinite(day_cap) else 0
    hi = int(np.searchsorted(d, target + day_cap, "right")) if np.isfinite(day_cap) else len(d)
    below = np.arange(min(pos, hi) - 1, lo - 1, -1, dtype=np.int64)   # walked downward
    above = np.arange(max(pos, lo), hi, dtype=np.int64)               # walked upward
    both = np.concatenate([below, above])
    dist = np.abs(d[both] - target)
    order = both[np.argsort(dist, kind="stable")]                     # ties: the lower (earlier) side first
    return order[: max(int(k), 0)]


def _neighbourhood_value(m):
    if m is None or (isinstance(m, str) and m == "all"):
        return None
    return int(m)


def pick_donors(rng, cand, n_donors, window_days, t_last, table: VectorTable, *, neighbourhood):
    """(w0, anchor id, donor ids) for one cartel, or None when no window holds n_donors papers with a vector.
    cand: one field's eligible papers (work_id, t), sorted by (t, work_id). The window start is drawn as
    inject._pick_members draws it (a start whose whole window ends by t_last preferred); the anchor uniformly among
    the window's papers; the donors uniformly without replacement from the `neighbourhood` papers of the window with
    the highest cosine to the anchor (the anchor first; None or "all": the whole window)."""
    m = _neighbourhood_value(neighbourhood)
    if m is not None and m < int(n_donors):
        raise ValueError(f"neighbourhood {m} is smaller than the {n_donors} donors")
    cand = cand[table.has(cand["work_id"].astype(str).to_numpy())]
    t = cand["t"].to_numpy()
    ids = cand["work_id"].astype(str).to_numpy()
    starts = np.unique(t)
    count = np.searchsorted(t, starts + window_days, "right") - np.searchsorted(t, starts, "left")
    valid = starts[count >= n_donors]
    inside = valid[valid + window_days <= t_last]
    if len(inside):
        valid = inside
    if not len(valid):
        return None
    w0 = int(rng.permutation(valid)[0])
    lo, hi = np.searchsorted(t, w0, "left"), np.searchsorted(t, w0 + window_days, "right")
    window = ids[lo:hi]
    a = int(rng.integers(len(window)))
    anchor = window[a]
    if m is None or m >= len(window):
        pool = window
    else:
        cos = _cos_matrix(table, [anchor], window)[0]
        key = np.where(np.isfinite(cos), -cos, np.inf)
        key[a] = -np.inf                                               # the anchor counts as its own nearest
        pool = window[np.argsort(key, kind="stable")[:m]]
    donors = rng.choice(pool, size=int(n_donors), replace=False)
    return w0, str(anchor), [str(x) for x in donors]


# ----------------------------------------------------------------------------- M0: the reach table


REACH_RULE = ("a setting reaches when, on every level, at least 10 % of recipients have a candidate in decile 1 and "
              "at least 10 % one in decile 10 (addendum 4.4)")


def _field_column(works):
    return works["field"] if "field" in works else works["concepts"].map(_first_concept)


def _concept_shares(works) -> dict:
    f = _field_column(works).astype(object).where(lambda s: s.notna(), "none").astype(str)
    share = f.value_counts(normalize=True)
    return {"top10": [[str(k), float(v)] for k, v in share.head(10).items()],
            CS_CONCEPT: float(share.get(CS_CONCEPT, 0.0)), "n_works": int(len(f))}


def _deciles(c) -> list | None:
    c = np.asarray(c, dtype=float)
    if len(c) < MIN_REF_ROWS:
        return None
    return [float(x) for x in np.quantile(c, np.arange(1, 10) / 10)]


def _q(x, q):
    return float(np.quantile(x, q)) if len(x) else None


def reach_table(events, works, *, node_ids, exclude_ids, table: VectorTable, ref, cutoff, ladder,
                n_cartels=200, seed=0) -> dict:
    """M0 (addendum 4.4): per ladder setting (M, K) and level, n_cartels simulated cartels drawn as 3.1 and 3.3
    steps 1 to 4 after the cutoff, each with its own window and bin edges, and no edges or quota. Per level: the
    share of recipients whose candidate set reaches decile 1 and decile 10 (by the candidates' mean cosine to the
    later donors), the share of donor-recipient pairs (every candidate, every later donor) in each decile, the
    median and 90th percentile of |day - target day| of the walk's first citable candidate (the paper the age rule
    alone would take, which this simulation uses as the recipient) and of the farthest candidate, the share of
    cartels with a recipient slot holding fewer than K candidates within the cap, and the share of slots taken by
    the walk's fallback. Also the share of slice works per first concept, the natural decile edges of the reference
    year beside those of the scored test-period rows for three window starts, the setting's verdict under
    REACH_RULE, and the run time. Simulated cartels are independent (members are not removed between them).
    events: the natural stream; works: the slice works; ref: reference_cosine of the natural stream; exclude_ids:
    the exclusion set of addendum 3.4. Reads no label, no score and no run folder."""
    t_start = time.perf_counter()
    nodes = {str(w) for w in node_ids}
    wk = works[works["work_id"].astype(str).isin(nodes)].reset_index(drop=True)
    t_last = int(np.nanmax(_pub_days(wk).to_numpy()))
    t_min = int(cutoff) + 1
    L = t_last - t_min
    if L <= 0:
        raise ValueError(f"no publication day after the cutoff {cutoff} among the node works")
    windows = {lv: int(round(f * L)) for lv, f in WINDOW_FRACTIONS.items()}
    slice_ids = set(wk["work_id"].astype(str))
    excl = {str(w) for w in (exclude_ids or ())}
    info_all = _eligible_works(wk, t_min, excl)
    old_all = _eligible_works(wk, None, excl)
    info = info_all[table.has(info_all["work_id"].to_numpy())].reset_index(drop=True)
    old = old_all[table.has(old_all["work_id"].to_numpy())].reset_index(drop=True)
    nat = _natural_ages(events[events["dst_id"].astype(str).isin(slice_ids)], wk)
    fields = sorted(info["field"].unique())
    donor_frames = {f: g.reset_index(drop=True) for f, g in info.groupby("field", sort=True)}
    old_by_field = {}
    for f, g in old.groupby("field", sort=True):
        g = g.reset_index(drop=True)
        old_by_field[f] = (g["work_id"].to_numpy(), g["t"].to_numpy(dtype=np.int64),
                           pd.Series(np.arange(len(g)), index=g["work_id"].to_numpy()))
    edge_cache: dict = {}

    def edges_at(w0):
        if w0 not in edge_cache:
            edge_cache[w0] = bin_edges(ref, w0)
        return edge_cache[w0]

    settings = []
    for (m_raw, k_raw) in ladder:
        m, k = _neighbourhood_value(m_raw), int(k_raw)
        levels = {}
        for li, (_, level) in enumerate(TEXT_GROUPS):
            preset = OBVIOUSNESS[level]
            s_lo, s_hi = preset["size_range"]
            rng = np.random.default_rng([int(seed), GROUP_INDEX[level]])
            placed_n = unplaced = n_slots = reach1 = reach10 = fallback = short_cartels = 0
            pair_dec = np.zeros(10, dtype=np.int64)
            gaps, far_gaps = [], []
            for _ in range(int(n_cartels)):
                size = int(rng.integers(s_lo, s_hi + 1))
                n_rec = min(max(int(round(0.4 * size)), 1), size - 1)
                placed = None
                for f in rng.permutation(np.array(fields, dtype=object)):
                    placed = pick_donors(rng, donor_frames[f], size - n_rec, windows[level], t_last, table,
                                         neighbourhood=m)
                    if placed is not None:
                        break
                if placed is None:
                    unplaced += 1
                    continue
                placed_n += 1
                w0, _, donors = placed
                dpos = old_by_field[f][2]
                o_ids, o_days, _ = old_by_field[f]
                donor_days = o_days[dpos.reindex(donors).to_numpy(dtype=np.int64)]
                edges = edges_at(w0)
                used = set(dpos.reindex(donors).to_numpy(dtype=np.int64).tolist())
                was_short = False
                for a in rng.choice(_field_ages(nat, f, w0, ref_days=REF_DAYS), size=n_rec):
                    n_slots += 1
                    target = float(donor_days.mean()) - float(a)
                    walk = candidate_walk(o_days, target, k=k + len(used))
                    walk = np.array([p for p in walk if p not in used], dtype=np.int64)[:k]
                    was_short |= len(walk) < k
                    mc = mean_cosine_to(table, o_ids[walk], o_days[walk], donors, donor_days)
                    ok = np.isfinite(mc)
                    if not ok.any():
                        full = candidate_walk(o_days, target, k=len(o_days), day_cap=np.inf)
                        full = [p for p in full if p not in used and o_days[p] < donor_days.max()]
                        if not full:
                            continue
                        fallback += 1
                        walk = np.array(full[:1], dtype=np.int64)
                        mc = mean_cosine_to(table, o_ids[walk], o_days[walk], donors, donor_days)
                        ok = np.isfinite(mc)
                        if not ok.any():
                            continue
                    cset = walk[ok]
                    dec = decile_of_bin(bin_of(mc[ok], edges))
                    reach1 += int((dec == 0).any())
                    reach10 += int((dec == 9).any())
                    cos, later = _later_cos(table, o_ids[cset], o_days[cset], donors, donor_days)
                    pd_ = decile_of_bin(bin_of(cos[later], edges))
                    pair_dec += np.bincount(pd_[pd_ >= 0], minlength=10)
                    gap = np.abs(o_days[cset] - target)
                    gaps.append(float(gap[0]))
                    far_gaps.append(float(gap.max()))
                    used.add(int(cset[0]))
                short_cartels += int(was_short)
            n_pairs = int(pair_dec.sum())
            levels[level] = {
                "n_cartels": placed_n, "n_unplaced": unplaced, "window_days": windows[level],
                "n_recipients": n_slots,
                "share_reach_decile1": reach1 / n_slots if n_slots else 0.0,
                "share_reach_decile10": reach10 / n_slots if n_slots else 0.0,
                "pair_decile_shares": [float(x) / n_pairs if n_pairs else 0.0 for x in pair_dec],
                "n_pairs": n_pairs,
                "day_gap_median": _q(gaps, 0.5), "day_gap_p90": _q(gaps, 0.9),
                "day_gap_far_median": _q(far_gaps, 0.5), "day_gap_far_p90": _q(far_gaps, 0.9),
                "share_cartels_fewer_than_k": short_cartels / placed_n if placed_n else 0.0,
                "share_fallback": fallback / n_slots if n_slots else 0.0,
            }
        reaches = all(r["share_reach_decile1"] >= 0.10 and r["share_reach_decile10"] >= 0.10 for r in levels.values())
        settings.append({"neighbourhood": m_raw, "n_candidates": k_raw, "levels": levels, "reaches": bool(reaches)})

    t_ref = ref["t"].to_numpy()
    test = ref["cosine"].to_numpy(dtype=float)[t_ref > int(cutoff)]
    drift = []
    for w0 in (int(cutoff) + 1, int(cutoff) + 90, int(cutoff) + 180):
        m_ = (t_ref >= w0 - REF_DAYS) & (t_ref < w0)
        drift.append({"w0": w0, "reference_deciles": _deciles(ref["cosine"].to_numpy(dtype=float)[m_]),
                      "test_deciles": _deciles(test)})
    return {"concept_shares": _concept_shares(works), "settings": settings, "drift": drift,
            "reach_rule": REACH_RULE, "n_cartels": int(n_cartels), "seed": int(seed),
            "n_members_without_vector": {"donor_pool": int(len(info_all) - len(info)),
                                         "recipient_pool": int(len(old_all) - len(old))},
            "seconds": float(time.perf_counter() - t_start)}
