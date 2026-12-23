"""Real-case records of the combined learner (plan 2026-12-15 idea 1, Task 6; rulings R4, R14, R23, R32, R34, R35).
NOT pinned: a fix here falls under the amendment rule and remakes only the real-case records (report.RECORD_CODE).

- learner_real_intervals: comparison D. report_s45.real_track_records can only make `full` minus a method, so the
  pairs are built here on report_s43.paired_paper_bootstrap_both (which takes row_mask), cluster_keys and
  interval_record. The batch map of the stored real track is required: without it the "batch" clustering silently
  equals the citing-paper one (R34).
- unseen_identity_mask: one row set for every pair of comparison D (section 7.1): a test positive is dropped when its
  citing or cited work is an endpoint of a retraction-positive event with t <= C; negatives are kept.
- positive_cluster_counts / unseen_floor: the floor of the unseen-identities view (40 positive events and 5 positive
  clusters under each clustering).
- The retraction-notice rule (Maor's word of 2026-12-23 on the proposal of 2026-12-22): a citation leaves every
  real-case reading, positive or negative, when its citing work is a notice about the work it cites. T: the citing
  work's title starts with one of NOTICE_WORDS; S: the rest of that title, after the notice word and the filler words
  are taken off, equals the cited work's title, or the cited title without its own notice prefix; both lower-cased
  with everything but letters and digits taken out. A missing title on either side keeps the row. The notice words
  are the count cell's of 2026-12-22 (k0-k2-results/notice_cell.py); its fillers are taken off as whole words, one at
  a time (filler fix, Maor's word of 2026-12-23): the citing title matches after the notice word alone or after the
  notice word and any number of leading fillers, the cited title as it is or with its notice word and every leading
  filler off. Until that fix the fillers carried no word boundary ("Retracted: Research on X" lost the "Re" of
  "Research").
  title_table / read_titles, notice_keep, and_keep, notice_counts, notice_count_check.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from citecurv.eval.learner.decide import REAL_CLUSTERINGS, UNSEEN_FLOOR

NOTICE_WORDS = ("retracted", "retraction", "withdrawn", "withdrawal", "removed", "removal", "expression of concern",
                "erratum", "corrigendum", "correction", "addendum", "notice of", "publisher's note")
NOTICE_RULE = "retraction notices left out (T and S, Maor's word of 2026-12-23)"
_APOS = str.maketrans({"\u2019": "'", "\u2018": "'", "`": "'"})
_T_RE = re.compile(r"^\W*(" + "|".join(re.escape(x) for x in NOTICE_WORDS) + r")\b", re.I)
NOTICE_FILLERS = ("article", "notice", "note", "notification", "statement", "to", "of", "for", "on", "regarding",
                  "re")
_T_HEAD = re.compile(r"^\W*(?:" + "|".join(re.escape(x) for x in NOTICE_WORDS) + r")\b\W*", re.I)
_FILLER = re.compile(r"(?:" + "|".join(re.escape(x) for x in NOTICE_FILLERS) + r")\b\W*", re.I)


def unseen_identity_mask(natural_events, event_labels, cutoff_c) -> pd.Series:
    """event_id -> keep over natural_events (event_id, src_id, dst_id, t): False exactly for the positives with
    t > cutoff_c whose citing or cited work is an endpoint of a positive with t <= cutoff_c. The known works are
    looked up by hash (pandas isin): np.isin on text ids loops over every known id (13+ minutes on Drive's stream)."""
    ev = natural_events
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    lab = event_labels.set_index(event_labels["event_id"].to_numpy(dtype=np.int64))["label"]
    y = lab.reindex(ids).fillna(0).to_numpy(dtype=np.int64)
    t = ev["t"].to_numpy(dtype=np.int64)
    src, dst = ev["src_id"].astype(str), ev["dst_id"].astype(str)
    early = (y == 1) & (t <= int(cutoff_c))
    known = pd.Index(pd.unique(np.concatenate([src.to_numpy()[early], dst.to_numpy()[early]])))
    later = (y == 1) & (t > int(cutoff_c))
    drop = later & (src.isin(known).to_numpy() | dst.isin(known).to_numpy())
    return pd.Series(~drop, index=ids, name="keep")


# ----------------------------------------------------------------------------- the retraction-notice rule


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def _cores(title: str) -> list:
    """The normalised forms of a title: without its leading notice word, then without each further leading filler
    word, one at a time (each a whole word); a title without a notice word has one form, itself."""
    t = title.translate(_APOS)
    m = _T_HEAD.match(t)
    if not m:
        return [_norm(t)]
    rest = t[m.end():]
    out = [_norm(rest)]
    f = _FILLER.match(rest)
    while f and f.end():
        rest = rest[f.end():]
        out.append(_norm(rest))
        f = _FILLER.match(rest)
    return out


def notice_word(title):
    """The notice word a title starts with (lower case), or None (also for a missing title)."""
    if not isinstance(title, str):
        return None
    m = _T_RE.match(title.translate(_APOS))
    return m.group(1).lower() if m else None


def title_table(works: pd.DataFrame, cited_joint: pd.DataFrame) -> pd.Series:
    """work_id (str) -> title (str) from works.parquet and cited_joint.parquet frames (work_id, title): a missing
    title is no entry, and a title of works wins over cited_joint's (the count cell's join)."""
    both = pd.concat([cited_joint[["work_id", "title"]], works[["work_id", "title"]]], ignore_index=True)
    both = both.dropna(subset=["title"]).drop_duplicates("work_id", keep="last")
    return pd.Series(both["title"].astype(str).to_numpy(), index=both["work_id"].astype(str).to_numpy())


def read_titles(works_path, cited_joint_path) -> pd.Series:
    """title_table of the two Drive files, reading only their work_id and title columns."""
    return title_table(pd.read_parquet(works_path, columns=["work_id", "title"]),
                       pd.read_parquet(cited_joint_path, columns=["work_id", "title"]))


def notice_keep(events, titles: pd.Series) -> pd.Series:
    """event_id -> keep over events (event_id, src_id, dst_id): False exactly for the rows with T and S (module
    docstring). T is worked out once per distinct citing work; the text of S only on the T rows."""
    ids = events["event_id"].to_numpy(dtype=np.int64)
    src = events["src_id"].astype(str)
    works = pd.Index(pd.unique(src.to_numpy()))
    cit_titles = titles.reindex(works)
    has = cit_titles.notna().to_numpy()
    t_works = works[has][[notice_word(x) is not None for x in cit_titles[has]]]
    t_rows = np.flatnonzero(src.isin(t_works).to_numpy())
    keep = np.ones(len(ids), dtype=bool)
    if len(t_rows):
        cit = src.to_numpy()[t_rows]
        dst = events["dst_id"].astype(str).to_numpy()[t_rows]
        cit_cores = {w: [c for c in _cores(titles[w]) if c] for w in pd.unique(cit)}
        cited = titles.reindex(pd.Index(pd.unique(dst)))
        cited = cited[cited.notna()]
        plain = {w: _norm(x) for w, x in cited.items()}
        core = {w: _cores(x)[-1] for w, x in cited.items()}
        for i, (a, b) in enumerate(zip(cit, dst)):
            p = plain.get(b)
            if not p:
                continue
            forms = {p, core[b]} - {""}
            if any(c in forms for c in cit_cores[a]):
                keep[t_rows[i]] = False
    return pd.Series(keep, index=ids, name="keep")


def and_keep(view, notice: pd.Series) -> pd.Series:
    """A view's keep Series (None: every row) joined with the notice rule: an event the rule never saw stays as the
    view says; with view None, the rule alone."""
    if view is None:
        return notice.copy()
    n = notice.reindex(view.index).fillna(True).to_numpy(dtype=bool)
    return pd.Series(view.to_numpy(dtype=bool) & n, index=view.index, name="keep")


def notice_counts(events, labels, notice: pd.Series, views: dict) -> dict:
    """{view: {"rows", "positives"}}: the rows of events (the scored test rows) inside each view (Series event_id ->
    keep, or None for every row) that the notice rule takes out, and the positives among them."""
    ids = events["event_id"].to_numpy(dtype=np.int64)
    y = labels.set_index(labels["event_id"].to_numpy(dtype=np.int64))["label"].reindex(ids).fillna(0).to_numpy()
    gone = ~notice.reindex(ids).fillna(True).to_numpy(dtype=bool)
    out = {}
    for name, view in views.items():
        inside = np.ones(len(ids), dtype=bool) if view is None else view.reindex(ids).fillna(False).to_numpy(dtype=bool)
        m = gone & inside
        out[name] = {"rows": int(m.sum()), "positives": int((m & (y == 1)).sum())}
    return out


def notice_count_check(counts: dict, expected: dict) -> None:
    """ValueError naming every difference between notice_counts' counts and the expected ones ({view: {"rows" and/or
    "positives": n}}); a view or key the counts lack is a difference."""
    diff = [f"{v} {k}: {(counts.get(v) or {}).get(k)} instead of {n}" for v, want in expected.items()
            for k, n in want.items() if (counts.get(v) or {}).get(k) != n]
    if diff:
        raise ValueError("the retraction-notice count differs from the expected count: " + "; ".join(diff))


def positive_cluster_counts(events, labels, batches, row_mask) -> dict:
    """{"n_pos": positive events kept, "src", "dst", "batch": distinct clusters among them} over the rows of events
    (the scored test rows of the view) inside row_mask (None: every row)."""
    from citecurv.eval.report_s43 import cluster_keys

    keys = cluster_keys(events, labels, batches)
    ids = events["event_id"].to_numpy(dtype=np.int64)
    y = labels.set_index(labels["event_id"].to_numpy(dtype=np.int64))["label"].reindex(ids).fillna(0).to_numpy()
    keep = (y == 1)
    if row_mask is not None:
        keep &= row_mask.reindex(ids).fillna(False).to_numpy(dtype=bool)
    pos = ids[keep]
    return {"n_pos": int(len(pos)), **{k: int(keys[k].reindex(pos).nunique()) for k in REAL_CLUSTERINGS}}


def unseen_floor(counts: dict, floor=UNSEEN_FLOOR) -> bool:
    """The view leads only with at least min_events positive events and min_clusters clusters under each clustering
    (rulings R23, R32)."""
    return counts["n_pos"] >= int(floor["min_events"]) and all(counts[k] >= int(floor["min_clusters"])
                                                               for k in REAL_CLUSTERINGS)


def learner_real_intervals(pairs: list, labels, events, batches, *, row_mask=None, n_draws=1000, seed=0,
                           view=None) -> list[dict]:
    """Interval records (report_s43.interval_record, AP and AUROC from one set of draws) of left - right for each
    (left name, left frame, right name, right frame) in pairs; frames in the scores.parquet layout (model runs as
    stored, with NaN on cold rows; other methods through as_scores_frame). row_mask: Series event_id -> keep (the
    unseen-identities view). batches: {work_id: batch id}, required. Each record carries per_key {clustering: {lo,
    hi, n_clusters}}."""
    from citecurv.eval.report_s43 import cluster_keys, interval_record, paired_paper_bootstrap_both

    if not batches:
        raise ValueError("learner_real_intervals needs the stored real track's batch map: without it the 'batch' "
                         "clustering silently equals the citing-paper one")
    keys = cluster_keys(events[["event_id", "src_id", "dst_id"]], labels, batches)
    vname = view or ("unseen" if row_mask is not None else "scored")
    out = []
    for lname, lframe, rname, rframe in pairs:
        both = paired_paper_bootstrap_both([(lframe, rframe)], labels, keys, n_draws=n_draws, seed=seed,
                                           row_mask=row_mask)
        for m in ("ap", "auroc"):
            rec = interval_record((lname, rname), f"{vname}:{m}", both[m], 0, [], "real")
            out.append(rec)
    return out


def claim_intervals(records: list, left: str, comparators, *, metric: str, view: str) -> dict:
    """{comparator: {clustering: {point, lo, hi}}} for claim 3 from learner_real_intervals' records."""
    out = {}
    for rec in records:
        a, b = rec["comparison"]
        if a != left or b not in comparators or rec["view"] != f"{view}:{metric}":
            continue
        out[b] = {k: {"point": float(rec["delta"]), "lo": float(rec["per_key"][k]["lo"]),
                      "hi": float(rec["per_key"][k]["hi"])} for k in REAL_CLUSTERINGS}
    missing = [c for c in comparators if c not in out]
    if missing:
        raise ValueError(f"claim 3: no {view}:{metric} interval of {left} against {missing}")
    return out


LABEL_VIEWS = ("all", "citing_side", "cited_side", "per_citing_paper", "per_cited_paper")


def real_rows(sides: dict, natural_run: pd.DataFrame, event_labels: pd.DataFrame, masks: dict) -> list[dict]:
    """Per-row real-case numbers (plan 7.1, review C3): for every side (method -> frame with event_id and total or
    score) and every view (name -> Series event_id -> keep, or None for every row), AUROC, AP, P@100 and R@1000 on the
    scored natural test rows (split "test", not cold), with the citing-side, cited-side and per-paper views of
    eval.metrics.label_views. Rows a side leaves NaN are counted in n_nan and left out of that side's numbers."""
    from citecurv.eval.metrics import label_views, ranking_metrics
    from citecurv.pipeline import label_sources

    run = natural_run
    scored = run[(run["split"] == "test") & ~run["cold_start"].to_numpy(dtype=bool)]
    ids = scored["event_id"].to_numpy(dtype=np.int64)
    lab = event_labels.set_index(event_labels["event_id"].to_numpy(dtype=np.int64))
    y = lab["label"].reindex(ids).fillna(0).to_numpy().astype(np.int64)
    src = label_sources(ids, event_labels)
    src_ids, dst_ids = scored["src_id"].to_numpy(), scored["dst_id"].to_numpy()
    out = []
    for method, f in sides.items():
        col = "total" if "total" in f.columns else "score"
        s = pd.Series(f[col].to_numpy(dtype=float), index=f["event_id"].to_numpy(dtype=np.int64)).reindex(ids).to_numpy()
        for view, keep in masks.items():
            k = np.ones(len(ids), dtype=bool) if keep is None else keep.reindex(ids).fillna(False).to_numpy(dtype=bool)
            finite = np.isfinite(s)
            n_nan = int((k & ~finite).sum())
            k = k & finite
            got = {"all": ranking_metrics(s[k], y[k])}
            if src is not None:
                got.update(label_views(s[k], y[k], src[0][k], src[1][k], src_ids[k], dst_ids[k]))
            for lv in LABEL_VIEWS:
                if lv not in got:
                    continue
                m = got[lv]
                out.append({"method": method, "view": view, "label view": lv, "n": m["n"], "n_pos": m["n_pos"],
                            "n_nan": n_nan, "AUROC": m["auroc"], "AP": m["ap"], "P@100": m["p_at_100"],
                            "R@1000": m["found_at_1000"] / m["n_pos"] if m["n_pos"] else float("nan")})
    return out
