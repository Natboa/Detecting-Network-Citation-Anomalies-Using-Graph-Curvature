"""The retraction-notice rule of the real-case reading (Maor's word of 2026-12-23 on the proposal of 2026-12-22, with
the filler fix) and the hashed unseen-identities mask (records_real).

A citation leaves every real-case reading when its citing work's title starts with a notice word (T) and the rest of
that title equals the cited work's title (S), both normalised. The reference implementations below are the count
cell of 2026-12-22 (k0-k2-results/notice_cell.py, sha256 9e0233867d88...) and the np.isin loop the repository had
until this change, kept word for word so the library is checked against what produced the approved counts.
"""

import re
import time

import numpy as np
import pandas as pd
import pytest

from citecurv.eval.learner import records_real as RR
from citecurv.eval.learner.records_real import (NOTICE_WORDS, and_keep, notice_count_check, notice_counts,
                                               notice_keep, notice_word, read_titles, title_table,
                                               unseen_identity_mask)

# ----------------------------------------------------------------------------- the count cell's rule, word for word

_WORDS = ["retracted", "retraction", "withdrawn", "withdrawal", "removed", "removal", "expression of concern",
          "erratum", "corrigendum", "correction", "addendum", "notice of", "publisher's note"]
_APOS = str.maketrans({"\u2019": "'", "\u2018": "'", "`": "'"})
_T_RE = re.compile(r"^\W*(" + "|".join(re.escape(x) for x in _WORDS) + r")\b", re.I)
_STRIP = re.compile(r"^\W*(?:" + "|".join(re.escape(x) for x in _WORDS) + r")\b"
                    r"(?:\W+(?:article|notice|note|notification|statement|to|of|for|on|regarding|re))*\W*", re.I)


def _t_word(title):
    if not isinstance(title, str):
        return None
    m = _T_RE.match(title.translate(_APOS))
    return m.group(1).lower() if m else None


def _norm(text):
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def reference_leaving(ev, works, cj) -> set:
    """Event ids with T and S, as notice_cell.py computes them."""
    ev = ev.copy()
    ev["src_id"], ev["dst_id"] = ev["src_id"].astype(str), ev["dst_id"].astype(str)
    TITLE = pd.concat([cj, works]).dropna(subset=["title"]).drop_duplicates("work_id", keep="last")
    TITLE = pd.Series(TITLE["title"].astype(str).to_numpy(), index=TITLE["work_id"].astype(str).to_numpy())
    src_titles = ev["src_id"].map(TITLE)
    uniq = pd.Series(src_titles.dropna().unique())
    tw_map = dict(zip(uniq, uniq.map(_t_word)))
    T = src_titles.map(tw_map).notna()
    core_of = {wid: _norm(_STRIP.sub("", t.translate(_APOS), count=1)) for wid, t in TITLE.items()}
    plain_of = {wid: _norm(t) for wid, t in TITLE.items()}
    cit_core = ev["src_id"].map(core_of)
    cited_plain = ev["dst_id"].map(plain_of)
    cited_core = ev["dst_id"].map(core_of)
    s_unknown = cited_plain.isna() | cited_plain.eq("")
    ok_cit = (~s_unknown) & cit_core.notna() & cit_core.ne("")
    s_plain = ok_cit & (cit_core == cited_plain)
    s_core = ok_cit & cited_core.ne("") & (cit_core == cited_core)
    S = s_plain | s_core
    return set(ev.loc[(T & S).to_numpy(), "event_id"].astype(np.int64).tolist())


def reference_unseen(natural_events, event_labels, cutoff_c) -> pd.Series:
    """records_real.unseen_identity_mask as it was before the hashed lookup (np.isin on text ids)."""
    ev = natural_events
    ids = ev["event_id"].to_numpy(dtype=np.int64)
    lab = event_labels.set_index(event_labels["event_id"].to_numpy(dtype=np.int64))["label"]
    y = lab.reindex(ids).fillna(0).to_numpy(dtype=np.int64)
    t = ev["t"].to_numpy(dtype=np.int64)
    src, dst = ev["src_id"].astype(str).to_numpy(), ev["dst_id"].astype(str).to_numpy()
    early = (y == 1) & (t <= int(cutoff_c))
    known = set(src[early]) | set(dst[early])
    later = (y == 1) & (t > int(cutoff_c))
    drop = later & (np.isin(src, list(known)) | np.isin(dst, list(known)))
    return pd.Series(~drop, index=ids, name="keep")


# ----------------------------------------------------------------------------- small helpers


def titles_of(pairs: dict, cited: dict = None):
    """(works, cited_joint) frames from {work_id: title} (None for a missing title)."""
    works = pd.DataFrame({"work_id": list(pairs), "title": list(pairs.values())})
    cited = cited or {}
    cj = pd.DataFrame({"work_id": list(cited), "title": list(cited.values())}, columns=["work_id", "title"])
    return works, cj


def events_of(rows):
    return pd.DataFrame(rows, columns=["event_id", "src_id", "dst_id"]).astype({"event_id": np.int64})


def leaving(rows, works, cj=None) -> set:
    cj = cj if cj is not None else pd.DataFrame({"work_id": [], "title": []})
    keep = notice_keep(events_of(rows), title_table(works, cj))
    return set(keep.index[~keep.to_numpy()].tolist())


# ----------------------------------------------------------------------------- the rule


def test_the_thirteen_notice_words_of_the_count():
    # broken: a word added, dropped or respelled against the count of 2026-12-22
    assert tuple(NOTICE_WORDS) == tuple(_WORDS) and len(NOTICE_WORDS) == 13


def test_a_notice_about_the_cited_work_leaves():
    works, _ = titles_of({"N": "Retraction Note: Deep nets for citation graphs", "P": "Deep nets for citation graphs"})
    assert leaving([(1, "N", "P")], works) == {1}


def test_a_notice_leaves_whatever_its_label():
    # broken: the rule reads the label (positives only, or negatives only)
    works, _ = titles_of({"N1": "Retracted: Graph curvature in practice", "P1": "Graph curvature in practice",
                          "N2": "Retraction notice to: A study of cartels", "P2": "A study of cartels"})
    ev = events_of([(1, "N1", "P1"), (2, "N2", "P2"), (3, "P1", "P2")])
    keep = notice_keep(ev, title_table(works, pd.DataFrame({"work_id": [], "title": []})))
    labels = pd.DataFrame({"event_id": [1, 2, 3], "label": [1, 0, 0]})
    assert keep.to_dict() == {1: False, 2: False, 3: True}
    got = notice_counts(ev, labels, keep, {"main": None})
    assert got == {"main": {"rows": 2, "positives": 1}}


def test_a_renamed_retracted_article_that_cites_others_stays():
    # broken: T alone takes the row out (4,806 test rows, mostly retracted research papers, not notices)
    works, _ = titles_of({"R": "RETRACTED ARTICLE: Online scheduling of campus networks",
                          "O": "Emerging trends in big data processing"})
    assert leaving([(1, "R", "O")], works) == set()


def test_a_paper_titled_correction_of_errors_stays():
    works, _ = titles_of({"C": "Correction of Errors in Satellite Clock Models", "O": "Satellite clock models"})
    assert leaving([(1, "C", "O")], works) == set()


def test_a_cited_title_stored_with_its_own_retracted_prefix_is_matched():
    # broken: S compares with the cited title as it is only (112 rows of the count matched only this way)
    works, _ = titles_of({"N": "Retraction Note: Facial expression recognition with local patterns",
                          "P": "RETRACTED ARTICLE: Facial expression recognition with local patterns",
                          "M": "Retracted: News text classification on hybrid deep learning",
                          "Q": "[Retracted] News Text Classification on Hybrid Deep Learning"})
    assert leaving([(1, "N", "P"), (2, "M", "Q")], works) == {1, 2}


def test_a_missing_title_on_either_side_keeps_the_row():
    works, _ = titles_of({"N": "Retracted: Graph curvature in practice", "M": None})
    # cited work without any title; citing work without a title (None, and not in the table at all)
    assert leaving([(1, "N", "absent"), (2, "M", "N"), (3, "nowhere", "N")], works) == set()


def test_normalisation_case_punctuation_and_apostrophes():
    works, _ = titles_of({"N": "Publisher\u2019s Note:  Ricci-Flow, on Citation Graphs!",
                          "P": "ricci flow on citation graphs",
                          "E": "Expression of Concern: Ricci flow on citation graphs",
                          "W": "  Withdrawn - Ricci flow on citation graphs."})
    assert leaving([(1, "N", "P"), (2, "E", "P"), (3, "W", "P")], works) == {1, 2, 3}


def test_a_notice_about_another_work_stays():
    works, _ = titles_of({"N": "Retraction Note: Paper A", "A": "Paper A", "B": "Paper B"})
    assert leaving([(1, "N", "A"), (2, "N", "B")], works) == {1}


def test_works_titles_win_over_cited_joint():
    # broken: cited_joint's title wins, or a work missing from works.parquet loses its cited_joint title
    works, cj = titles_of({"N": "Retraction: Paper A", "A": "Paper A", "Z": None},
                          {"A": "Something else", "B": "Paper B", "Z": "Paper Z"})
    t = title_table(works, cj)
    assert t["A"] == "Paper A" and t["B"] == "Paper B" and t["Z"] == "Paper Z"
    assert leaving([(1, "N", "A")], works, cj) == {1}


def test_read_titles_reads_both_files(tmp_path):
    works, cj = titles_of({"N": "Retraction: Paper A", "A": "Paper A"}, {"A": "x", "B": "Paper B"})
    works.assign(pub_date="2020-01-01").to_parquet(tmp_path / "works.parquet")
    cj.assign(ref_ids=None).to_parquet(tmp_path / "cited_joint.parquet")
    t = read_titles(tmp_path / "works.parquet", tmp_path / "cited_joint.parquet")
    assert t.to_dict() == {"N": "Retraction: Paper A", "A": "Paper A", "B": "Paper B"}


def _random_titles(rng, n_works):
    base = ["graph curvature in practice", "a study of citation cartels", "deep nets for x", "Paper A",
            "Errors in Satellite Clock Models", "Notice of violation", "Removal of noise in images", "",
            "Ricci flow on citation graphs", "Online scheduling", "Research on graphs", "On the theory of cartels",
            "Toward fair citations", "Note on curvature"]
    prefix = ["", "", "", "Retracted: ", "RETRACTED ARTICLE: ", "Retraction Note: ", "Retraction notice to ",
              "Correction to: ", "Erratum: ", "Publisher\u2019s Note: ", "[Retracted] ", "Withdrawn: ",
              "Expression of Concern: ", "Notice of Retraction: ", "Corrigendum ", "Addendum to ", "removed. "]
    titles = {}
    for i in range(n_works):
        if rng.random() < 0.07:
            titles[f"W{i}"] = None
        else:
            b = base[rng.integers(len(base))]
            b = b.upper() if rng.random() < 0.2 else b
            titles[f"W{i}"] = prefix[rng.integers(len(prefix))] + b + ("." if rng.random() < 0.3 else "")
    return titles


_FILL = {"article", "notice", "note", "notification", "statement", "to", "of", "for", "on", "regarding", "re"}


def _toks(title):
    return _norm(title.translate(_APOS)).split()


def _forms_by_words(title, all_forms):
    """The filler-fix rule worked out on word lists (an independent reading of records_real._cores)."""
    w = _toks(title)
    for word in _WORDS:
        n = _toks(word)
        if w[:len(n)] == n:
            rest, out = w[len(n):], [w[len(n):]]
            while rest and rest[0] in _FILL:
                rest = rest[1:]
                out.append(rest)
            out = [" ".join(x) for x in out]
            return out if all_forms else out[-1]
    return [" ".join(w)] if all_forms else " ".join(w)


def reference_fixed(ev, works, cj) -> set:
    TITLE = pd.concat([cj, works]).dropna(subset=["title"]).drop_duplicates("work_id", keep="last")
    TITLE = dict(zip(TITLE["work_id"].astype(str), TITLE["title"].astype(str)))
    out = set()
    for e, a, b in zip(ev["event_id"], ev["src_id"].astype(str), ev["dst_id"].astype(str)):
        if a not in TITLE or b not in TITLE or _t_word(TITLE[a]) is None:
            continue
        forms = {" ".join(_toks(TITLE[b])), _forms_by_words(TITLE[b], False)} - {""}
        if any(c and c in forms for c in _forms_by_words(TITLE[a], True)):
            out.add(int(e))
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_same_rows_as_a_word_by_word_reading_on_made_up_titles(seed):
    # broken: any marker, filler, normalisation or join that differs from the rule (the count cell's notice words,
    # whole-word fillers taken off one at a time)
    rng = np.random.default_rng(seed)
    titles = _random_titles(rng, 300)
    ids = list(titles)
    works = pd.DataFrame({"work_id": ids[:220], "title": [titles[w] for w in ids[:220]]})
    cj_ids = ids[150:] + ["W5", "W6"]
    cj = pd.DataFrame({"work_id": cj_ids, "title": [("Other " + str(titles[w])) if w in ("W5", "W6") else titles[w]
                                                    for w in cj_ids]})
    n = 6000
    ev = pd.DataFrame({"event_id": np.arange(n, dtype=np.int64),
                       "src_id": [ids[i] for i in rng.integers(0, 320, n) % 300],
                       "dst_id": [ids[i] for i in rng.integers(0, 300, n)]})
    ref = reference_fixed(ev, works, cj)
    keep = notice_keep(ev, title_table(works, cj))
    assert len(ref) > 50, "the made-up stream holds too few notices to compare"
    assert ref != reference_leaving(ev, works, cj), "the made-up titles do not tell the fix from the count cell"
    assert set(keep.index[~keep.to_numpy()].tolist()) == ref
    assert keep.index.equals(pd.Index(ev["event_id"].to_numpy(dtype=np.int64)))


@pytest.mark.parametrize("citing, cited", [
    ("Retracted: Research on Network Security Awareness", "Research on Network Security Awareness"),
    ("Retraction Note to: On the Theory of Graph Curvature", "On the Theory of Graph Curvature"),
    ("Retracted: Online Tourism Recommendation", "Online Tourism Recommendation"),
    ("Retracted Article: Ricci flow on citation graphs", "Ricci flow on citation graphs"),
    ("Retraction Note: On the Theory of Graph Curvature", "RETRACTED ARTICLE: On the Theory of Graph Curvature"),
    ("Retraction: Toward ubiquitous healthcare", "Toward ubiquitous healthcare"),
])
def test_fillers_come_off_as_whole_words(citing, cited):
    # broken: a filler cut out of a word ("Re" of "Research", "On" of "Online", "To" of "Toward"), or only the
    # notice word with all fillers taken off at once (a title that starts with "On" itself)
    works, _ = titles_of({"N": citing, "P": cited})
    assert leaving([(1, "N", "P")], works) == {1}


def test_a_filler_inside_a_word_is_not_taken_off_against_a_shorter_title():
    works, _ = titles_of({"N": "Retracted: Research on X", "P": "search on X", "M": "Retracted: Online Tourism",
                          "Q": "line Tourism"})
    assert leaving([(1, "N", "P"), (2, "M", "Q")], works) == set()


def test_text_is_worked_out_only_for_the_t_rows(monkeypatch):
    # broken: the cited-side text normalised over the whole stream (7,956,456 rows on Drive)
    calls = []
    real = RR._norm

    def counting(text):
        calls.append(text)
        return real(text)

    monkeypatch.setattr(RR, "_norm", counting)
    n = 20000
    titles = {f"W{i}": f"Ordinary paper number {i}" for i in range(2000)}
    titles["N"] = "Retraction Note: Ordinary paper number 7"
    works = pd.DataFrame({"work_id": list(titles), "title": list(titles.values())})
    rng = np.random.default_rng(0)
    src = [f"W{i}" for i in rng.integers(0, 2000, n)]
    src[:3] = ["N", "N", "N"]
    dst = [f"W{i}" for i in rng.integers(0, 2000, n)]
    dst[0] = "W7"
    ev = pd.DataFrame({"event_id": np.arange(n, dtype=np.int64), "src_id": src, "dst_id": dst})
    keep = notice_keep(ev, title_table(works, pd.DataFrame({"work_id": [], "title": []})))
    assert int((~keep).sum()) == 1 and not keep.iloc[0]
    assert len(calls) <= 3 * 3, f"{len(calls)} titles normalised for 3 T rows"


# ----------------------------------------------------------------------------- views, counts and the K3b check


def test_and_keep_joins_a_view_with_the_rule():
    notice = pd.Series([True, False, True, True], index=[1, 2, 3, 4])
    view = pd.Series([True, True, False, True], index=[1, 2, 3, 4])
    assert and_keep(None, notice).to_dict() == notice.to_dict()
    assert and_keep(view, notice).to_dict() == {1: True, 2: False, 3: False, 4: True}
    # an event the rule never saw stays as its view says
    assert and_keep(pd.Series([True], index=[9]), notice).to_dict() == {9: True}


def test_counts_per_view_name_the_rows_the_rule_takes_out():
    ev = events_of([(1, "a", "b"), (2, "c", "d"), (3, "e", "f"), (4, "g", "h")])
    labels = pd.DataFrame({"event_id": [1, 2, 3, 4], "label": [1, 0, 1, 0]})
    notice = pd.Series([False, False, True, True], index=[1, 2, 3, 4])
    unseen = pd.Series([False, True, True, True], index=[1, 2, 3, 4])  # the unseen view dropped positive 1
    got = notice_counts(ev, labels, notice, {"main": None, "unseen": unseen})
    assert got == {"main": {"rows": 2, "positives": 1}, "unseen": {"rows": 1, "positives": 0}}


def test_the_count_check_stops_on_a_difference():
    counts = {"main": {"rows": 39, "positives": 19}, "unseen": {"rows": 20, "positives": 0}}
    notice_count_check(counts, {"main": {"rows": 39, "positives": 19}, "unseen": {"positives": 0}})
    for bad in ({"main": {"rows": 38, "positives": 19}}, {"main": {"rows": 39, "positives": 18}},
                {"unseen": {"positives": 1}}, {"cold": {"rows": 1}}):
        with pytest.raises(ValueError, match="retraction-notice count"):
            notice_count_check(counts, bad)


# ----------------------------------------------------------------------------- the hashed unseen-identities mask


def _unseen_world(seed, n, n_ids, n_early, n_later):
    rng = np.random.default_rng(seed)
    src = np.array([f"W{x}" for x in rng.integers(0, n_ids, n)], dtype=object)
    dst = np.array([f"W{x}" for x in rng.integers(0, n_ids, n)], dtype=object)
    t = rng.integers(0, 100, n)
    y = np.zeros(n, dtype=np.int64)
    early, later = np.flatnonzero(t <= 50), np.flatnonzero(t > 50)
    y[rng.choice(early, min(n_early, len(early)), replace=False)] = 1
    y[rng.choice(later, min(n_later, len(later)), replace=False)] = 1
    ids = rng.permutation(n).astype(np.int64) + 10
    ev = pd.DataFrame({"event_id": ids, "src_id": src, "dst_id": dst, "t": t})
    lab = pd.DataFrame({"event_id": ids, "label": y}).sample(frac=1.0, random_state=seed)
    return ev, lab


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_unseen_mask_equals_the_old_rule(seed):
    ev, lab = _unseen_world(seed, 4000, 900, 120, 300)
    new, old = unseen_identity_mask(ev, lab, 50), reference_unseen(ev, lab, 50)
    assert new.index.equals(old.index) and new.name == old.name and new.dtype == old.dtype
    assert (new.to_numpy() == old.to_numpy()).all() and int((~old).sum()) > 20


def test_unseen_mask_keeps_ids_given_as_numbers_or_text():
    ev = pd.DataFrame({"event_id": [1, 2], "src_id": [5, "5"], "dst_id": ["x", "y"], "t": [1, 9]})
    lab = pd.DataFrame({"event_id": [1, 2], "label": [1, 1]})
    assert unseen_identity_mask(ev, lab, 5).to_dict() == reference_unseen(ev, lab, 5).to_dict() == {1: True, 2: False}


def test_unseen_mask_is_fast_on_a_large_stream():
    # broken: np.isin on text ids, which loops over every known id (13+ minutes on the 7,956,456 rows on Colab;
    # about 50 s here on the old code)
    ev, lab = _unseen_world(5, 150_000, 60_000, 3_000, 800)
    t0 = time.time()
    keep = unseen_identity_mask(ev, lab, 50)
    took = time.time() - t0
    assert took < 5.0, f"{took:.1f} s"
    assert len(keep) == 150_000 and int((~keep).sum()) > 50
