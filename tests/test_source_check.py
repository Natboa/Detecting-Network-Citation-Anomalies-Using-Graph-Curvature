"""Idea 1 preparation, check C0-d (citecurv.eval.source_check): our OpenAlex reference lists against OpenCitations,
our retraction labels against Crossref's publisher records, OpenAlex's own flag and the whole RWDB file. No network
here: every call goes through a fake `get`. Each test names, in a comment, the broken implementation it catches."""

import pandas as pd
import pytest

from citecurv.eval import source_check as S


def oc_rows(cited_ids, n_without=0):
    rows = [{"citing": "omid:br/1 doi:10.1/a", "cited": f"omid:br/{i} doi:10.9/{i} openalex:{w}"}
            for i, w in enumerate(cited_ids)]
    rows += [{"citing": "omid:br/1 doi:10.1/a", "cited": f"omid:br/x{i} doi:10.8/{i}"} for i in range(n_without)]
    return rows


# ----------------------------------------------------------------------------- reading the two services


def test_openalex_ids_are_read_from_a_pid_string():
    # broken: the first token taken, the "openalex:" prefix kept, or a pmid read as an id
    assert S.openalex_ids("omid:br/2 doi:10.1/b openalex:W20 pmid:5") == ["W20"]
    assert S.openalex_ids("omid:br/3 doi:10.1/c") == []
    assert S.openalex_ids("openalex:W7 openalex:W8") == ["W7", "W8"]
    assert S.openalex_ids(None) == []


def test_compare_lists_counts_both_missing_and_extra():
    # broken: cited entries without an OpenAlex id counted as missing in ours, or a set operation reversed
    oc = S.oc_reference_ids(oc_rows(["W1", "W2", "W3", "W3"], n_without=2))
    assert oc == {"openalex": {"W1", "W2", "W3"}, "n_rows": 6, "n_without_openalex": 2}
    c = S.compare_lists({"W2", "W3", "W9", "W10"}, oc)  # one missing, two extra: a swap of the two shows
    assert c == {"n_ours": 4, "n_oc": 6, "n_oc_openalex": 3, "n_oc_without_openalex": 2, "both": 2,
                 "missing_in_ours": 1, "extra_in_ours": 2}


def test_crossref_retraction_tells_publisher_from_retraction_watch():
    # broken: a Retraction Watch entry counted as the publisher's record (it is the RWDB we check against), a
    # correction counted as a retraction, or a publisher's withdrawal lost
    both = {"updated-by": [{"type": "retraction", "source": "retraction-watch"},
                           {"type": "retraction", "source": "publisher"}]}
    assert S.crossref_retraction(both) == {"publisher": True, "retraction_watch": True, "publisher_removal_like": True,
                                           "types": ["retraction"], "n_updates": 2}
    rw = {"updated-by": [{"type": "retraction", "source": "retraction-watch"},
                         {"type": "correction", "source": "publisher"}]}
    assert S.crossref_retraction(rw) == {"publisher": False, "retraction_watch": True, "publisher_removal_like": False,
                                         "types": ["correction", "retraction"], "n_updates": 2}
    assert S.crossref_retraction({}) == {"publisher": False, "retraction_watch": False,
                                         "publisher_removal_like": False, "types": [], "n_updates": 0}
    assert S.crossref_retraction({"updated-by": [{"type": "Retraction", "source": "publisher"}]})["publisher"] is True
    wd = S.crossref_retraction({"updated-by": [{"type": "withdrawal", "source": "publisher"}]})
    assert wd["publisher"] is False and wd["publisher_removal_like"] is True and wd["types"] == ["withdrawal"]


def test_urls_quote_the_doi():
    # broken: a DOI with "#" or "<" sent raw, so the API reads another id
    assert S.oc_url("10.1/a#b") == "https://api.opencitations.net/index/v2/references/doi:10.1/a%23b"
    assert S.crossref_url("10.1/<x>") == "https://api.crossref.org/works/10.1/%3Cx%3E"


def _opener(answers):
    calls = []

    def f(url, headers, timeout):
        calls.append((url, timeout))
        a = answers[min(len(calls), len(answers)) - 1]
        if isinstance(a, Exception):
            raise a
        return a
    return f, calls


def test_get_json_retries_busy_answers_and_not_missing_ones():
    # broken: a 429 or 503 given up at once, a 404 retried, or a network error raised instead of reported
    f, calls = _opener([(429, {"Retry-After": "0"}, b""), (200, {}, b'{"ok": 1}')])
    assert S.get_json("u", opener=f, sleep=lambda s: None) == (200, {"ok": 1}) and len(calls) == 2
    f, calls = _opener([(404, {}, b"Resource not found.")])
    assert S.get_json("u", opener=f, sleep=lambda s: None) == (404, None) and len(calls) == 1
    f, calls = _opener([(503, {}, b"")])
    assert S.get_json("u", opener=f, sleep=lambda s: None, retries=3) == (503, None) and len(calls) == 3
    f, calls = _opener([OSError("down")])
    assert S.get_json("u", opener=f, sleep=lambda s: None, retries=2) == (None, None) and len(calls) == 2
    f, calls = _opener([(200, {}, b"not json")])
    assert S.get_json("u", opener=f, sleep=lambda s: None) == (200, None)


def test_get_json_never_waits_long():
    # broken (review 2026-12-14): a 429 with "Retry-After: 3600" sleeps an hour on one call, or a silent host costs
    # 30 s a try; both can eat a paid runtime's MAX_HOURS before the model cells run
    slept = []
    f, calls = _opener([(429, {"Retry-After": "3600"}, b""), (503, {}, b""), (200, {}, b"[]")])
    assert S.get_json("u", opener=f, sleep=slept.append) == (200, [])
    assert slept and max(slept) <= 30.0 and slept[0] == 30.0
    assert all(timeout <= 15 for _, timeout in calls)
    slept.clear()
    f, calls = _opener([(503, {}, b"")])
    S.get_json("u", opener=f, sleep=slept.append)
    assert len(calls) == 3 and len(slept) == 2  # three tries by default, no wait after the last one


# ----------------------------------------------------------------------------- the whole check on a small world


LABELS = ("10.5/0", "10.5/1", "10.7/x")
RWDB = {"10.5/0", "10.5/1", "10.7/x", "10.5/3"}  # 10.5/3: retracted for another reason (in RWDB, no label of ours)


def fake_world():
    """Works W0..W13 (W12, W13 without a DOI). Work i cites C0..C(i % 4 - 1). OpenAlex flags W0 (labelled) and W3, W4,
    W6 (unlabelled). OpenCitations: the same list plus one entry without an OpenAlex id, except: W2 has one more
    citation (C99), W4 answers an empty list, W5 fails (500), W7 lacks C2 and has two entries without an id, W9 is
    unknown (404), W11 lacks C2 and has no entry without an id. Crossref: 10.5/0 publisher and Retraction Watch,
    10.5/1 Retraction Watch only, 10.7/x unknown, 10.5/4 publisher and Retraction Watch, 10.5/7 a publisher's
    withdrawal, the rest nothing."""
    works = pd.DataFrame({"work_id": [f"W{i}" for i in range(14)],
                          "doi_norm": [f"10.5/{i}" for i in range(12)] + [None, None],
                          "is_retracted_oa": [i in (0, 3, 4, 6) for i in range(14)]})
    events = pd.DataFrame([(f"W{i}", f"C{j}") for i in range(14) for j in range(i % 4)], columns=["src_id", "dst_id"])
    labels = pd.DataFrame({"doi_norm": [*LABELS, None]})
    calls = []

    def get(url):
        calls.append(url)
        if "opencitations" in url:
            i = int(url.rsplit("/", 1)[1])
            if i == 5:
                return 500, None
            if i == 9:
                return 404, None
            if i == 4:
                return 200, []
            cited = [f"C{j}" for j in range(i % 4)]
            if i == 2:
                cited.append("C99")
            if i in (7, 11):
                cited.remove("C2")
            return 200, oc_rows(cited, n_without={7: 2, 11: 0}.get(i, 1))
        doi = url.split("/works/", 1)[1]
        if doi == "10.7/x":
            return 404, None
        ups = {"10.5/0": [("retraction", "retraction-watch"), ("retraction", "publisher")],
               "10.5/1": [("retraction", "retraction-watch")],
               "10.5/4": [("retraction", "retraction-watch"), ("retraction", "publisher")],
               "10.5/7": [("withdrawal", "publisher")]}.get(doi, [])
        return 200, {"message": {"updated-by": [{"type": t, "source": s} for t, s in ups]}}
    return works, events, labels, get, calls


def check(get, works, events, labels, **kw):
    kw = {"n_refs": 50, "n_pos": 50, "n_flag": 50, "n_neg": 50, "seed": 1, "pause": 0, "rwdb_dois": RWDB, **kw}
    return S.run_source_check(works, events, labels, get=get, **kw)


def test_references_are_summed_over_the_works_opencitations_can_match():
    # broken: works OpenCitations knows nothing about (an empty list, no OpenAlex id) counted as "all of ours are
    # extra", a 404 or a failed call counted as an empty list, or entries without an id counted as missing in ours
    works, events, labels, get, _ = fake_world()
    refs = check(get, works, events, labels)["summary"]["references"]
    assert (refs["n_sampled"], refs["n_ok"], refs["n_not_found"], refs["n_errors"], refs["n_skipped"]) == (12, 10, 1, 1,
                                                                                                             0)
    assert refs["n_oc_empty"] == 1 and refs["n_with_oc_ids"] == 7       # W1, W2, W3, W6, W7, W10, W11
    m = refs["matched_works"]
    assert (m["n_ours"], m["both"], m["missing_in_ours"], m["extra_in_ours"]) == (16, 14, 1, 2)
    assert m["oc_without_openalex"] == 7 and m["extra_in_ours_adjusted"] == 1  # W7's extra fits its two id-less entries
    assert m["share_of_oc_in_ours"] == pytest.approx(14 / 15)
    assert m["share_of_ours_in_oc"] == pytest.approx(14 / 16)
    assert m["share_of_ours_in_oc_adjusted"] == pytest.approx(14 / 15)
    assert m["n_works_missing_any"] == 1 and m["n_works_extra_any"] == 2


def test_labels_are_checked_against_three_second_records():
    # broken: the positives drawn from unlabelled works, the flagged works already in RWDB sent to Crossref (they
    # are other-reason retractions, known), a Retraction Watch entry counted as the publisher's, or the OpenAlex
    # flag table built on a sample instead of every slice work with a DOI
    works, events, labels, get, calls = fake_world()
    res = check(get, works, events, labels)
    lab, rows = res["summary"]["labels"], res["rows"]
    assert lab["label_list_dois"] == 3
    assert lab["openalex_flag"] == {"n_works_with_doi": 12, "labelled_flagged": 1, "labelled_not_flagged": 1,
                                    "unlabelled_flagged": 3, "unlabelled_not_flagged": 7,
                                    "unlabelled_flagged_in_rwdb": 1}
    pos = lab["positives"]
    assert (pos["pool_size"], pos["n_sampled"], pos["n_in_slice"], pos["n_ok"], pos["n_not_found"]) == (3, 3, 2, 2, 1)
    assert (pos["publisher_retraction"], pos["retraction_watch_only"], pos["neither"]) == (1, 1, 0)
    assert pos["n_with_updates"] == 2 and pos["update_types"] == {"retraction": 2}
    fl = lab["flagged_unlabelled"]
    assert (fl["pool_size"], fl["pool_in_rwdb"], fl["n_sampled"], fl["n_ok"]) == (3, 1, 2, 2)
    assert (fl["publisher_retraction"], fl["retraction_watch_any"], fl["neither"]) == (1, 1, 1)
    assert set(rows.loc[rows["part"] == "flagged", "doi"]) == {"10.5/4", "10.5/6"}
    assert not any(u.endswith("/works/10.5/3") for u in calls)
    neg = lab["negatives"]
    assert (neg["pool_size"], neg["n_sampled"], neg["n_ok"]) == (7, 7, 7)   # unlabelled, not flagged, with a DOI
    assert neg["publisher_retraction"] == 0 and neg["publisher_removal_like"] == 1
    assert neg["update_types"] == {"withdrawal": 1} and neg["publisher_retraction_in_rwdb"] == 0
    assert not set(rows.loc[rows["part"] == "negatives", "doi"]) & {*LABELS, "10.5/3", "10.5/4", "10.5/6"}
    assert res["summary"]["notes"] == []


def test_positive_pool_and_missing_rwdb_list():
    # broken: the caller's pool of labels in use ignored, or a count that needs the RWDB list invented without it
    works, events, labels, get, _ = fake_world()
    res = check(get, works, events, labels, positive_pool={"10.5/0", "10.5/1"}, rwdb_dois=None)
    lab = res["summary"]["labels"]
    assert (lab["positives"]["pool_size"], lab["positives"]["n_sampled"], lab["positives"]["n_not_found"]) == (2, 2, 0)
    assert lab["openalex_flag"]["unlabelled_flagged_in_rwdb"] is None
    fl = lab["flagged_unlabelled"]
    assert fl["pool_in_rwdb"] is None and fl["n_sampled"] == 3      # without the list every flagged work is looked up
    assert lab["negatives"]["publisher_retraction_in_rwdb"] is None


def test_samples_are_seeded_and_never_repeat_a_work():
    # broken: sampling with replacement (a work counted twice) or a sample that changes from run to run
    works, events, labels, get, _ = fake_world()
    a = check(get, works, events, labels, n_refs=5, n_neg=3)
    b = check(get, works, events, labels, n_refs=5, n_neg=3)
    c = check(get, works, events, labels, n_refs=5, n_neg=3, seed=2)
    assert a["rows"]["doi"].tolist() == b["rows"]["doi"].tolist() != c["rows"]["doi"].tolist()
    for part, n in (("references", 5), ("negatives", 3)):
        d = a["rows"].loc[a["rows"]["part"] == part, "doi"]
        assert len(d) == n and d.is_unique
    assert set(a["rows"].loc[a["rows"]["part"] == "references", "doi"]) <= {f"10.5/{i}" for i in range(12)}


def test_the_check_stops_at_its_time_budget():
    # broken (review 2026-12-14): no limit on the whole check, so a slow service eats the paid runtime's hours
    works, events, labels, get, calls = fake_world()
    now = [0.0]

    def slow(url):
        now[0] += 10.0
        return get(url)

    res = check(slow, works, events, labels, max_seconds=45, clock=lambda: now[0])
    s, rows = res["summary"], res["rows"]
    assert len(calls) == 5                                    # calls start at 0, 10, 20, 30, 40 s; none after 45 s
    skipped = rows[rows["note"] == "skipped: time budget"]
    assert len(skipped) == len(rows) - 5 and skipped["status"].isna().all()
    assert s["budget"]["exhausted"] is True and s["budget"]["max_seconds"] == 45
    assert s["references"]["n_skipped"] == 12 - 5 and s["labels"]["positives"]["n_skipped"] == 3
    assert s["labels"]["positives"]["n_ok"] == 0 and s["labels"]["positives"]["publisher_retraction"] == 0
    assert any("time budget" in n for n in s["notes"])


def test_a_failing_service_is_dropped_and_the_other_goes_on():
    # broken: every call of a dead service still tried (each with its retries), or one dead service stopping the
    # other's part too
    works, events, labels, get, calls = fake_world()

    def oc_down(url):
        if "opencitations" in url:
            calls.append(url)
            return 503, None
        return get(url)

    res = check(oc_down, works, events, labels, max_fail=3)
    s, rows = res["summary"], res["rows"]
    assert sum("opencitations" in u for u in calls) == 3
    refs = rows[rows["part"] == "references"]
    assert (refs["note"] == "skipped: source failing").sum() == 12 - 3
    assert (s["references"]["n_errors"], s["references"]["n_skipped"], s["references"]["n_ok"]) == (3, 9, 0)
    assert s["references"]["matched_works"]["share_of_oc_in_ours"] is None
    assert s["labels"]["positives"]["n_ok"] == 2 and s["labels"]["negatives"]["n_ok"] == 7
    assert any("OpenCitations" in n for n in s["notes"])
    # a 404 is an answer, not a failure: three unknown DOIs in a row do not drop a service
    works2 = works.assign(doi_norm=[f"10.6/{i}" for i in range(12)] + [None, None])
    res2 = check(lambda url: (404, None), works2, events, labels, max_fail=3)
    assert res2["summary"]["references"]["n_not_found"] == 12 and res2["summary"]["references"]["n_skipped"] == 0


def test_a_changed_answer_format_is_named_not_counted_as_zero():
    # broken: OpenCitations stops sending OpenAlex ids (or Crossref the update entries) and the summary reads as "no
    # citation of ours is known" or "no label is confirmed" without a word
    works, events, labels, get, _ = fake_world()

    def changed(url):
        st, js = get(url)
        if st == 200 and isinstance(js, list):
            return 200, [{"citing": r["citing"], "cited": r["cited"].split(" openalex:")[0]} for r in js]
        if st == 200:
            return 200, {"message": {}}
        return st, js

    notes = check(changed, works, events, labels)["summary"]["notes"]
    assert any("OpenAlex id" in n for n in notes) and any("updated-by" in n for n in notes)


def test_rows_survive_parquet_and_a_strange_answer_counts_as_an_error(tmp_path):
    # broken: a 200 answer of the wrong shape counted as an empty list, or a rows frame of mixed types that the
    # notebook's parquet write refuses
    works, events, labels, get, _ = fake_world()

    def odd(url):
        if url.endswith("doi:10.5/7"):
            return 200, {"error": "not a list"}
        return get(url)

    res = check(odd, works, events, labels)
    refs = res["summary"]["references"]
    assert refs["n_errors"] == 2 and refs["n_ok"] == 9          # W5 (500) and W7 (not a list)
    rows = res["rows"]
    bad = rows[(rows["part"] == "references") & (rows["doi"] == "10.5/7")]
    assert bad["status"].tolist() == [200] and bad["note"].tolist() == ["answer is not a list"]
    S.rows_for_parquet(rows).to_parquet(tmp_path / "rows.parquet")
    back = pd.read_parquet(tmp_path / "rows.parquet")
    assert len(back) == len(rows) and set(back["part"]) == {"references", "positives", "flagged", "negatives"}
    S.rows_for_parquet(check(lambda url: (None, None), works, events, labels)["rows"]).to_parquet(
        tmp_path / "none.parquet")
