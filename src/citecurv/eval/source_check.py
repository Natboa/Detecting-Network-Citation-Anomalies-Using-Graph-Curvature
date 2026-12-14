"""Idea 1 preparation, check C0-d (Maor 2026-12-14): could the data be the problem? Readings on random samples.

References. For a sample of slice works with a DOI: our reference list (the cited ids of the work's events, pulled
from OpenAlex in S4.0) against OpenCitations' Index API v2 (`references/doi:<doi>`). OpenCitations was chosen over
Crossref because each cited entry it returns carries the cited work's OpenAlex id when one is known
(`openalex:W...`, seen live 2026-12-14), so our ids match directly; Crossref's reference lists carry DOIs, which we
do not hold for cited works. Its terms (api.opencitations.net/index/v2, read 2026-12-14): 180 calls a minute per
address; an access token is recommended, not required (none is used). Per work: found in both, missing in ours
(OpenCitations only), extra in ours (ours only). What each number speaks about:
- "missing in ours" speaks about our data: a citation a second source holds and our graph lacks;
- "extra in ours" speaks mostly about OpenCitations: it holds fewer citations than OpenAlex (entries without a DOI
  on either side), so the sums run only over works for which it returned at least one OpenAlex id, and the adjusted
  figure takes off the entries it returned without an OpenAlex id (they may be the same works under another id).
OpenAlex ids drift (works get merged) and both sources draw on Crossref, so agreement is a floor on errors, not a
proof of none, and part of either difference can be an id mismatch.

Retraction labels. Our labels are RWDB's Referencing/Attributions retractions (snapshot 2026-07-06). Three second
records, none fully independent of the others:
(a) OpenAlex's own `is_retracted` flag, stored for every slice work (works.parquet, `is_retracted_oa`), tabulated
    against our label on all slice works with a DOI (no call);
(b) the whole RWDB file (any reason), given by the caller: a slice work OpenAlex flags that carries no label of
    ours but sits in RWDB under another reason is unlabelled by the label rule, not by a gap;
(c) Crossref's `updated-by` entries (REST API `works/<doi>`, free, no key), counting as the publisher's record only
    entries with source "publisher": Crossref also lists RWDB's own records there (source "retraction-watch"),
    which would check RWDB against itself. Looked up: a sample of the labelled DOIs (is each confirmed by its
    publisher?), the flagged unlabelled works that RWDB does not hold (the candidates for a missed label), and a
    random sample of unlabelled, unflagged works (a base rate; a few hundred works cannot show a rare miss).

Only public DOIs leave the machine; no key and no e-mail address in the requests. The whole check has a time budget
and drops a service after `max_fail` failed answers in a row, so a slow or dead service cannot use up a paid
runtime (review of 2026-12-14); every skipped call is a row with a note.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

OC_REFERENCES = "https://api.opencitations.net/index/v2/references/doi:{}"
CROSSREF_WORK = "https://api.crossref.org/works/{}"
HEADERS = {"User-Agent": "citecurv-source-check/0.1 (research data check)", "Accept": "application/json"}
RETRY_STATUS = {429, 500, 502, 503, 504}
REMOVAL_TYPES = {"retraction", "withdrawal", "removal", "partial_retraction"}
SKIP_TIME, SKIP_SOURCE = "skipped: time budget", "skipped: source failing"
PAUSE_S = 0.35  # between calls: about 170 a minute at most, under OpenCitations' 180
ROW_COLUMNS = ["part", "work_id", "doi", "status", "note", "n_ours", "n_oc", "n_oc_openalex", "n_oc_without_openalex",
               "both", "missing_in_ours", "extra_in_ours", "publisher", "retraction_watch", "publisher_removal_like",
               "types", "n_updates"]
_COUNT_COLUMNS = ROW_COLUMNS[5:12] + ["n_updates"]


def oc_url(doi: str) -> str:
    return OC_REFERENCES.format(urllib.parse.quote(str(doi), safe="/:"))


def crossref_url(doi: str) -> str:
    return CROSSREF_WORK.format(urllib.parse.quote(str(doi), safe="/:"))


def _urlopen(url, headers, timeout):
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), b""


def get_json(url, *, opener=None, retries=3, timeout=15, backoff=2.0, max_wait=30.0, sleep=time.sleep):
    """(status, parsed JSON or None). A busy or failing answer (429, 5xx, a network error) is tried up to `retries`
    times in all, waiting Retry-After or backoff x try between tries, never longer than max_wait; a 404 or any
    other answer is returned at once. A network error on the last try gives (None, None); a 200 that is not JSON
    gives (200, None). Never raises."""
    opener = opener or _urlopen
    status = None
    for attempt in range(int(retries)):
        last = attempt == int(retries) - 1
        wait = backoff * (attempt + 1)
        try:
            status, headers, body = opener(url, HEADERS, timeout)
        except Exception:
            status = None
        else:
            if status == 200:
                try:
                    return 200, json.loads(body)
                except ValueError:
                    return 200, None
            if status not in RETRY_STATUS:
                return status, None
            try:
                wait = float((headers or {}).get("Retry-After", ""))
            except ValueError:
                pass
        if not last:
            sleep(min(float(max_wait), max(0.0, wait)))
    return status, None


def openalex_ids(pids) -> list[str]:
    """The OpenAlex ids in an OpenCitations PID string ("omid:br/1 doi:10.x/y openalex:W123 pmid:4")."""
    return [tok.split(":", 1)[1] for tok in str(pids or "").split() if tok.startswith("openalex:")]


def oc_reference_ids(rows) -> dict:
    """OpenAlex ids of the cited entries of one `references` answer, and how many entries carry none."""
    ids, without = set(), 0
    for row in rows or []:
        got = openalex_ids(row.get("cited"))
        if got:
            ids.update(got)
        else:
            without += 1
    return {"openalex": ids, "n_rows": len(rows or []), "n_without_openalex": without}


def compare_lists(ours: set, oc: dict) -> dict:
    o, t = set(ours), oc["openalex"]
    return {"n_ours": len(o), "n_oc": oc["n_rows"], "n_oc_openalex": len(t),
            "n_oc_without_openalex": oc["n_without_openalex"], "both": len(o & t), "missing_in_ours": len(t - o),
            "extra_in_ours": len(o - t)}


def crossref_retraction(message) -> dict:
    """From a Crossref work record's `updated-by`: a retraction deposited by the publisher, one from Retraction
    Watch, a removal-like update by the publisher (retraction, withdrawal, removal, partial retraction), every
    update type listed, and how many entries there are."""
    ups = (message or {}).get("updated-by") or []

    def low(u, key):
        return str(u.get(key, "")).lower()

    retr = [u for u in ups if low(u, "type") == "retraction"]
    return {"publisher": any(low(u, "source") == "publisher" for u in retr),
            "retraction_watch": any(low(u, "source") == "retraction-watch" for u in retr),
            "publisher_removal_like": any(low(u, "type") in REMOVAL_TYPES and low(u, "source") == "publisher"
                                          for u in ups),
            "types": sorted({low(u, "type") for u in ups if u.get("type")}), "n_updates": len(ups)}


class _Caller:
    """get(url) behind a pause, a time budget for the whole check and a drop of a service after `max_fail` failed
    answers in a row (a 200 or a 404 is an answer; anything else is a failure). Returns (status, JSON, note)."""

    def __init__(self, get, *, pause, max_seconds, max_fail, sleep, clock):
        self.get, self.pause, self.max_seconds, self.max_fail = get, pause, float(max_seconds), int(max_fail)
        self.sleep, self.clock, self.t0 = sleep, clock, clock()
        self.fails, self.dropped, self.exhausted = {}, [], False

    def __call__(self, source, url):
        if source in self.dropped:
            return None, None, SKIP_SOURCE
        if self.exhausted or self.clock() - self.t0 >= self.max_seconds:
            self.exhausted = True
            return None, None, SKIP_TIME
        status, js = self.get(url)
        if status in (200, 404):
            self.fails[source] = 0
        else:
            self.fails[source] = self.fails.get(source, 0) + 1
            if self.fails[source] >= self.max_fail:
                self.dropped.append(source)
        if self.pause:
            self.sleep(self.pause)
        return status, js, None


def _sample(pool, n, seed, salt) -> list:
    pool = sorted(set(pool))
    k = min(int(n), len(pool))
    rng = np.random.default_rng([int(seed), int(salt)])
    return [pool[i] for i in rng.choice(len(pool), size=k, replace=False)] if k else []


def _share(a, b):
    return None if (a + b) == 0 else a / (a + b)


def _kind(row) -> str:
    """ok, not_found, skipped or error (a failed call, or a 200 answer of the wrong shape)."""
    if row["note"] in (SKIP_TIME, SKIP_SOURCE):
        return "skipped"
    if row["status"] == 200 and row["note"] is None:
        return "ok"
    return "not_found" if row["status"] == 404 else "error"


def _counts(rows) -> dict:
    kinds = [_kind(r) for r in rows]
    return {"n_sampled": len(rows), "n_ok": kinds.count("ok"), "n_not_found": kinds.count("not_found"),
            "n_errors": kinds.count("error"), "n_skipped": kinds.count("skipped")}


def rows_for_parquet(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows frame with one type per column (numbers, nullable booleans, strings), so parquet takes it."""
    out = rows.copy()
    for c in ["status", *_COUNT_COLUMNS]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    for c in ("publisher", "retraction_watch", "publisher_removal_like"):
        out[c] = out[c].astype("boolean")
    for c in ("part", "work_id", "doi", "note", "types"):
        out[c] = out[c].astype("string")
    return out


def run_source_check(works, events, labels, *, get=None, n_refs=200, n_pos=150, n_flag=150, n_neg=100, seed=0,
                     pause=None, max_seconds=1800.0, max_fail=10, rwdb_dois=None, positive_pool=None,
                     sleep=time.sleep, clock=time.monotonic) -> dict:
    """The readings of the module docstring. works: work_id, doi_norm, is_retracted_oa (the slice); events: src_id,
    dst_id; labels: doi_norm (our label list); get(url) -> (status, JSON); rwdb_dois: the DOI of every retraction in
    RWDB, any reason (None: the readings that need it are None); positive_pool: the labelled DOIs to sample from
    (None: the whole label list); pause: seconds between calls (None: PAUSE_S). Samples are seeded and without
    repeats. Returns {"summary": dict, "rows": one row
    per planned call, columns ROW_COLUMNS}."""
    call = _Caller(get or (lambda url: get_json(url)), pause=PAUSE_S if pause is None else pause,
                   max_seconds=max_seconds, max_fail=max_fail,
                   sleep=sleep, clock=clock)
    w = works.dropna(subset=["doi_norm"]).drop_duplicates("work_id")
    doi_of = dict(zip(w["work_id"].astype(str), w["doi_norm"].astype(str)))
    slice_dois = set(doi_of.values())
    label_dois = set(labels["doi_norm"].dropna().astype(str))
    rwdb = None if rwdb_dois is None else {str(d) for d in rwdb_dois}
    notes = []

    def row(part, doi, work_id=None):
        return {**dict.fromkeys(ROW_COLUMNS), "part": part, "doi": doi, "work_id": work_id}

    # references against OpenCitations
    picked = _sample(doi_of, n_refs, seed, 1)
    ev = events[events["src_id"].astype(str).isin(set(picked))]
    ours = ev.groupby(ev["src_id"].astype(str))["dst_id"].agg(lambda s: set(s.astype(str))).to_dict()
    ref_rows = []
    for wid in picked:
        r = row("references", doi_of[wid], wid)
        r["status"], js, r["note"] = call("OpenCitations", oc_url(doi_of[wid]))
        if r["status"] == 200 and isinstance(js, list):
            r.update(compare_lists(ours.get(wid, set()), oc_reference_ids(js)))
        elif r["status"] == 200:
            r["note"] = "answer is not a list"
        ref_rows.append(r)
    ok = [r for r in ref_rows if _kind(r) == "ok"]
    matched = [r for r in ok if r["n_oc_openalex"] > 0]

    def total(rows_, key):
        return int(sum(r[key] for r in rows_))

    both, miss, extra = (total(matched, k) for k in ("both", "missing_in_ours", "extra_in_ours"))
    extra_adj = int(sum(max(0, r["extra_in_ours"] - r["n_oc_without_openalex"]) for r in matched))
    s_ref = {"source": "OpenCitations Index API v2, references/doi:<doi>", **_counts(ref_rows),
             "n_oc_empty": sum(r["n_oc"] == 0 for r in ok), "n_with_oc_ids": len(matched),
             "matched_works": {"n_ours": total(matched, "n_ours"), "n_oc_openalex": total(matched, "n_oc_openalex"),
                               "both": both, "missing_in_ours": miss, "extra_in_ours": extra,
                               "oc_without_openalex": total(matched, "n_oc_without_openalex"),
                               "extra_in_ours_adjusted": extra_adj, "share_of_oc_in_ours": _share(both, miss),
                               "share_of_ours_in_oc": _share(both, extra),
                               "share_of_ours_in_oc_adjusted": _share(both, extra_adj),
                               "n_works_missing_any": sum(r["missing_in_ours"] > 0 for r in matched),
                               "n_works_extra_any": sum(r["extra_in_ours"] > 0 for r in matched)},
             "all_ok_works": {k: total(ok, k) for k in ("n_ours", "both", "missing_in_ours", "extra_in_ours")}}
    if ok and not matched:
        notes.append("no OK OpenCitations answer carried an OpenAlex id: the answer format may have changed, so the "
                     "reference counts say nothing")

    # labels: OpenAlex's flag on every slice work with a DOI (no call)
    w_doi = w["doi_norm"].astype(str)
    lab = w_doi.isin(label_dois).to_numpy()
    flag = w["is_retracted_oa"].fillna(False).astype(bool).to_numpy()
    flagged_unl = set(w_doi[~lab & flag])
    s_flag = {"n_works_with_doi": int(len(w)), "labelled_flagged": int((lab & flag).sum()),
              "labelled_not_flagged": int((lab & ~flag).sum()), "unlabelled_flagged": int((~lab & flag).sum()),
              "unlabelled_not_flagged": int((~lab & ~flag).sum()),
              "unlabelled_flagged_in_rwdb": None if rwdb is None else len(flagged_unl & rwdb)}

    # labels: Crossref's publisher records
    def crossref_part(part, pool, salt, n):
        rows_ = []
        for d in _sample(pool, n, seed, salt):
            r = row(part, d)
            r["status"], js, r["note"] = call("Crossref", crossref_url(d))
            if r["status"] == 200 and isinstance(js, dict):
                cr = crossref_retraction(js.get("message"))
                r.update({**cr, "types": ",".join(cr["types"])})
            elif r["status"] == 200:
                r["note"] = "answer is not an object"
            rows_.append(r)
        okp = [r for r in rows_ if _kind(r) == "ok"]
        types = {}
        for r in okp:
            for t in filter(None, r["types"].split(",")):
                types[t] = types.get(t, 0) + 1
        base = {"source": "Crossref REST API works/<doi>, updated-by (publisher = entries with source publisher)",
                "pool_size": len(set(pool)), **_counts(rows_),
                "publisher_retraction": sum(bool(r["publisher"]) for r in okp),
                "publisher_removal_like": sum(bool(r["publisher_removal_like"]) for r in okp),
                "n_with_updates": sum(r["n_updates"] > 0 for r in okp), "update_types": dict(sorted(types.items()))}
        return rows_, okp, base

    pos_rows, pos_ok, s_pos = crossref_part("positives", label_dois if positive_pool is None
                                            else {str(d) for d in positive_pool}, 2, n_pos)
    s_pos.update(n_in_slice=sum(r["doi"] in slice_dois for r in pos_rows),
                 retraction_watch_only=sum(bool(r["retraction_watch"]) and not r["publisher"] for r in pos_ok),
                 neither=sum(not r["retraction_watch"] and not r["publisher"] for r in pos_ok))
    if pos_ok and not s_pos["n_with_updates"]:
        notes.append("no OK Crossref answer of a labelled work carried an updated-by entry: the answer format may "
                     "have changed, so the label counts say nothing")

    fl_rows, fl_ok, s_fl = crossref_part("flagged", flagged_unl if rwdb is None else flagged_unl - rwdb, 3, n_flag)
    s_fl.update(pool_size=len(flagged_unl), pool_in_rwdb=None if rwdb is None else len(flagged_unl & rwdb),
                retraction_watch_any=sum(bool(r["retraction_watch"]) for r in fl_ok),
                neither=sum(not r["retraction_watch"] and not r["publisher"] for r in fl_ok))

    neg_rows, neg_ok, s_neg = crossref_part("negatives", slice_dois - label_dois - flagged_unl, 4, n_neg)
    s_neg.update(retraction_watch_any=sum(bool(r["retraction_watch"]) for r in neg_ok),
                 publisher_retraction_in_rwdb=None if rwdb is None else
                 sum(bool(r["publisher"]) and r["doi"] in rwdb for r in neg_ok))

    all_rows = ref_rows + pos_rows + fl_rows + neg_rows
    n_time = sum(r["note"] == SKIP_TIME for r in all_rows)
    if n_time:
        notes.append(f"the time budget of {float(max_seconds):.0f} s was reached: {n_time} calls skipped")
    for source in call.dropped:
        n_src = sum(r["note"] == SKIP_SOURCE and (r["part"] == "references") == (source == "OpenCitations")
                    for r in all_rows)
        notes.append(f"{source} dropped after {int(max_fail)} failed answers in a row: {n_src} calls skipped")
    summary = {"seed": int(seed), "n_slice_works": int(works["work_id"].nunique()),
               "n_slice_works_without_doi": int(works["work_id"].nunique() - len(w)),
               "budget": {"max_seconds": max_seconds, "used_seconds": float(clock() - call.t0),
                          "max_fail": int(max_fail), "exhausted": bool(call.exhausted),
                          "dropped": list(call.dropped)},
               "references": s_ref,
               "labels": {"label_list_dois": len(label_dois), "openalex_flag": s_flag, "positives": s_pos,
                          "flagged_unlabelled": s_fl, "negatives": s_neg},
               "notes": notes}
    return {"summary": summary, "rows": pd.DataFrame(all_rows, columns=ROW_COLUMNS)}
