"""Planting inside a period and the learning-side checks (plan 2026-12-15 idea 1, Task 1; rulings R14).

The synthetic stream of tests/test_inject_run.py (9,000 works, 2015 to 2023, cutoff 2023-03-30): the learning period
is (B, C] with B = 19254 (2022-09-19, the last training day) and C = 19446 (the cutoff), as in the full run.
"""

import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

from citecurv.curvature.overlap import reference_overlap
from citecurv.eval import inject as INJ
from citecurv.eval import inject_run as IR
from citecurv.eval.inject import _pub_days
from citecurv.eval.metrics import ranking_metrics

import test_inject_run as TIR

CUTOFF = TIR.CUTOFF
B = 19254
PERIOD = (B + 1, CUTOFF)
# sha256 of the planted rows, truth and cartels of _plant(stream) (r = 0, n_cartels 2, min_scored 0), taken from
# plant_groups at 69c64b7, before `period` existed. The CSV text uses "\n" line endings on every system: to_csv's
# default is os.linesep, which gave a different hash on Windows (CRLF) than on Colab (LF) for the same frames.
GOLDEN = "8ef4eb1da64bbca39103c565bac22766e6faeba648eed3b6aa72541e780a7dc1"

stream = TIR.stream


def _plant(st, r=0, **kw):
    kw.setdefault("n_cartels", 2)
    kw.setdefault("min_scored", 0)
    return IR.plant_groups(st["events"], st["works"], CUTOFF, r, node_ids=st["node_ids"], exclude_ids=st["exclude"],
                           context_max_id=int(st["context"]["event_id"].max()), **kw)


def _rows(p):
    return p.events[p.events["event_id"].isin(p.truth["event_id"])][IR.EVENT_COLUMNS].reset_index(drop=True)


def _sha(p):
    kw = {"index": False, "lineterminator": "\n"}
    txt = _rows(p).to_csv(**kw) + p.truth.to_csv(**kw) + p.cartels.to_csv(**kw)
    return hashlib.sha256(txt.encode()).hexdigest()


AGED = tuple(g for g in IR.GROUPS if g[0] == "age_matched")


@pytest.fixture(scope="module")
def in_period(stream):
    return _plant(stream, period=PERIOD, groups=AGED)


def test_default_period_is_unchanged(stream):
    a = _plant(stream)
    b = _plant(stream, period=None)
    pd.testing.assert_frame_equal(a.truth, b.truth)
    pd.testing.assert_frame_equal(a.events, b.events)
    pd.testing.assert_frame_equal(a.cartels, b.cartels)
    assert "period" not in a.meta
    assert _sha(a) == GOLDEN


def test_period_bounds_every_planted_row(stream, in_period):
    rows = _rows(in_period)
    assert len(rows) > 0
    assert rows["t"].between(*PERIOD).all()
    nat = stream["events"]
    before = in_period.events[in_period.events["t"] < PERIOD[0]].sort_values("event_id").reset_index(drop=True)
    want = nat[nat["t"] < PERIOD[0]].sort_values("event_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(before[IR.EVENT_COLUMNS], want[IR.EVENT_COLUMNS].astype(before[IR.EVENT_COLUMNS]
                                                                                         .dtypes.to_dict()))
    # every citing member (donor) is published inside the period; windows follow the period's length
    pub = pd.Series(_pub_days(stream["works"]).to_numpy(), index=stream["works"]["work_id"].astype(str))
    donors = in_period.cartels.loc[in_period.cartels["role"] == "donor", "work_id"].astype(str)
    assert pub.reindex(donors).between(*PERIOD).all()
    L = PERIOD[1] - PERIOD[0]
    assert in_period.meta["L"] == L == 191
    assert in_period.meta["window_days"] == {"blatant": 48, "moderate": 96, "subtle": 191}
    assert in_period.meta["period"] == [PERIOD[0], PERIOD[1]]
    assert (in_period.cartels["t_window_start"] >= PERIOD[0]).all()


def test_period_members_respect_excludes(stream, in_period):
    assert not set(in_period.members) & set(stream["exclude"])
    extra = set(list(in_period.members)[:5])
    p = IR.plant_groups(stream["events"], stream["works"], CUTOFF, 11, node_ids=stream["node_ids"],
                        exclude_ids=set(stream["exclude"]) | set(in_period.members),
                        context_max_id=int(stream["context"]["event_id"].max()), n_cartels=2, min_scored=0,
                        period=PERIOD, groups=AGED)
    assert not set(p.members) & (set(in_period.members) | extra)
    top = max(int(stream["events"]["event_id"].max()), int(stream["context"]["event_id"].max()))
    assert p.meta["id_base"] == top + 1 + 11 * IR.ID_STRIDE == int(p.truth["event_id"].min())
    assert in_period.meta["id_base"] == top + 1


def test_age_matched_recipients_are_older(stream, in_period):
    pub = pd.Series(_pub_days(stream["works"]).to_numpy(), index=stream["works"]["work_id"].astype(str))
    rows = _rows(in_period)
    assert (pub.reindex(rows["dst_id"].astype(str)).to_numpy() < pub.reindex(rows["src_id"].astype(str)).to_numpy()
            ).all()
    assert (pub.reindex(rows["dst_id"].astype(str)).to_numpy() < rows["t"].to_numpy()).all()


def test_period_without_donors_raises(stream):
    with pytest.raises(ValueError):
        _plant(stream, period=(PERIOD[1] - 2, PERIOD[1]), groups=AGED[:1])
    with pytest.raises(ValueError):
        _plant(stream, period=(PERIOD[1], PERIOD[0]), groups=AGED[:1])


def _checks(st, p):
    ov = reference_overlap(p.events, context=st["context"])
    return IR.learning_checks(p, st["works"], context=st["context"], coupling=ov, t_lo=PERIOD[0], t_hi=PERIOD[1])


def test_learning_checks_reads_no_label(stream, in_period):
    params = inspect.signature(IR.learning_checks).parameters
    assert "event_labels" not in params and "labels" not in params
    chk = _checks(stream, in_period)
    assert chk["direction"] == "-1 x cited age (fixed)"
    # the AUROC is that of minus the cited age as counting_controls defines it, with no fitted sign
    from citecurv.data.cited import prior_citation_counts
    from citecurv.eval.controls import counting_controls

    ev = in_period.events
    ov = reference_overlap(ev, context=stream["context"])
    s = counting_controls(ev, stream["context"], ov)["dst_age"].set_index("event_id")["score"]
    ids = ev["event_id"].to_numpy()
    cold = np.asarray(prior_citation_counts(ev) < 3)
    t = ev["t"].to_numpy()
    in_slice = ev["dst_id"].astype(str).isin(set(stream["works"]["work_id"].astype(str))).to_numpy()
    for g in chk["groups"]:
        pos = np.isin(ids, in_period.truth.loc[in_period.truth["group"] == g, "event_id"]) & ~cold
        neg = ~np.isin(ids, in_period.truth["event_id"]) & ~cold & in_slice & (t >= PERIOD[0]) & (t <= PERIOD[1])
        m = pos | neg
        v = s.reindex(ids[m]).to_numpy(dtype=float)
        v = np.where(np.isfinite(v), v, np.nanmin(v) - 1.0)
        want = ranking_metrics(v, pos[m].astype(np.int64))["auroc"]
        assert chk["groups"][g]["dst_age_auroc_primary"] == pytest.approx(want, abs=1e-12)
        assert chk["groups"][g]["n_scored"] == int(pos.sum())


def _sampled_planting(st, n=300, per_cartel=30, seed=0):
    """A 'healthy' planting by construction: the planted rows of age_matched/blatant are a random sample of the
    natural scored rows of the period that cite a slice work, so their cited ages follow the negatives' exactly.
    (The synthetic stream's own age matching is off by itself: the test-period planting of D3.0's code gives a
    dst_age AUROC of 0.62 to 0.75 here, so it cannot serve as the healthy case.)"""
    from citecurv.data.cited import prior_citation_counts

    ev = IR._natural(st["events"])
    cold = np.asarray(prior_citation_counts(ev) < 3)
    in_slice = ev["dst_id"].astype(str).isin(set(st["works"]["work_id"].astype(str))).to_numpy()
    ok = ~cold & in_slice & ev["t"].between(*PERIOD).to_numpy()
    pick = np.random.default_rng(seed).choice(np.flatnonzero(ok), size=n, replace=False)
    cid = np.arange(n) // per_cartel
    truth = pd.DataFrame({"event_id": ev["event_id"].to_numpy()[pick], "group": "age_matched/blatant",
                          "cartel_id": cid.astype(np.int64)})
    cartels = pd.DataFrame({"cartel_id": np.unique(cid).astype(np.int64), "group": "age_matched/blatant",
                            "work_id": [f"W{c}" for c in np.unique(cid)], "role": "donor",
                            "n_events": per_cartel})
    return IR.PlantedStream(events=ev, truth=truth, cartels=cartels, members=frozenset(), meta={"short": []})


def test_learning_checks_feed_split_reasons(stream, in_period, monkeypatch):
    chk = _checks(stream, in_period)
    for g, row in chk["groups"].items():
        assert {"n_planted", "n_scored", "n_cartels", "cartels_with_0_events", "dst_age_auroc_primary",
                "dst_age_se_primary"} <= set(row), g
    assert tuple(chk["age_band"]) == (0.40, 0.60) and tuple(chk["age_backstop"]) == (0.30, 0.70)
    healthy = _checks(stream, _sampled_planting(stream))
    assert 0.40 <= healthy["groups"]["age_matched/blatant"]["dst_age_auroc_primary"] <= 0.60
    assert IR.split_reasons(healthy) == ([], [])
    # recipients forced young: every drawn age is 3 days, so the cited age separates the planted rows
    monkeypatch.setattr(INJ, "_field_ages", lambda *a, **k: np.array([3.0]))
    young = _plant(stream, period=PERIOD, groups=AGED)
    stops, _ = IR.split_reasons(_checks(stream, young))
    assert stops and all("dst_age" in s for s in stops)
