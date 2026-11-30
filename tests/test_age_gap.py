"""D3.0 age-gap diagnostic (citecurv.eval.age_gap; 2026-11-30, Maor's "Measure on Colab first").

The same synthetic stream shape as tests/test_inject_run.py: papers of 2015 to 2023, cutoff 2023-03-30.
"""

import numpy as np
import pandas as pd
import pytest

from citecurv.curvature.overlap import reference_overlap
from citecurv.data.synthetic import generate_citation_stream
from citecurv.eval import inject_run as IR
from citecurv.eval.age_gap import age_gap_diagnostic, natural_prior_counts

CUTOFF = int((pd.Timestamp("2023-03-30") - pd.Timestamp("1970-01-01")).days)


@pytest.fixture(scope="module")
def stream():
    s = generate_citation_stream(n_works=9000, n_fields=3, years=(2015, 2023), refs_mean=8, emb_dim=8, seed=11)
    works, events = s["works"].copy(), s["events"][["event_id", "src_id", "dst_id", "t"]].copy()
    node_ids = set(events["src_id"]) | set(events["dst_id"])
    citing = events.loc[(events["t"] > CUTOFF - 400) & (events["t"] < CUTOFF - 30), "src_id"].unique()[:2]
    labels = pd.DataFrame({"event_id": events["event_id"], "label": events["src_id"].isin(citing).astype(int)})
    pos = labels["label"].to_numpy() == 1
    exclude = set(events.loc[pos, "src_id"]) | set(events.loc[pos, "dst_id"])
    rng = np.random.default_rng(3)
    some = events["dst_id"].drop_duplicates().sample(60, random_state=1).to_numpy()
    ctx = pd.DataFrame({"src_id": [f"CX{i}" for i in range(60)], "dst_id": some,
                        "t": rng.integers(CUTOFF - 3000, CUTOFF - 1000, 60)})
    ctx["event_id"] = np.arange(len(ctx)) + int(events["event_id"].max()) + 1
    ctx = ctx[["event_id", "src_id", "dst_id", "t"]]
    planted = IR.plant_groups(events, works, CUTOFF, 0, node_ids=node_ids, exclude_ids=exclude,
                              context_max_id=int(ctx["event_id"].max()), n_cartels=3, min_scored=0)
    return {"works": works, "labels": labels, "context": ctx, "planted": planted}


def test_natural_prior_counts_ignore_planted_rows():
    ev = pd.DataFrame({"event_id": [1, 2, 3, 4, 5, 6, 7], "src_id": list("abcdefg"),
                       "dst_id": ["X", "X", "X", "X", "X", "Y", "X"], "t": [1, 2, 2, 3, 4, 4, 5]})
    planted = np.array([False, True, False, True, False, True, True])
    got = natural_prior_counts(ev, planted)
    # natural rows of X before each row's t (strictly earlier): t1 -> 0, t2 -> 1 (row 1), t2 -> 1, t3 -> 2 (rows 1, 3),
    # t4 -> 2, Y t4 -> 0, t5 -> 3 (rows 1, 3, 5)
    assert got.tolist() == [0, 1, 1, 2, 2, 0, 3]


def test_official_line_reproduces_planted_checks(stream):
    p, ctx = stream["planted"], stream["context"]
    chk = IR.planted_checks(p, stream["works"], stream["labels"], context=ctx,
                            coupling=reference_overlap(p.events, context=ctx), cited_dates=None, cutoff=CUTOFF)
    diag = age_gap_diagnostic(p, stream["works"], stream["labels"], context=ctx, cutoff=CUTOFF)
    assert diag["direction"] == chk["directions"]["dst_age"]
    aged = [g for g in chk["groups"] if g.startswith("age_matched")]
    assert aged and set(diag["groups"]) == set(aged)
    assert any(chk["groups"][g]["dst_age_auroc_primary"] is not None for g in aged)  # a real number is compared
    for g in aged:
        want = chk["groups"][g]["dst_age_auroc_primary"]
        got = diag["groups"][g]["auroc_official"]
        assert (got is None and want is None) or got == pytest.approx(want, abs=1e-12)
        assert diag["groups"][g]["n_scored"] == chk["groups"][g]["n_scored"]


def test_report_rows_are_consistent(stream):
    p = stream["planted"]
    diag = age_gap_diagnostic(p, stream["works"], stream["labels"], context=stream["context"], cutoff=CUTOFF)
    for g, row in diag["groups"].items():
        assert row["n_planted"] == int((p.truth["group"] == g).sum())
        # a natural-only count never exceeds the full count, so no_selfwarm keeps a subset of the scored rows
        assert row["n_scored_natural_prior"] <= row["n_scored"] <= row["n_planted"]
        for key in ("auroc_official", "auroc_all_rows", "auroc_no_selfwarm", "auroc_drift", "auroc_construction"):
            v = row[key]
            assert v is None or 0.0 <= v <= 1.0
        assert row["n_reference"] > 0
        for key in ("young_scored_share_planted", "young_scored_share_natural"):
            v = row[key]
            assert v is None or 0.0 <= v <= 1.0
