"""metrics._paper_metrics(agg=...): the G10 per-paper aggregate stays the mean; max is opt-in (plan 2026-11-29)."""

import numpy as np

from citecurv.eval.metrics import _paper_metrics, ranking_metrics


def test_paper_metrics_default_is_mean():
    s = np.array([0.9, 0.1, 0.5, 0.4, 0.3])
    pos = np.array([1, 0, 0, 0, 0])
    papers = np.array(["p", "p", "q", "q", "r"])
    # mean: p 0.5, q 0.45, r 0.3; max: p 0.9, q 0.5, r 0.3
    assert _paper_metrics(s, pos, papers, (1,)) == ranking_metrics(np.array([0.5, 0.45, 0.3]),
                                                                   np.array([1, 0, 0]), ks=(1,))
    assert _paper_metrics(s, pos, papers, (1,), agg="mean") == _paper_metrics(s, pos, papers, (1,))


def test_paper_metrics_max_takes_the_largest_row():
    s = np.array([0.2, 0.1, 0.9, 0.4, 0.3])
    pos = np.array([1, 0, 0, 0, 0])
    papers = np.array(["p", "p", "q", "q", "r"])
    got = _paper_metrics(s, pos, papers, (1,), agg="max")
    assert got == ranking_metrics(np.array([0.2, 0.9, 0.3]), np.array([1, 0, 0]), ks=(1,))


def test_paper_metrics_rejects_an_unknown_aggregate():
    import pytest

    with pytest.raises(ValueError, match="agg"):
        _paper_metrics(np.array([0.1]), np.array([1]), np.array(["p"]), (1,), agg="median")
