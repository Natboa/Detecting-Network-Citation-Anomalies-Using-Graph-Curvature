"""load_run_result: a RunResult rebuilt from a run folder (plan 2026-11-29 S4.4/S4.5, Task 1).

Baselines are evaluated against S4.3's `full` runs in a later session, so the run must come back from its
folder with the same scored rows, split and config as the in-memory result.
"""

import numpy as np
import pandas as pd
import pytest

from citecurv.config import load_config
from citecurv.data.synthetic import load_fixture
from citecurv.pipeline import baseline_record, evaluate_baseline, load_run_result, run_pipeline


@pytest.fixture(scope="module")
def run_and_dir(tmp_path_factory):
    fx = load_fixture()
    cfg = load_config()
    cfg["scoring"]["components"]["min_cell"] = 5
    cfg["pipeline"] = {"screen_percentile_low": 0.1, "screen_percentile_high": 0.9}
    out = tmp_path_factory.mktemp("runs") / "no_curvature_0"
    res = run_pipeline(fx["events"], fx["works"], authorships=fx["authorships"], embeddings=fx["embeddings"],
                       event_labels=fx["event_labels"], cutoff=fx["meta"]["t_min"] - 1, variant="no_curvature",
                       seed=0, cfg=cfg, out_dir=out)
    return fx, res, out


def test_loaded_run_evaluates_like_the_in_memory_run(run_and_dir):
    fx, res, out = run_and_dir
    loaded = load_run_result(out)
    assert loaded.variant == res.variant and loaded.seed == res.seed
    assert loaded.config_hash == res.config_hash and loaded.data_hash == res.data_hash
    assert list(loaded.split) == list(res.split)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"event_id": fx["events"]["event_id"].to_numpy(),
                          "score": rng.standard_normal(len(fx["events"]))})
    a = evaluate_baseline(res, frame, fx["event_labels"])
    b = evaluate_baseline(loaded, frame, fx["event_labels"])
    assert a == b
    ra = baseline_record(res, "baseline", "toy", a)
    rb = baseline_record(loaded, "baseline", "toy", b)
    assert ra == rb


def test_loaded_run_refuses_an_incomplete_folder(run_and_dir, tmp_path):
    _, _, out = run_and_dir
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "metrics.json").write_bytes((out / "metrics.json").read_bytes())
    with pytest.raises(FileNotFoundError):
        load_run_result(broken)
