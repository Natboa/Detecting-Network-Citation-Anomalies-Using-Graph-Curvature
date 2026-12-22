"""The pinned decision module and the frozen config of the combined learner (plan 2026-12-15 idea 1, Task 5;
sections 7.3, 7.4 and 12b; rulings R1, R2, R6, R16 to R18, R20, R22, R25, R26, R28, R30, R32 to R34).

Fixture: the three hand-made learning realisations of tests/test_learner_train.py written as on Drive (val-only
tables with their code records under <tmp>/eval/learner/inj<r>/), and a fake repo root holding copies of the pinned
files, so a test can change a pinned file without touching the real repo.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from citecurv.eval.learner import decide as D
from citecurv.eval.learner import features as F
from citecurv.eval.learner import train as T

from test_learner_train import STREAMS, make_learning

REPO = Path(D.__file__).resolve().parents[4]
ROUNDS = 8


# ----------------------------------------------------------------------------- fixture


def fake_repo(root: Path) -> Path:
    for rel in D.PINNED_FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, root / rel)
    (root / "src/citecurv/eval/learner/report.py").write_text("# report code (not pinned)\n", encoding="utf-8")
    (root / "notebooks").mkdir(exist_ok=True)
    (root / "notebooks/50_eval.ipynb").write_text("{}\n", encoding="utf-8")
    return root


def set_stage_t(repo: Path, status: str, generator=None):
    p = repo / "configs/learner.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["stage_t"]["status"] = status
    if generator is not None:
        cfg["stage_t"]["generator"] = generator
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def small_cfg():
    cfg = yaml.safe_load((REPO / "configs/learner.yaml").read_text(encoding="utf-8"))
    cfg["fit"]["num_boost_round"] = ROUNDS
    return cfg


def drive(tmp: Path, L, *, streams=STREAMS, seed_k=0, tables=None):
    """Write the learning realisations as on Drive; returns the fit_inputs spec."""
    out = tmp / "eval" / "learner"
    base = out if seed_k == 0 else out / f"seed_{seed_k}"
    spec = {"phase": "freeze", "tables": {}, "truth": {}, "cartels": {}, "config": small_cfg(), "out_dir": out,
            "tgn_seed": seed_k}
    for r in streams:
        d = base / f"inj{r}"
        d.mkdir(parents=True, exist_ok=True)
        tab = (tables or L["tables"])[r]
        D.save_table(F.val_rows(tab), d / "table_val.parquet", REPO)
        L["truth"][r].to_parquet(d / "truth.parquet")
        L["cartels"][r].to_parquet(d / "cartels.parquet")
        spec["tables"][r] = d / "table_val.parquet"
        spec["truth"][r] = d / "truth.parquet"
        spec["cartels"][r] = d / "cartels.parquet"
    L["labels"].to_parquet(out / "event_labels.parquet")
    pd.DataFrame({"work_id": pd.Series([], dtype=str)}).to_parquet(out / "mask_work_ids.parquet")
    spec["event_labels"] = out / "event_labels.parquet"
    spec["mask_work_ids"] = out / "mask_work_ids.parquet"
    return spec


@pytest.fixture(scope="module")
def L():
    return make_learning(n_nat=500)


@pytest.fixture()
def world(tmp_path, L):
    repo = fake_repo(tmp_path / "repo")
    spec = drive(tmp_path, L)
    return {"repo": repo, "spec": spec, "out": spec["out_dir"], "L": L, "tmp": tmp_path}


def rehearse(w):
    """K3a's part of the decision code: rehearsal, control, alarms, rehearsal.json."""
    inputs = D.fit_inputs({**w["spec"], "phase": "rehearsal"})
    cfg = inputs["config"]
    reh = D.rehearsal(inputs, cfg)
    ctl = D.shuffled_truth_control(inputs, cfg, n_shuffles=4)
    al = D.alarms(reh, ctl, cfg)
    D.write_rehearsal(w["out"], w["repo"], reh, ctl, al)
    return reh, ctl, al


def freeze(w, *, rehearsed=True, status="deferred", ack=None, post_hoc=False):
    if rehearsed:
        rehearse(w)
    set_stage_t(w["repo"], status)
    inputs = D.fit_inputs(w["spec"])
    boosters = D.fit_all(inputs, inputs["config"], w["out"], nthread=1)
    return D.write_freeze(w["out"], w["repo"], boosters, nthread=1, tables_sha=inputs["tables_sha"], alarm_ack=ack,
                          post_hoc=post_hoc)


def _rebase(w, new_tmp: Path) -> dict:
    old = str(w["tmp"])

    def mv(v):
        if isinstance(v, dict):
            return {k: mv(x) for k, x in v.items()}
        if isinstance(v, Path) and str(v).startswith(old):
            return new_tmp / v.relative_to(w["tmp"])
        return v

    spec = {k: mv(v) for k, v in w["spec"].items()}
    return {**w, "tmp": new_tmp, "repo": new_tmp / "repo", "spec": spec, "out": spec["out_dir"]}


@pytest.fixture(scope="module")
def frozen_base(tmp_path_factory, L):
    pytest.importorskip("xgboost")
    tmp = tmp_path_factory.mktemp("frozen")
    w = {"repo": fake_repo(tmp / "repo"), "spec": drive(tmp, L), "L": L, "tmp": tmp}
    w["out"] = w["spec"]["out_dir"]
    freeze(w)
    return w


@pytest.fixture()
def frozen(frozen_base, tmp_path):
    """A copy of one frozen world per test (a freeze is 48 fits; each test may change its copy)."""
    shutil.copytree(frozen_base["tmp"], tmp_path / "w")
    return _rebase(frozen_base, tmp_path / "w")


def iv(point, lo, hi):
    return {"point": point, "lo": lo, "hi": hi}


def lev(*cells):
    return dict(zip(T.LEVELS, cells))


# ----------------------------------------------------------------------------- constants and config


def test_fold_for_group():
    assert D.fold_for_group("age_matched/blatant") == "lolo_blatant"
    assert D.fold_for_group("age_matched/subtle") == "lolo_subtle"
    assert D.fold_for_group("plain/moderate") == "all"
    for bad in ("clique/blatant", "age_matched/extreme", "age_matched", "text_matched/blatant"):
        with pytest.raises(ValueError):
            D.fold_for_group(bad)


def test_rows_name_known_feature_sets():
    assert len(D.ROWS) == 9 and set(D.FOLDS) == {"lolo_blatant", "lolo_moderate", "lolo_subtle", "all"}
    for row, (fs, targets) in D.ROWS.items():
        assert fs in F.FEATURE_SETS and set(targets) <= {"ring", "real"} and targets, row
    for fold, kept in D.FOLDS.items():
        if fold != "all":
            assert fold.split("_")[1] not in kept and len(kept) == 2
    assert D.LOSO_ROW == "learner_full"
    assert len(D.COMPARISON_A) == 15 and len(D.COMPARISON_T) == 12
    assert set(D.COMPARISON_T) == set(D.COMPARISON_A) - {"no_temporal", "full_learned", "cola"}
    assert D.CLAIMS["claim_3"] == D.COMPARISON_REAL and D.REAL_CLUSTERINGS == ("src", "dst", "batch")


def test_yaml_mirrors_the_code():
    cfg = yaml.safe_load((REPO / "configs/learner.yaml").read_text(encoding="utf-8"))
    assert (cfg["periods"]["B"], cfg["periods"]["C"]) == (D.B, D.C) == (19254, 19446)
    assert {k: tuple(v) for k, v in cfg["realisations"].items()} == D.REALISATIONS
    assert tuple(cfg["features"]) == F.FEATURES
    assert {k: tuple(v) for k, v in cfg["feature_sets"].items()} == F.FEATURE_SETS
    from citecurv.eval.baselines.tier2_xgb import DEFAULT_PARAMS

    assert cfg["fit"]["params"] == DEFAULT_PARAMS
    assert (cfg["fit"]["num_boost_round"], cfg["fit"]["seed"], cfg["fit"]["nthread"]) == (300, 0, 1)
    assert cfg["fit"]["nthread_rule"] == D.NTHREAD_RULE
    assert cfg["weights"] == D.WEIGHT_SHARES
    assert {k: tuple(v) for k, v in cfg["folds"].items()} == D.FOLDS
    assert {k: (v["features"], tuple(v["targets"])) for k, v in cfg["rows"].items()} == D.ROWS
    assert cfg["loso_row"] == D.LOSO_ROW
    assert tuple(cfg["rehearsal"]["rows"]) == D.REHEARSAL_ROWS and cfg["rehearsal"]["n_shuffles"] == 20
    assert cfg["alarms"] == D.ALARM_RULES
    assert cfg["success"] == D.SUCCESS_RULE
    assert tuple(cfg["comparison_a"]) == D.COMPARISON_A and tuple(cfg["comparison_t"]) == D.COMPARISON_T
    assert tuple(cfg["comparison_real"]) == D.COMPARISON_REAL
    assert tuple(cfg["real_clusterings"]) == D.REAL_CLUSTERINGS
    assert tuple(tuple(p) for p in cfg["comparison_d"]) == D.COMPARISON_D
    assert tuple(cfg["comparison_e"]) == D.COMPARISON_E
    for block in ("curvature", "tgn"):
        assert set(cfg["share_wording"][block]) == set(D.SHARE_CASES)
    assert "4.1.2" in cfg["share_wording"]["curvature"]["null"] and "4.1.2" not in cfg["share_wording"]["tgn"]["null"]
    assert cfg["unseen_floor"] == D.UNSEEN_FLOOR == {"min_events": 40, "min_clusters": 5}
    assert cfg["nan_share_gate_points"] == D.NAN_GATE_POINTS == 5
    assert cfg["mask_expected_count"] == D.MASK_EXPECTED == 1353
    assert tuple(cfg["stage_s"]["seeds"]) == D.STAGE_S_SEEDS == (1, 2)
    st = cfg["stage_t"]
    assert st["status"] in (*D.STAGE_T_STATUSES, "pending")
    assert st["group_names"] == [f"age_matched/{lv}" for lv in T.LEVELS]
    assert st["matching_variable"] and st["gates"] and "generator" in st
    assert cfg["stage_u"]["rule"] and cfg["stage_u"]["power"]
    mr = dict(cfg["matched_reading"])
    assert tuple(mr.pop("reasons")) == D.MATCHED_REASONS
    assert tuple(mr.pop("by_construction")) == D.MATCHED_BY_CONSTRUCTION
    assert mr == D.MATCHED_READING and D.MATCHED_READING["coverage_min"] == 2 / 3


# ----------------------------------------------------------------------------- inputs


def test_fit_inputs_allow_list(world):
    spec = world["spec"]
    inputs = D.fit_inputs(spec)
    assert set(inputs["tables"]) == set(STREAMS)
    ids = set().union(*[set(t["event_id"]) for t in inputs["tables"].values()])
    assert set(inputs["event_labels"]["event_id"]) <= ids
    with pytest.raises(ValueError, match="allow-list"):
        D.fit_inputs({**spec, "works": "x"})
    # a table that holds a test row
    t = pd.read_parquet(spec["tables"][10])
    t.loc[t.index[0], "split"] = "test"
    bad = world["tmp"] / "eval" / "learner" / "bad" / "table_val.parquet"
    bad.parent.mkdir(parents=True)
    D.save_table(t, bad, REPO)
    with pytest.raises(ValueError, match="split"):
        D.fit_inputs({**spec, "tables": {**spec["tables"], 10: bad}})
    # a table path outside eval/learner
    s45 = world["tmp"] / "eval" / "s45" / "inj10" / "table_val.parquet"
    s45.parent.mkdir(parents=True)
    shutil.copy(spec["tables"][10], s45)
    shutil.copy(D.code_record_path(spec["tables"][10]), D.code_record_path(s45))
    with pytest.raises(ValueError, match="outside"):
        D.fit_inputs({**spec, "tables": {**spec["tables"], 10: s45}})
    # a seed-0 table handed to a seed-1 phase, and a seed-1 table handed to a seed-0 phase
    with pytest.raises(ValueError, match="outside"):
        D.fit_inputs({**spec, "tgn_seed": 1})
    s1 = world["tmp"] / "eval" / "learner" / "seed_1" / "inj10" / "table_val.parquet"
    s1.parent.mkdir(parents=True)
    shutil.copy(spec["tables"][10], s1)
    shutil.copy(D.code_record_path(spec["tables"][10]), D.code_record_path(s1))
    with pytest.raises(ValueError, match="outside"):
        D.fit_inputs({**spec, "tables": {**spec["tables"], 10: s1}})


def test_fit_inputs_refuses_table_of_other_code(world):
    spec = world["spec"]
    rec_path = D.code_record_path(spec["tables"][11])
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["src/citecurv/eval/baselines/tier1_stats.py"] = "0" * 64
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="code"):
        D.fit_inputs(spec)
    rec_path.unlink()
    with pytest.raises(ValueError, match="code"):
        D.fit_inputs(spec)


def test_make_mask_count_guard():
    works = pd.DataFrame({"work_id": ["a", "b", "c", "d", "e"], "doi_norm": ["10.1/a", "10.1/b", None, "10.1/d", "10.1/e"],
                          "is_retracted_oa": [True, True, True, False, True]})
    labels = pd.DataFrame({"doi_norm": ["10.1/b"]})
    m = D.make_mask(works, labels, expected=2)
    assert list(m) == ["a", "e"]  # c has no DOI, d is not flagged, b is labelled
    with pytest.raises(ValueError, match="1353|expected"):
        D.make_mask(works, labels, expected=1353)


# ----------------------------------------------------------------------------- rehearsal and control


def test_rehearsal_rows_are_disjoint(world):
    inputs = D.fit_inputs({**world["spec"], "phase": "rehearsal"})
    last = max(STREAMS)
    for fold in ("lolo_blatant", "lolo_moderate", "lolo_subtle"):
        fit_frame, read = D.rehearsal_sets(inputs, inputs["config"], fold)
        assert last not in set(fit_frame["r"])
        assert not set(fit_frame["event_id"]) & set(read["event_id"])
        level = fold.split("_")[1]
        planted_read = read[read["y"] == 1]
        held = set(world["L"]["truth"][last].loc[world["L"]["truth"][last]["group"] == f"age_matched/{level}",
                                                 "event_id"])
        assert set(planted_read["event_id"]) == held
        neg = read[read["y"] == 0]
        assert (D.half_of(neg["src_id"]) == "B").all() and neg["dst_in_slice"].all()
        assert not set(neg["event_id"]) & world["L"]["real_ids"]
        nat_fit = fit_frame[fit_frame["kind"] != "ring"]
        tab = inputs["tables"][min(STREAMS)].set_index("event_id")
        assert (D.half_of(tab.loc[nat_fit["event_id"].unique(), "src_id"]) == "A").all()


def test_half_of_is_fixed():
    ids = pd.Series([f"W{i}" for i in range(400)])
    h = D.half_of(ids)
    assert set(h) == {"A", "B"} and 150 < (h == "A").sum() < 250
    assert (D.half_of(ids[::-1]) == h[::-1]).all()  # a function of the id alone
    assert list(D.half_of(pd.Series(["W1", "W2", "W3"]))) == list(h[1:4])


def test_rehearsal_fits_only_full_and_cheap(world, monkeypatch):
    seen = []
    monkeypatch.setattr(D.train, "fit", lambda frame, feats, **kw: seen.append(tuple(feats)) or _Const())
    monkeypatch.setattr(D.train, "score", lambda b, table, feats, part="test": pd.DataFrame(
        {"event_id": table["event_id"].to_numpy(), "score": 0.5}))
    out = D.rehearsal(D.fit_inputs({**world["spec"], "phase": "rehearsal"}), world["spec"]["config"])
    assert set(out) == {"learner_full", "learner_cheap"}
    assert set(seen) == {F.FEATURE_SETS["full"], F.FEATURE_SETS["cheap"]} and len(seen) == 6


class _Const:
    feature_names = None


def test_rehearsal_reports_levels(world):
    pytest.importorskip("xgboost")
    out = D.rehearsal(D.fit_inputs({**world["spec"], "phase": "rehearsal"}), world["spec"]["config"])
    for row in ("learner_full", "learner_cheap"):
        assert set(out[row]) == set(T.LEVELS)
        assert all(0.0 <= v <= 1.0 for v in out[row].values())
    assert min(out["learner_full"].values()) > 0.8  # the fixture's rings carry a strong s_geom signal


def test_shuffled_flags_are_shared_and_split(world):
    inputs = D.fit_inputs({**world["spec"], "phase": "rehearsal"})
    flags = D.shuffled_flags(inputs, n_shuffles=3, seed=0)
    n_flag = int((~inputs["tables"][min(STREAMS)]["cold_start"]
                  & inputs["tables"][min(STREAMS)]["event_id"].isin(inputs["truth"][min(STREAMS)]["event_id"])).sum())
    assert all(len(f) == n_flag for f in flags) and len({frozenset(f) for f in flags}) == 3
    fit_frame, read = D.control_sets(inputs, flags[0])
    nat = inputs["tables"][min(STREAMS)]
    nat_ids = set(nat.loc[~nat["event_id"].isin(inputs["truth"][min(STREAMS)]["event_id"]), "event_id"])
    assert set(flags[0]) <= nat_ids  # flagged among natural rows, the same ids in every stream
    assert max(STREAMS) not in set(fit_frame["r"]) and not set(fit_frame["event_id"]) & set(read["event_id"])
    tab = nat.set_index("event_id")
    assert (D.half_of(tab.loc[fit_frame["event_id"].unique(), "src_id"]) == "A").all()
    assert (D.half_of(tab.loc[read["event_id"], "src_id"]) == "B").all()
    assert fit_frame["y"].sum() > 0 and read["y"].sum() > 0
    w = fit_frame.groupby("y")["w"].sum()
    assert w[1] == pytest.approx(w[0])


def test_shuffled_truth_control_is_near_chance(world):
    pytest.importorskip("xgboost")
    out = D.shuffled_truth_control(D.fit_inputs({**world["spec"], "phase": "rehearsal"}), world["spec"]["config"],
                                   n_shuffles=6)
    assert len(out["values"]) == 6 and out["n_flag"] > 0
    assert abs(out["mean"] - 0.5) < 0.1
    assert out["se"] == pytest.approx(np.std(out["values"], ddof=1) / np.sqrt(6))


def test_alarm_rules():
    cfg = small_cfg()
    healthy = {"learner_full": lev(0.8, 0.7, 0.6), "learner_cheap": lev(0.9, 0.8, 0.7)}
    ctl = {"values": [0.5, 0.52, 0.48, 0.51], "mean": 0.5025, "se": 0.0085}
    assert D.alarms(healthy, ctl, cfg) == []
    a = D.alarms({**healthy, "learner_cheap": lev(0.996, 0.8, 0.7)}, ctl, cfg)
    assert [(x["name"], x["row"], x["level"]) for x in a] == [("a", "learner_cheap", "blatant")]
    b = D.alarms({**healthy, "learner_full": lev(0.8, 0.7, 0.54)}, ctl, cfg)
    assert [(x["name"], x["level"], x["value"]) for x in b] == [("b", "subtle", 0.54)]
    ignored = D.alarms({**healthy, "learner_real_only": lev(0.1, 0.1, 0.1)}, ctl, cfg)
    assert ignored == []
    c = D.alarms(healthy, {"values": [0.6] * 4, "mean": 0.6, "se": 0.01}, cfg)
    assert [x["name"] for x in c] == ["c"]
    assert D.alarms(healthy, {"values": [0.52] * 4, "mean": 0.52, "se": 0.01}, cfg) == []


def test_positive_control_trips_the_alarm(tmp_path, L):
    pytest.importorskip("xgboost")
    tables = {}
    rng = np.random.default_rng(4)
    for r in STREAMS:
        t = L["tables"][r].copy()
        flag = t["event_id"].isin(L["truth"][r]["event_id"]).to_numpy(dtype=float)
        t["burst_z"] = flag + rng.normal(0, 0.01, len(t))  # a noisy copy of the truth flag in a cheap feature
        tables[r] = t
    spec = drive(tmp_path, L, tables=tables)
    inputs = D.fit_inputs({**spec, "phase": "rehearsal"})
    reh = D.rehearsal(inputs, inputs["config"])
    ctl = {"values": [0.5] * 4, "mean": 0.5, "se": 0.01}
    assert any(a["name"] == "a" for a in D.alarms(reh, ctl, inputs["config"]))


# ----------------------------------------------------------------------------- fits and the freeze


@pytest.mark.parametrize("n_streams", [3, 4])
def test_fit_all_counts_and_names(tmp_path, n_streams):
    pytest.importorskip("xgboost")
    streams = tuple(range(10, 10 + n_streams))
    Ln = make_learning(streams=streams, n_nat=500)
    spec = drive(tmp_path, Ln, streams=streams)
    inputs = D.fit_inputs(spec)
    b = D.fit_all(inputs, inputs["config"], spec["out_dir"], nthread=1)
    assert len(b) == 36 + 4 * n_streams
    want = {f"{row}__{fold}" for row in D.ROWS for fold in D.FOLDS}
    want |= {f"learner_full__{fold}__without_{r}" for fold in D.FOLDS for r in streams}
    assert set(b) == want
    for name, info in b.items():
        assert (spec["out_dir"] / info["path"]).exists() and len(info["sha256"]) == 64
        if "__without_" in name:
            r = int(name.rsplit("_", 1)[1])
            assert r not in info["streams"] and len(info["streams"]) == n_streams - 1
        else:
            assert info["streams"] == list(streams)


def test_freeze_lists_every_pinned_file(frozen):
    fr = json.loads((frozen["out"] / "freeze.json").read_text(encoding="utf-8"))
    assert set(fr["pinned"]) == set(D.PINNED_FILES)
    assert len(fr["boosters"]) == 48 and fr["nthread"] == 1 and fr["post_hoc"] is False
    assert set(fr["versions"]) == {"xgboost", "numpy", "pandas"}
    assert fr["stage_t"]["status"] == "deferred" and fr["mask_work_ids"] and set(fr["tables"]) == {"10", "11", "12"}
    assert D.check_freeze(frozen["out"], frozen["repo"])["status"] == "PASS"


@pytest.mark.parametrize("what", [*D.PINNED_FILES, "booster", "table", "mask"])
def test_check_freeze_refuses_changed_pinned_file(frozen, what):
    if what == "booster":
        p = next((frozen["out"] / "boosters").glob("*.json"))
    elif what == "table":
        p = frozen["spec"]["tables"][10]
    elif what == "mask":
        p = frozen["out"] / "mask_work_ids.parquet"
    else:
        p = frozen["repo"] / what
    p.write_bytes(p.read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match="differs"):
        D.check_freeze(frozen["out"], frozen["repo"])


def test_check_freeze_accepts_changed_report_code(frozen):
    for rel in ("src/citecurv/eval/learner/report.py", "notebooks/50_eval.ipynb"):
        p = frozen["repo"] / rel
        p.write_text(p.read_text(encoding="utf-8") + "# amended\n", encoding="utf-8")
    assert D.check_freeze(frozen["out"], frozen["repo"])["status"] == "PASS"


def test_freeze_refused_after_opened(frozen):
    D.mark_opened(frozen["out"], stage="first", commit="abc")
    with pytest.raises(ValueError, match="opened"):
        freeze(frozen, rehearsed=False)


def test_freeze_refused_with_unacknowledged_alarm(world):
    pytest.importorskip("xgboost")
    rehearse(world)
    (world["out"] / "alarm.json").write_text(json.dumps([{"name": "b", "row": "learner_full", "level": "subtle",
                                                          "value": 0.52}]), encoding="utf-8")
    with pytest.raises(ValueError, match="alarm"):
        freeze(world, rehearsed=False)


def test_freeze_accepted_with_alarm_ack(world):
    pytest.importorskip("xgboost")
    rehearse(world)
    alarm = [{"name": "b", "row": "learner_full", "level": "subtle", "value": 0.52}]
    (world["out"] / "alarm.json").write_text(json.dumps(alarm), encoding="utf-8")
    ack = [{"name": "b", "level": "subtle", "date": "2026-12-22", "words": "the subtle level is weak, not broken",
            "reason": "known weak level"}]
    (world["out"] / "alarm_ack.json").write_text(json.dumps(ack), encoding="utf-8")
    fr = freeze(world, rehearsed=False)
    assert fr["alarm_ack"] == ack
    assert json.loads((world["out"] / "freeze.json").read_text(encoding="utf-8"))["alarm_ack"] == ack


def test_freeze_refused_without_stage_t_status(world):
    pytest.importorskip("xgboost")
    with pytest.raises(ValueError, match="stage_t"):
        freeze(world, status="pending")


def test_freeze_refuses_unrehearsed_code(world):
    pytest.importorskip("xgboost")
    rehearse(world)
    p = world["repo"] / "src/citecurv/eval/learner/train.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# fixed after K3a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rehears"):
        freeze(world, rehearsed=False)
    with pytest.raises(ValueError, match="rehears"):
        (world["out"] / "rehearsal.json").unlink()
        freeze(world, rehearsed=False)


def test_freeze_accepts_stage_t_status_set_after_rehearsal(world):
    pytest.importorskip("xgboost")
    set_stage_t(world["repo"], "pending")
    rehearse(world)
    fr = freeze(world, rehearsed=False, status="withdrawn")  # set after K3a (R33)
    assert fr["stage_t"]["status"] == "withdrawn"


def test_refreeze_before_opening_keeps_the_old_file(frozen):
    freeze(frozen, rehearsed=False)
    assert (frozen["out"] / "freeze_superseded_1.json").exists()
    assert D.check_freeze(frozen["out"], frozen["repo"])["freeze_file"] == "freeze.json"


def test_posthoc_freeze_needs_ack_and_flags(frozen):
    D.mark_opened(frozen["out"], stage="first", commit="abc")
    with pytest.raises(ValueError, match="post"):
        freeze(frozen, rehearsed=False, post_hoc=True)
    (frozen["out"] / "posthoc_ack.json").write_text(json.dumps({"date": "2026-12-23", "words": "yes",
                                                                 "reason": "fault in train.py"}), encoding="utf-8")
    fr = freeze(frozen, rehearsed=False, post_hoc=True)
    assert fr["post_hoc"] is True and (frozen["out"] / "freeze_posthoc_1.json").exists()
    assert (frozen["out"] / "freeze.json").exists()  # the first freeze stays
    chk = D.check_freeze(frozen["out"], frozen["repo"])
    assert chk["post_hoc"] is True and chk["freeze_file"] == "freeze_posthoc_1.json"
    assert all(p.startswith("posthoc_1/") for p in [v["path"] for v in fr["boosters"].values()])
    (frozen["out"] / "posthoc_ack.json").unlink()
    with pytest.raises(ValueError, match="posthoc_ack"):
        D.check_freeze(frozen["out"], frozen["repo"])


def test_load_booster_refuses_unfrozen_file(frozen):
    b = D.load_booster(frozen["out"], "learner_full", "lolo_blatant")
    assert b.feature_names == list(F.FEATURES)
    D.load_booster(frozen["out"], "learner_full", "all", left_out=11)
    p = frozen["out"] / "boosters" / "learner_cheap__all.json"
    p.write_bytes(p.read_bytes().replace(b"}", b" }", 1))
    with pytest.raises(ValueError, match="sha256"):
        D.load_booster(frozen["out"], "learner_cheap", "all")
    with pytest.raises(ValueError, match="not frozen"):
        D.load_booster(frozen["out"], "learner_full", "lolo_blatant", left_out=99)


def test_nthread_rule():
    assert D.nthread_from_probe({"fit_s": 14 * 60}, small_cfg()) == 1
    assert D.nthread_from_probe({"fit_s": 16 * 60}, small_cfg()) == 8


# ----------------------------------------------------------------------------- further TGN seeds


def seed_world(frozen, *, change=None):
    L = frozen["L"]
    tables = {}
    for r in STREAMS:
        t = L["tables"][r].copy()
        t["s_embed"] = t["s_embed"] + 0.25  # another TGN training moves s_embed and s_curvdyn only
        t["s_curvdyn"] = t["s_curvdyn"] - 0.1
        if change:
            t[change] = t[change] + 0.5
        tables[r] = t
    return drive(frozen["tmp"], L, seed_k=1, tables=tables)


def test_seed_tables_check(L):
    a = F.val_rows(L["tables"][10])
    b = a.assign(s_embed=a["s_embed"] + 1.0, s_curvdyn=a["s_curvdyn"] * 2)
    assert D.seed_tables_differ_only_by_tgn(a, b, tol=1e-12, component_tol=1e-9)["status"] == "PASS"
    for col in ("venue_gini", "overlap_share", "forman_f", "cited_age_days"):
        assert D.seed_tables_differ_only_by_tgn(a, a.assign(**{col: a[col] + 1e-6}), tol=1e-12,
                                                component_tol=1e-9)["status"] == "FAIL", col
    for col in ("s_geom", "s_temp"):
        assert D.seed_tables_differ_only_by_tgn(a, a.assign(**{col: a[col] + 1e-10}), tol=1e-12,
                                                component_tol=1e-9)["status"] == "PASS", col
        assert D.seed_tables_differ_only_by_tgn(a, a.assign(**{col: a[col] + 1e-6}), tol=1e-12,
                                                component_tol=1e-9)["status"] == "FAIL", col
    assert D.seed_tables_differ_only_by_tgn(a, a.iloc[1:], tol=1e-12, component_tol=1e-9)["status"] == "FAIL"


def test_seed_refit_allowed_after_opened(frozen):
    D.mark_opened(frozen["out"], stage="first", commit="abc")
    spec = seed_world(frozen)
    inputs = D.fit_inputs({**spec, "phase": "fit_seed"})
    fr = D.fit_seed(inputs, inputs["config"], frozen["out"], frozen["repo"], k=1, component_tol=1e-9)
    assert len(fr["boosters"]) == 36 and fr["nthread"] == 1
    assert all(v["path"].startswith("seed_1/") for v in fr["boosters"].values())
    assert D.check_seed_freeze(frozen["out"], 1)["status"] == "PASS"
    b = D.load_booster(frozen["out"], "learner_full", "all", tgn_seed=1)
    assert b.feature_names == list(F.FEATURES)


def test_seed_refit_refused_when_check_freeze_fails(frozen):
    spec = seed_world(frozen)
    p = frozen["repo"] / "src/citecurv/eval/learner/decide.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    inputs = D.fit_inputs({**spec, "phase": "fit_seed"})
    with pytest.raises(ValueError, match="differs"):
        D.fit_seed(inputs, inputs["config"], frozen["out"], frozen["repo"], k=1, component_tol=1e-9)


def test_seed_refit_refused_when_a_cheap_column_moved(frozen):
    spec = seed_world(frozen, change="citing_ref_count")
    inputs = D.fit_inputs({**spec, "phase": "fit_seed"})
    with pytest.raises(ValueError, match="TGN"):
        D.fit_seed(inputs, inputs["config"], frozen["out"], frozen["repo"], k=1, component_tol=1e-9)


def test_seed_final_refuses_changed_seed_booster(frozen):
    spec = seed_world(frozen)
    inputs = D.fit_inputs({**spec, "phase": "fit_seed"})
    D.fit_seed(inputs, inputs["config"], frozen["out"], frozen["repo"], k=1, component_tol=1e-9)
    p = frozen["out"] / "seed_1" / "boosters" / "learner_full__all.json"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs"):
        D.check_seed_freeze(frozen["out"], 1)
    with pytest.raises(ValueError):
        D.load_booster(frozen["out"], "learner_full", "all", tgn_seed=1)
    with pytest.raises(ValueError, match="freeze_seed_2"):
        D.check_seed_freeze(frozen["out"], 2)


# ----------------------------------------------------------------------------- stage T


def test_check_stage_t(world):
    pytest.importorskip("xgboost")
    gen = world["repo"] / "src/citecurv/eval/stage_t_gen.py"
    gen.write_text("# generator\n", encoding="utf-8")
    (world["out"] / "t").mkdir(parents=True)
    (world["out"] / "t" / "manifest_T0.json").write_text("{}", encoding="utf-8")
    set_stage_t(world["repo"], "frozen", generator="src/citecurv/eval/stage_t_gen.py")
    rehearse(world)
    freeze(world, rehearsed=False, status="frozen")
    cfg = yaml.safe_load((world["repo"] / "configs/learner.yaml").read_text(encoding="utf-8"))
    assert D.check_stage_t(world["out"], world["repo"], cfg)["status"] == "PASS"
    fr = json.loads((world["out"] / "freeze.json").read_text(encoding="utf-8"))
    assert fr["stage_t"]["generator_sha256"] and fr["stage_t"]["manifest_sha256"]
    gen.write_text("# generator, changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="generator"):
        D.check_stage_t(world["out"], world["repo"], cfg)
    with pytest.raises(ValueError, match="differs"):
        D.check_freeze(world["out"], world["repo"])
    gen.write_text("# generator\n", encoding="utf-8")
    with pytest.raises(ValueError, match="withdrawn"):
        D.check_stage_t(world["out"], world["repo"], {**cfg, "stage_t": {**cfg["stage_t"], "status": "withdrawn"}})
    deferred = {**cfg, "stage_t": {**cfg["stage_t"], "status": "deferred"}}
    with pytest.raises(ValueError, match="freeze_t"):
        D.check_stage_t(world["out"], world["repo"], deferred)
    D.write_stage_t_freeze(world["out"], world["repo"], deferred)
    assert D.check_stage_t(world["out"], world["repo"], deferred)["status"] == "PASS"
    (world["out"] / "t" / "manifest_T0.json").write_text('{"x": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        D.check_stage_t(world["out"], world["repo"], deferred)


def test_write_stage_t_freeze_only_when_deferred(tmp_path):
    cfg = small_cfg()
    for status in ("frozen", "withdrawn", "pending"):
        with pytest.raises(ValueError, match="deferred"):
            D.write_stage_t_freeze(tmp_path, REPO, {**cfg, "stage_t": {**cfg["stage_t"], "status": status}})


# ----------------------------------------------------------------------------- reading rules


def test_success_rule():
    assert D.better_than(lev(iv(0.05, 0.01, 0.09), iv(0.04, 0.005, 0.08), iv(0.01, -0.02, 0.04))) == "established"
    assert D.better_than(lev(iv(0.05, 0.01, 0.09), iv(0.04, 0.005, 0.08), iv(-0.01, -0.03, 0.02))) \
        == "not established"  # a non-positive point on the third level
    assert D.better_than(lev(iv(0.05, 0.01, 0.09), iv(0.01, -0.01, 0.03), iv(0.01, -0.02, 0.04))) \
        == "not established"  # one level excludes 0
    assert D.better_than(lev(iv(-0.05, -0.09, -0.01), iv(-0.04, -0.08, -0.005), iv(0.01, -0.02, 0.04))) \
        == "contradicted"
    assert D.better_than(lev(iv(-0.05, -0.09, -0.01), iv(0.01, -0.02, 0.04), iv(0.01, -0.02, 0.04))) \
        == "not established"  # wholly below 0 on one level only: not "excludes 0" in our favour, not contradicted


def test_claim_outcome():
    good = lev(iv(0.05, 0.01, 0.09), iv(0.04, 0.01, 0.08), iv(0.02, -0.01, 0.05))
    weak = lev(iv(0.02, -0.01, 0.05), iv(0.02, -0.01, 0.05), iv(0.02, -0.01, 0.05))
    bad = lev(iv(-0.05, -0.09, -0.01), iv(-0.04, -0.08, -0.01), iv(0.0, -0.03, 0.03))
    comps = {m: good for m in D.COMPARISON_A}
    assert D.claim_outcome(comps)["outcome"] == "established"
    one = D.claim_outcome({**comps, "dst_age": weak})
    assert one["outcome"] == "not established" and one["failed"] == ["dst_age"]
    con = D.claim_outcome({**comps, "text_cosine": bad})
    assert con["outcome"] == "contradicted" and con["contradicted_by"] == ["text_cosine"]
    assert D.claim_outcome(None)["outcome"] == "not testable"


def test_claim_3_rule():
    cl = lambda a, b, c: dict(zip(D.REAL_CLUSTERINGS, (a, b, c)))  # noqa: E731
    all3 = cl(iv(0.03, 0.01, 0.05), iv(0.03, 0.005, 0.06), iv(0.03, 0.002, 0.07))
    assert D.better_than(all3, levels_needed=3) == "established"
    two = cl(iv(0.03, 0.01, 0.05), iv(0.03, 0.005, 0.06), iv(0.03, -0.01, 0.07))
    assert D.better_than(two, levels_needed=3) == "not established"
    below = cl(iv(-0.03, -0.05, -0.01), iv(-0.03, -0.06, -0.005), iv(-0.03, -0.07, 0.01))
    assert D.better_than(below, levels_needed=3) == "not established"
    assert D.better_than(cl(*[iv(-0.03, -0.05, -0.01)] * 3), levels_needed=3) == "contradicted"
    assert D.claim_outcome(None, levels_needed=3)["outcome"] == "not testable"
    assert D.claim_outcome({m: all3 for m in D.COMPARISON_REAL}, levels_needed=3)["outcome"] == "established"


def test_share_reading():
    passes = lev(iv(0.03, 0.01, 0.05), iv(0.03, 0.01, 0.05), iv(0.01, -0.01, 0.03))
    holds0 = lev(iv(0.01, -0.02, 0.04), iv(0.0, -0.03, 0.03), iv(0.01, -0.02, 0.04))
    below = lev(iv(-0.04, -0.06, -0.01), iv(-0.03, -0.05, -0.01), iv(0.0, -0.02, 0.02))
    mixed = lev(iv(0.04, 0.01, 0.07), iv(0.0, -0.03, 0.03), iv(0.0, -0.03, 0.03))
    assert D.share_reading(upper=holds0, lower=passes) == "adds"  # case 1 wins over case 2 (order)
    assert D.share_reading(upper=holds0, lower=holds0) == "null"
    assert D.share_reading(upper=below, lower=below) == "better_without"
    assert D.share_reading(upper=mixed, lower=holds0) == "not_established"


def test_seed_stability():
    first = {m: lev(iv(0.05, 0.02, 0.08), iv(0.05, 0.02, 0.08), iv(0.05, 0.02, 0.08)) for m in ("a", "b")}
    ok = {1: {"a": lev(0.03, 0.04, 0.05), "b": lev(0.06, 0.03, 0.03)}, 2: {"a": lev(0.03, 0.03, 0.03),
                                                                             "b": lev(0.03, 0.03, 0.03)}}
    out = D.seed_stability(first, ok)
    assert out["stability"] == "stable" and out["n_cells"] == 12
    below = {**ok, 2: {**ok[2], "b": lev(0.03, 0.01, 0.03)}}  # 0.01 < seed 0's lower bound 0.02
    out = D.seed_stability(first, below)
    assert out["stability"] == "not stable across TGN trainings"
    assert out["breaking"] == [{"seed": 2, "comparator": "b", "level": "moderate", "point": 0.01, "bound": 0.02}]
    weak = {m: lev(iv(0.01, -0.02, 0.04), iv(0.01, -0.02, 0.04), iv(0.05, 0.02, 0.08)) for m in ("a", "b")}
    flipped = {1: {"a": lev(-0.01, 0.03, 0.03), "b": lev(0.03, 0.03, 0.03)}}
    assert D.seed_stability(weak, flipped)["stability"] == "not applicable"
    # a sign flip above seed 0's lower bound does not trigger it (a lower bound below 0 on that cell)
    mixed = {"a": lev(iv(0.01, -0.02, 0.04), iv(0.05, 0.02, 0.08), iv(0.05, 0.02, 0.08))}  # established
    out = D.seed_stability(mixed, {1: {"a": lev(-0.01, 0.03, 0.03)}})
    assert out["stability"] == "stable" and out["n_sign_differs"] == 1
    # claim 3: one point per comparator against the lowest of seed 0's three lower bounds
    cl3 = {"x": dict(zip(D.REAL_CLUSTERINGS, (iv(0.04, 0.02, 0.06), iv(0.04, 0.01, 0.07), iv(0.04, 0.015, 0.06))))}
    assert D.seed_stability(cl3, {1: {"x": {"unseen": 0.012}}}, levels_needed=3)["stability"] == "stable"
    assert D.seed_stability(cl3, {1: {"x": {"unseen": 0.009}}}, levels_needed=3)["stability"] \
        == "not stable across TGN trainings"


def test_stage_u_reading():
    good = lev(iv(0.05, 0.02, 0.08), iv(0.05, 0.01, 0.09), iv(0.02, -0.01, 0.05))
    first = {"a": good, "b": good}
    fresh_ok = {"a": lev(iv(0.03, -0.01, 0.07), iv(0.02, -0.02, 0.06), iv(-0.01, -0.04, 0.02)), "b": good}
    out = D.stage_u_reading(first, fresh_ok, first)
    assert [out[k]["outcome"] for k in ("first", "fresh", "pooled")] == ["established", "not established",
                                                                         "established"]
    assert out["consistent"] is True and out["breaking"] == []
    non_pos = {**fresh_ok, "a": lev(iv(0.03, -0.01, 0.07), iv(-0.01, -0.04, 0.02), iv(0.02, -0.01, 0.05))}
    out = D.stage_u_reading(first, non_pos, first)
    assert out["consistent"] is False and out["breaking"] == [{"comparator": "a", "level": "moderate",
                                                              "reason": "fresh point not positive"}]
    contra = {**fresh_ok, "b": lev(iv(-0.05, -0.09, -0.01), iv(-0.05, -0.09, -0.01), iv(0.0, -0.03, 0.03))}
    out = D.stage_u_reading(first, contra, first)
    assert out["consistent"] is False and {"comparator": "b", "level": None,
                                           "reason": "contradicted on the fresh realisations"} in out["breaking"]
    weak = {"a": lev(iv(0.01, -0.02, 0.04), iv(0.01, -0.02, 0.04), iv(0.01, -0.02, 0.04))}
    assert D.stage_u_reading(weak, weak, weak)["consistent"] is None


# ----------------------------------------------------------------------------- final review fixes (Fable 5.2, 2026-12-21)


def test_alarm_on_a_missing_or_nan_auroc():
    # broken (review B1): a NaN AUROC, or a rehearsal row with no level at all, raised no alarm
    cfg = small_cfg()
    healthy = {"learner_full": lev(0.8, 0.7, 0.6), "learner_cheap": lev(0.9, 0.8, 0.7)}
    ctl = {"values": [0.5] * 4, "mean": 0.5, "se": 0.01}
    a = D.alarms({**healthy, "learner_cheap": lev(0.9, float("nan"), 0.7)}, ctl, cfg)
    assert [(x["name"], x["level"]) for x in a] == [("a", "moderate")]
    b = D.alarms({"learner_cheap": healthy["learner_cheap"]}, ctl, cfg)
    assert [(x["name"], x["row"], x["level"]) for x in b] == [("b", "learner_full", lv) for lv in T.LEVELS]
    n = D.alarms({**healthy, "learner_full": lev(0.8, None, 0.6)}, ctl, cfg)
    assert [(x["name"], x["level"]) for x in n] == [("b", "moderate")]


def test_alarm_ack_needs_a_date_words_and_a_reason():
    # broken (review C10): an entry with Maor's words but no date or reason cleared an alarm
    alarm = {"name": "b", "level": "subtle"}
    full = {"name": "b", "level": "subtle", "date": "2026-12-22", "words": "weak, not broken", "reason": "known"}
    assert D._acked(alarm, [full])
    for drop in ("date", "words", "reason"):
        assert not D._acked(alarm, [{k: v for k, v in full.items() if k != drop}]), drop
    assert not D._acked(alarm, [{**full, "level": "blatant"}])


def test_success_rule_needs_every_cell():
    # broken (review C7): two levels with lower bounds above 0 and the third missing read "established"
    with pytest.raises(ValueError, match="three"):
        D.better_than({"blatant": iv(0.05, 0.01, 0.09), "moderate": iv(0.04, 0.005, 0.08)})
    with pytest.raises(ValueError):
        D.claim_outcome({})
    with pytest.raises(ValueError):
        D.better_than({"src": iv(0.05, 0.01, 0.09), "dst": iv(0.05, 0.01, 0.09)}, levels_needed=3)


def test_freeze_refusals_come_before_any_fit(world, monkeypatch):
    # broken (review C4): run_learner's freeze phase paid for every fit before write_freeze refused
    from citecurv.eval.learner import train as TR

    rehearse(world)
    set_stage_t(world["repo"], "deferred")
    (world["out"] / "alarm.json").write_text(json.dumps([{"name": "a", "level": "blatant"}]), encoding="utf-8")
    monkeypatch.setattr(TR, "fit", lambda *a, **k: pytest.fail("a fit ran before the refusal"))
    with pytest.raises(ValueError, match="alarm"):
        D.freeze_refusals(world["out"], world["repo"])
    (world["out"] / "alarm.json").unlink()
    D.freeze_refusals(world["out"], world["repo"])  # nothing to refuse
    (world["out"] / "opened.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="opened"):
        D.freeze_refusals(world["out"], world["repo"])


def test_seed_refit_needs_the_frozen_streams(frozen):
    # broken (review C9): a seed refit on fewer learning streams than the freeze fitted silently
    spec = seed_world(frozen)
    r_drop = sorted(spec["tables"])[0]
    for k in ("tables", "truth", "cartels"):
        spec[k] = {r: p for r, p in spec[k].items() if r != r_drop}
    inputs = D.fit_inputs({**spec, "phase": "fit_seed"})
    with pytest.raises(ValueError, match="streams"):
        D.fit_seed(inputs, inputs["config"], frozen["out"], frozen["repo"], k=1, component_tol=1e-9)


def test_seed_freeze_check_reads_its_freeze_and_tables(frozen):
    # broken (review C9): check_seed_freeze passed after the freeze it was made under was replaced, or after a seed-k
    # learning table changed
    spec = seed_world(frozen)
    inputs = D.fit_inputs({**spec, "phase": "fit_seed"})
    D.fit_seed(inputs, inputs["config"], frozen["out"], frozen["repo"], k=1, component_tol=1e-9)
    assert D.check_seed_freeze(frozen["out"], 1)["status"] == "PASS"
    t = Path(spec["tables"][sorted(spec["tables"])[0]])
    t.write_bytes(t.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="table"):
        D.check_seed_freeze(frozen["out"], 1)
    t.write_bytes(t.read_bytes()[:-1])
    fr = frozen["out"] / "freeze.json"
    fr.write_text(fr.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="freeze"):
        D.check_seed_freeze(frozen["out"], 1)


def test_loso_frames_hold_no_row_of_the_left_out_stream(world, monkeypatch):
    # broken (review T3): "no row of the left-out stream" was read from the streams list fit_all writes itself
    from citecurv.eval.learner import train as TR

    seen = []
    real = TR.training_frame

    def spy(tables, *a, **k):
        seen.append(sorted(tables))
        return real(tables, *a, **k)

    monkeypatch.setattr(TR, "training_frame", spy)
    inputs = D.fit_inputs({**world["spec"], "phase": "freeze"})
    D.fit_all(inputs, inputs["config"], world["out"], nthread=1)
    streams = sorted(inputs["tables"])
    loso = seen[len(D.ROWS) * len(D.FOLDS):]
    assert len(loso) == len(D.FOLDS) * len(streams)
    assert all(len(x) == len(streams) - 1 for x in loso)
    assert {r for r in streams for x in loso if r not in x} == set(streams)
