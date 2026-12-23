"""Records and run phases of the combined learner (plan 2026-12-15 idea 1, Task 6; rulings R14, R23, R27, R32 to R35).

Fixture: the frozen learner of tests/test_learner_decide.py (three hand-made learning realisations, a fake repo with
copies of the pinned files and of the record code), and hand-made test realisations: shared natural rows (validation
and test rows, retraction labels with via_src) plus planted rows of age_matched/{blatant, moderate, subtle} and
plain/blatant, a `full` run folder and every stored method of comparison A as a cell or a frame. A natural stream
with its own `full`, `full_learned` and `no_curvature` cells, xgboost and dst_age frames and a batch map serves the
real-case track. Its title files hold three retraction notices about the cited work (NOTICES: citing p40 about q10,
citing p51 about q21, citing p8 about q8 and q23, which share a title), each on one positive and one negative
scored test row; the notice about q10 has its positive outside the unseen-identities view, and the one of p8 also
sits on two validation rows, one of them cold (VAL_NOTICES).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citecurv.eval.learner import decide as D
from citecurv.eval.learner import features as F
from citecurv.eval.learner import report as REP
from citecurv.eval.learner import train as T
from citecurv.eval.learner.records_capped import capped_learner_records
from citecurv.eval.learner.records_real import (learner_real_intervals, positive_cluster_counts, unseen_floor,
                                               unseen_identity_mask)
from citecurv.eval.learner.records_ring import learner_injection_record

from test_learner_decide import REPO, drive, fake_repo, freeze, set_stage_t
from test_learner_train import make_learning

B, C = D.B, D.C
TEST_GROUPS = ("age_matched/blatant", "age_matched/moderate", "age_matched/subtle", "plain/blatant")
N_NAT = 300
CELLS = ("full", "no_curvature", "no_temporal", "full_learned")
FRAMES = {m: "baseline" for m in D.COMPARISON_A if m not in CELLS}
FRAMES.update(dst_age="control", coupling_share="control", cited_ref_count="control", citing_ref_count="control")
N_DRAWS = 20
BATCHES = {"p2": "b1", "p13": "b1", "p24": "b2"}  # citing papers of labelled test rows
# event_id -> label of the scored test rows whose citing work is a notice about the cited work (p40 about q10, p51
# about q21, p8 about q8 and q23)
NOTICES = {100: 1, 280: 0, 111: 1, 291: 0, 188: 1, 248: 0}
VAL_NOTICES = {8: False, 68: True}  # validation rows of the notice of p8: event_id -> cold


def fake_repo_full(root: Path) -> Path:
    fake_repo(root)
    for rels in REP.RECORD_CODE.values():
        for rel in rels:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, root / rel)
    return root


def natural(seed=0):
    rng = np.random.default_rng(seed)
    ids = np.arange(N_NAT, dtype=np.int64)
    n_val = 80
    t = np.r_[rng.integers(B + 1, C + 1, n_val), rng.integers(C + 1, C + 271, N_NAT - n_val)].astype(np.int64)
    ev = pd.DataFrame({"event_id": ids, "src_id": [f"p{i % 60}" for i in ids], "dst_id": [f"q{i % 45}" for i in ids],
                       "t": t, "split": np.where(np.arange(N_NAT) < n_val, "val", "test"),
                       "cold_start": np.arange(N_NAT) % 23 == 22})
    lab = np.zeros(N_NAT, dtype=np.int64)
    lab[[5, 15, 25, 35, 45, 55]] = 1                     # validation positives
    lab[100 + 11 * np.arange(14)] = 1                    # test positives, 14 citing papers
    labels = pd.DataFrame({"event_id": ids, "label": lab, "via_src": lab, "via_dst": 0})
    return ev, labels


def _features(n, rng):
    return rng.standard_normal((n, len(F.FEATURES)))


def _run_frame(ev, rng, signal):
    total = signal + 0.5 * rng.standard_normal(len(ev))
    cold = ev["cold_start"].to_numpy(dtype=bool)
    return pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "src_id": ev["src_id"].to_numpy(),
                         "dst_id": ev["dst_id"].to_numpy(), "t": ev["t"].to_numpy(),
                         "split": ev["split"].to_numpy(), "cold_start": cold,
                         "total": np.where(cold, np.nan, total), "total_cold": np.where(cold, rng.random(len(ev)),
                                                                                        np.nan)})


def write_run(d: Path, frame: pd.DataFrame, method: str, r=0):
    d.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(d / "scores.parquet", index=False)
    (d / "metrics.json").write_text(json.dumps({"kind": "model", "method": method, "seed": 0,
                                                "tags": {"group": "injection", "level": f"inj{r}"}}),
                                    encoding="utf-8")
    return d


def realisation(root: Path, r: int, *, seed=0, groups=TEST_GROUPS, n_cartels=5):
    """One planted test realisation as on Drive: planted/, the feature table with its code record, cells, frames."""
    rng = np.random.default_rng(100 + r + seed)
    nat, _ = natural()
    rows, truth, cart = [], [], []
    eid = 10**6 * (r + 1)
    for gi, g in enumerate(groups):
        for c in range(n_cartels):
            cid = r * 10000 + gi * 100 + c
            donors = [f"m{r}_{gi}_{c}_d{k}" for k in range(3)]
            recips = [f"m{r}_{gi}_{c}_r{k}" for k in range(2)]
            cart += [(w, cid, g, "donor") for w in donors] + [(w, cid, g, "recipient") for w in recips]
            day = int(rng.integers(C + 1, C + 271))
            for d in donors:
                for rc in recips:
                    rows.append((eid, d, rc, day))
                    truth.append((eid, g, cid))
                    eid += 1
    planted = pd.DataFrame(rows, columns=["event_id", "src_id", "dst_id", "t"]).assign(split="test",
                                                                                        cold_start=False)
    ev = pd.concat([nat, planted], ignore_index=True).sort_values(["t", "event_id"], kind="stable")
    ev = ev.reset_index(drop=True)
    is_p = ev["event_id"].isin(planted["event_id"]).to_numpy()
    feats = _features(len(ev), rng)
    feats[is_p, F.FEATURES.index("s_geom")] += 3.0
    table = ev.assign(dst_in_slice=is_p | (ev["dst_id"].str[1:].str.isdigit() & (ev.index % 2 == 0)))
    table = table.assign(**dict(zip(F.FEATURES, feats.T)))[[*F.KEYS, *F.FEATURES]]
    d = root / "eval" / "s45" / f"inj{r}"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(truth, columns=["event_id", "group", "cartel_id"]).to_parquet(d / "truth.parquet")
    pd.DataFrame(cart, columns=["work_id", "cartel_id", "group", "role"]).to_parquet(d / "cartels.parquet")
    tpath = root / "eval" / "learner" / "tables" / f"inj{r}.parquet"
    D.save_table(table, tpath, REPO)
    cells = {}
    for m in CELLS:
        sig = is_p * (2.0 if m == "full" else 1.0)
        cells[m] = write_run(d / "runs" / f"{m}_0", _run_frame(ev, rng, sig), m, r)
    frames = {}
    for m, fam in FRAMES.items():
        p = d / "frames" / f"{m}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"event_id": ev["event_id"], "score": rng.standard_normal(len(ev)) + is_p}).to_parquet(p)
        frames[m] = {"path": str(p), "family": fam, "neutral": None, "sign": 1 if fam == "control" else None}
    return {"r": r, "planted": str(d), "table": str(tpath), "cells": {k: str(v) for k, v in cells.items()},
            "frames": frames}


def write_titles(root: Path, notices=True) -> dict:
    """works.parquet (citing works p*) and cited_joint.parquet (cited works q*) with titles; with notices, p40 is a
    retraction note about q10 (stored renamed "RETRACTED ARTICLE: ...") and p51 one about q21."""
    t = {f"p{i}": f"Citing paper number {i}" for i in range(60)}
    c = {f"q{i}": f"Cited paper number {i}" for i in range(45)}
    if notices:
        t["p40"] = "Retraction Note: Ricci flow on citation graphs"
        c["q10"] = "RETRACTED ARTICLE: Ricci flow on citation graphs"
        t["p51"], c["q21"] = "Retracted: Graph curvature in practice", "Graph curvature in practice"
        t["p8"] = "Retraction Note: Spectral methods for citation graphs"
        c["q8"] = c["q23"] = "Spectral methods for citation graphs"
    d = root / "drive"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"work_id": list(t), "title": list(t.values()), "pub_date": "2020-01-01"}).to_parquet(
        d / "works.parquet")
    pd.DataFrame({"work_id": list(c), "title": list(c.values())}).to_parquet(d / "cited_joint.parquet")
    return {"works": str(d / "works.parquet"), "cited_joint": str(d / "cited_joint.parquet")}


def natural_stream(root: Path):
    rng = np.random.default_rng(7)
    ev, labels = natural()
    feats = _features(len(ev), rng)
    table = ev.assign(dst_in_slice=True).assign(**dict(zip(F.FEATURES, feats.T)))[[*F.KEYS, *F.FEATURES]]
    d = root / "eval" / "matrix" / "real_orcdir" / "runs"
    y = labels["label"].to_numpy()
    cells = {m: str(write_run(d / f"{m}_0", _run_frame(ev, rng, y * 1.0), m)) for m in
             ("full", "full_learned", "no_curvature")}
    frames = {}
    for m, fam in (("xgboost", "baseline"), ("dst_age", "control")):
        p = root / "eval" / "s44" / "real" / f"{m}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"event_id": ev["event_id"], "score": rng.standard_normal(len(ev)) + 0.5 * y}).to_parquet(p)
        frames[m] = {"path": str(p), "family": fam, "neutral": None}
    tpath = root / "eval" / "learner" / "tables" / "natural.parquet"
    D.save_table(table, tpath, REPO)
    batches = dict(BATCHES)
    bpath = root / "eval" / "matrix" / "paper_batch.json"
    bpath.write_text(json.dumps(batches), encoding="utf-8")
    lpath = root / "eval" / "event_labels_test.parquet"
    labels.to_parquet(lpath)
    return {"table": str(tpath), "cells": cells, "frames": frames, "batches": str(bpath), "cutoff_c": C,
            "titles": write_titles(root)}, lpath


def build_world(tmp: Path) -> dict:
    L = make_learning(n_nat=500)
    repo = fake_repo_full(tmp / "repo")
    spec = drive(tmp, L)
    w = {"repo": repo, "spec": spec, "out": spec["out_dir"], "L": L, "tmp": tmp}
    freeze(w)
    (w["out"] / "manifest_K3.json").unlink(missing_ok=True)
    reals = [realisation(tmp, r) for r in (0,)]  # one test realisation keeps the many final runs short
    nat, lpath = natural_stream(tmp)
    slice_p = tmp / "eval" / "slice_works.parquet"
    pd.DataFrame({"work_id": [f"q{i}" for i in range(0, 45, 2)]}).to_parquet(slice_p)
    w["final"] = {"phase": "final", "stage": "first", "out_dir": w["out"], "repo_root": repo, "commit": "test",
                  "labels": str(lpath), "slice_works": str(slice_p),
                  "learning_tables": {r: str(p) for r, p in spec["tables"].items()},
                  "learning_truth": {r: str(p) for r, p in spec["truth"].items()},
                  "realisations": reals, "natural": nat, "n_draws": N_DRAWS, "seed": 0}
    return w


def copy_world(w, new: Path) -> dict:
    shutil.copytree(w["tmp"], new)
    old = str(w["tmp"])

    def mv(v):
        if isinstance(v, dict):
            return {k: mv(x) for k, x in v.items()}
        if isinstance(v, list):
            return [mv(x) for x in v]
        if isinstance(v, (str, Path)) and str(v).startswith(old):
            return type(v)(str(v).replace(old, str(new), 1)) if isinstance(v, str) else new / Path(v).relative_to(old)
        return v

    return {**{k: mv(v) for k, v in w.items() if k != "L"}, "L": w["L"], "tmp": new}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    pytest.importorskip("xgboost")
    return build_world(tmp_path_factory.mktemp("learner_world"))


@pytest.fixture(scope="module")
def final(world, tmp_path_factory):
    """One finished final phase of stage "first", run with train.fit made to raise and train.score watching for
    opened.json (tests test_final_never_fits and test_opened_written_before_first_score)."""
    w = copy_world(world, tmp_path_factory.mktemp("final") / "w")
    seen = {"calls": 0, "opened_at_first": None}
    real_score = T.score

    def watch(*a, **kw):
        if seen["calls"] == 0:
            seen["opened_at_first"] = (w["out"] / "opened.json").exists()
        seen["calls"] += 1
        return real_score(*a, **kw)

    def no_fit(*a, **kw):
        raise AssertionError("the final phase fitted a model")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(T, "fit", no_fit)
        mp.setattr(T, "score", watch)
        recs = REP.run_learner(w["final"])
    (w["out"] / "manifest_K3.json").write_text("{}", encoding="utf-8")
    w["records"], w["seen"] = recs, seen
    w["summary"] = json.loads((w["out"] / "records" / "summary.json").read_text(encoding="utf-8"))
    return w


@pytest.fixture()
def fresh(final, tmp_path):
    return copy_world(final, tmp_path / "w")


def rec_named(w, name, root=None):
    p = (root or w["out"] / "records") / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- guards of the final phase


def test_final_refuses_without_freeze(world, tmp_path):
    w = copy_world(world, tmp_path / "w")
    (w["out"] / "freeze.json").unlink()
    with pytest.raises(ValueError, match="freeze"):
        REP.run_learner(w["final"])
    assert not (w["out"] / "opened.json").exists()


def test_final_refuses_table_of_other_code(world, tmp_path):
    w = copy_world(world, tmp_path / "w")
    rp = D.code_record_path(w["final"]["realisations"][0]["table"])
    rec = json.loads(rp.read_text(encoding="utf-8"))
    rec["src/citecurv/curvature/overlap.py"] = "0" * 64
    rp.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="other code"):
        REP.run_learner(w["final"])
    assert not (w["out"] / "opened.json").exists()


def test_final_never_fits(final):
    assert final["seen"]["calls"] > 0  # the final phase completed with train.fit raising
    assert (final["out"] / "records" / "summary.json").exists()


def test_opened_written_before_first_score(final):
    assert final["seen"]["opened_at_first"] is True
    opened = json.loads((final["out"] / "opened.json").read_text(encoding="utf-8"))
    assert opened["openings"][0]["stage"] == "first"


# ----------------------------------------------------------------------------- ring records


def _marker_frames(x_truth, table, hot_group, hot_fold):
    """Frames per fold: the planted rows of hot_group score 1.0 in hot_fold's frame and 0.0 in every other frame."""
    test = table[(table["split"] == "test") & ~table["cold_start"]]
    hot = set(x_truth.loc[x_truth["group"] == hot_group, "event_id"])
    out = {}
    for fold in D.FOLDS:
        s = np.where(test["event_id"].isin(hot), 1.0 if fold == hot_fold else 0.0, 0.5)
        out[fold] = pd.DataFrame({"event_id": test["event_id"].to_numpy(), "score": s})
    return out


@pytest.mark.parametrize("group,fold", [("age_matched/blatant", "lolo_blatant"), ("age_matched/subtle", "lolo_subtle"),
                                        ("plain/blatant", "all")])
def test_injection_record_groups_come_from_their_fold(world, group, fold):
    x = world["final"]["realisations"][0]
    truth = pd.read_parquet(Path(x["planted"]) / "truth.parquet")
    table = pd.read_parquet(x["table"])
    labels = pd.read_parquet(world["final"]["labels"])
    rec = learner_injection_record("learner_full", _marker_frames(truth, table, group, fold), truth, labels,
                                   run_dir=Path(x["cells"]["full"]), injection_seed=0)
    assert rec["groups"][group]["views"]["all"]["test"]["auroc"] == pytest.approx(1.0)
    assert rec["folds"][group] == fold
    with pytest.raises(ValueError, match="fold"):
        learner_injection_record("learner_full", {"all": rec and _marker_frames(truth, table, group, fold)["all"]},
                                 truth, labels, run_dir=Path(x["cells"]["full"]), injection_seed=0)


def test_group_frames_come_from_their_fold(final):
    deltas = [r for r in final["records"] if r.get("name", "").startswith("delta_main_")]
    assert deltas
    for r in deltas:
        g = r["name"].rsplit("__", 1)[1]
        assert r["fold"] == D.fold_for_group(g), r["name"]
    names = {r["name"] for r in deltas}
    assert "delta_main_learner_full__dst_age__age_matched/blatant" in names
    assert "delta_main_learner_full__text_cosine__plain/blatant" in names
    assert not any(n.endswith("plain/blatant") and "learner_cheap" in n for n in names)  # B, C on age-matched only


def test_contribution_rows_name_their_fold(final):
    c = pd.read_parquet(final["out"] / "records" / "contributions_inj0.parquet")
    truth = pd.read_parquet(Path(final["final"]["realisations"][0]["planted"]) / "truth.parquet")
    for g in TEST_GROUPS:
        ids = truth.loc[truth["group"] == g, "event_id"]
        assert set(c.loc[c["event_id"].isin(ids), "fold"]) == {D.fold_for_group(g)}, g
    nat = c[~c["event_id"].isin(truth["event_id"])]
    assert (nat["fold"] == "all").all()
    parts = c[["bias", "c_tgn", "c_curvature", "c_curvdyn", "c_rate", "c_cheap"]].sum(axis=1)
    np.testing.assert_allclose(parts.to_numpy(), c["margin"].to_numpy(), atol=1e-4)


# ----------------------------------------------------------------------------- real-case track


def _pair_frames(seed=0):
    ev, labels = natural()
    rng = np.random.default_rng(seed)
    y = labels["label"].to_numpy()
    a = _run_frame(ev, rng, 1.5 * y)
    b = _run_frame(ev, rng, 0.5 * y)
    return ev, labels, a, b




def test_real_intervals_flip_with_the_sides():
    ev, labels, a, b = _pair_frames()
    ab = learner_real_intervals([("a", a, "b", b)], labels, ev, BATCHES, n_draws=50)
    ba = learner_real_intervals([("b", b, "a", a)], labels, ev, BATCHES, n_draws=50)
    for x, y in zip(ab, ba):
        assert x["view"] == y["view"]
        assert x["delta"] == pytest.approx(-y["delta"])
        for k in D.REAL_CLUSTERINGS:
            assert x["per_key"][k]["lo"] == pytest.approx(-y["per_key"][k]["hi"])
    assert {r["view"] for r in ab} == {"scored:ap", "scored:auroc"}


def test_real_intervals_take_a_row_mask():
    ev, labels, a, b = _pair_frames()
    keep = pd.Series(True, index=ev["event_id"].to_numpy())
    drop = labels.loc[labels["label"] == 1, "event_id"].to_numpy()[-4:]
    keep[drop] = False
    full = learner_real_intervals([("a", a, "b", b)], labels, ev, BATCHES, n_draws=30)
    masked = learner_real_intervals([("a", a, "b", b)], labels, ev, BATCHES, n_draws=30, row_mask=keep)
    assert masked[1]["view"] == "unseen:auroc"
    assert masked[1]["n_pos"] == full[1]["n_pos"] - 4


def test_real_intervals_accept_model_frames_with_cold_nan():
    ev, labels, a, b = _pair_frames()
    assert a["total"].isna().any()  # cold rows of a stored model run hold NaN
    out = learner_real_intervals([("a", a, "b", b)], labels, ev, BATCHES, n_draws=20)
    assert all(np.isfinite(r["delta"]) for r in out)


def test_batch_map_required():
    ev, labels, a, b = _pair_frames()
    for bad in (None, {}):
        with pytest.raises(ValueError, match="batch"):
            learner_real_intervals([("a", a, "b", b)], labels, ev, bad)
    from citecurv.eval.report_s43 import cluster_keys

    keys = cluster_keys(ev, labels, BATCHES)
    assert not keys["batch"].equals(keys["src"])  # a batch paper maps to its batch, not to itself


def test_unseen_mask_drops_known_works():
    ev = pd.DataFrame({"event_id": [1, 2, 3, 4, 5], "src_id": ["a", "x", "y", "b", "z"],
                       "dst_id": ["c", "c", "d", "e", "f"], "t": [10, 50, 50, 50, 50]})
    labels = pd.DataFrame({"event_id": [1, 2, 3, 4, 5], "label": [1, 1, 1, 0, 0]})
    keep = unseen_identity_mask(ev, labels, 20)
    assert keep.to_dict() == {1: True, 2: False, 3: True, 4: True, 5: True}  # 2 cites c, an endpoint of event 1


def test_unseen_view_below_floor_is_description():
    assert not unseen_floor({"n_pos": 39, "src": 39, "dst": 39, "batch": 39})
    assert not unseen_floor({"n_pos": 60, "src": 3, "dst": 50, "batch": 3})
    assert unseen_floor({"n_pos": 40, "src": 5, "dst": 5, "batch": 5})
    ev, labels, a, b = _pair_frames()
    c = positive_cluster_counts(ev, labels, BATCHES, None)
    assert c["n_pos"] == int(labels["label"].sum()) and c["src"] <= c["n_pos"]


def test_claim_3_judged_on_unseen_view_only(final):
    c3 = final["summary"]["claims"]["claim_3"]
    assert c3["counts_unseen"]["n_pos"] < 40 and c3["unseen_leads"] is False
    assert c3["verdict"]["outcome"] == "not testable" and c3["ap_reading"]["outcome"] == "not testable"
    assert c3["headline_view"] is None and "description" in c3["note"]
    reals = [r for r in final["records"] if r.get("name", "").startswith("real_")]
    views = {r["name"].split("_")[1] for r in reals if r["name"] not in ("real_masked_views", "real_rows")}
    assert views == {"scored", "unseen"}  # both views are still printed


# ----------------------------------------------------------------------------- capped


class _Subset:
    def __init__(self, ids, groups):
        self.event_ids = np.asarray(ids, dtype=np.int64)
        self.event_group = np.asarray(groups, dtype=object)
        self.event_class = (self.event_group != "").astype(np.int8)
        self.weights = np.ones(len(ids))
        self.meta = {"track": "injection", "t_snap": 1, "base_rate_natural": 0.01, "groups": sorted(set(groups) - {""}),
                     "n_nodes": 1, "n_pairs": 1, "max_edge_t": 1, "class_counts": {}, "node_bound": 1,
                     "nodes_by_role": {}}


def _capped_case():
    ids = np.arange(40)
    groups = ["age_matched/blatant"] * 5 + ["plain/blatant"] * 5 + [""] * 30
    sub = _Subset(ids, groups)
    frames = {}
    for fold in D.FOLDS:
        s = np.zeros(40)
        s[:5] = 1.0 if fold == "lolo_blatant" else -1.0   # marker: only lolo_blatant ranks the blatant rows first
        s[5:10] = 1.0 if fold == "all" else -1.0
        frames[fold] = pd.DataFrame({"event_id": ids, "score": s + 0.001 * np.arange(40)})
    return sub, frames


def test_capped_groups_come_from_their_fold():
    sub, frames = _capped_case()
    rec, seen = capped_learner_records(frames, sub, "injection")
    assert rec["groups"]["age_matched/blatant"]["test"]["auroc"] == pytest.approx(1.0)
    assert rec["groups"]["plain/blatant"]["test"]["auroc"] == pytest.approx(1.0)
    assert rec["test"] is None and rec["reweighted"] is None
    assert rec["pooled_auroc"] == pytest.approx(1.0)
    assert seen["method"] == "learner_full_seen" and seen["groups"]["age_matched/blatant"]["test"]["auroc"] < 0.5


def test_capped_requires_every_subset_row():
    sub, frames = _capped_case()
    frames["lolo_blatant"] = frames["lolo_blatant"].iloc[1:]
    with pytest.raises(ValueError, match="no score"):
        capped_learner_records(frames, sub, "injection")


# ----------------------------------------------------------------------------- readings


def test_ap_reading_beside_the_verdict():
    c = {"verdict": {"outcome": "established", "failed": []},
         "ap_reading": {"outcome": "not established", "failed": ["tier1_venue_gini"]}}
    line = REP.claim_line("claim_1", c)
    assert "ESTABLISHED (AP reading: NOT ESTABLISHED)" in line and "neither is picked" in line
    same = {"verdict": {"outcome": "contradicted", "failed": ["x"]}, "ap_reading": {"outcome": "contradicted"}}
    assert "neither" not in REP.claim_line("claim_1", same)


def test_first_summary_holds_every_reading(final):
    s = final["summary"]
    assert set(s["claims"]) == {"claim_1", "claim_2", "claim_3"}
    assert s["claims"]["claim_1"]["comparators"] == list(D.COMPARISON_A)
    assert set(s["shares"]) == {"curvature", "tgn"}
    assert all(s["shares"][b]["case"] in D.SHARE_CASES for b in s["shares"])
    plain = [ln for ln in s["lines"] if not ln.startswith(f"[{REP.MATCHED_LABEL}]")]
    assert len(plain) == 7  # three claims, two shares, the notices left out and the limit of the directions
    assert plain[5].startswith("retraction notices left out") and plain[6] == REP.SIGN_LIMIT
    d = s["diagnostics"]
    assert set(d["loso_range"]) == set(TEST_GROUPS) and d["gain_importance"]
    assert (final["out"] / "records" / "period_drift.csv").exists()


# ----------------------------------------------------------------------------- later stages


def _seed_tables(w, k=1):
    """Seed-k learning tables (s_embed and s_curvdyn moved), fit_seed, and seed-k test tables."""
    L = w["L"]
    tables = {r: L["tables"][r].assign(s_embed=L["tables"][r]["s_embed"] + 0.3) for r in L["tables"]}
    spec = drive(w["tmp"], L, seed_k=k, tables=tables)
    inputs = D.fit_inputs({**spec, "phase": "fit_seed"})
    D.fit_seed(inputs, inputs["config"], w["out"], w["repo"], k=k, component_tol=1e-9)
    reals = []
    for x in w["final"]["realisations"]:
        t = pd.read_parquet(x["table"])
        p = w["out"] / f"seed_{k}" / "tables" / Path(x["table"]).name
        D.save_table(t.assign(s_embed=t["s_embed"] + 0.3), p, REPO)
        reals.append({**x, "table": str(p)})
    nat = dict(w["final"]["natural"])
    t = pd.read_parquet(nat["table"])
    p = w["out"] / f"seed_{k}" / "tables" / "natural.parquet"
    D.save_table(t.assign(s_embed=t["s_embed"] + 0.3), p, REPO)
    nat["table"] = str(p)
    return {**w["final"], "stage": "S", "tgn_seed": k, "realisations": reals, "natural": nat, "component_tol": 1e-9}


def test_seed_stage_needs_first_result(fresh):
    (fresh["out"] / "manifest_K3.json").unlink()
    with pytest.raises(ValueError, match="manifest_K3"):
        REP.run_learner({**fresh["final"], "stage": "S", "tgn_seed": 1})


def test_seed_stage_needs_seed_freeze(fresh):
    with pytest.raises(ValueError, match="freeze_seed_1"):
        REP.run_learner({**fresh["final"], "stage": "S", "tgn_seed": 1})


def test_seed_stage_writes_points_only(fresh):
    spec = _seed_tables(fresh)
    REP.run_learner(spec)
    recs = fresh["out"] / "seed_1" / "records"
    pts = pd.read_csv(recs / "seed_points.csv")
    assert set(pts["seed"]) == {1} and not list(recs.glob("delta_*"))
    assert "learner_full - learner_cheap" in set(pts["comparison"])
    assert "learner_full - full_learned" not in set(pts["comparison"])
    s = json.loads((recs / "summary.json").read_text(encoding="utf-8"))
    assert set(s["stability"]) >= {"claim_1", "claim_2"}


def test_seed_points_hold_real_rows(fresh):
    REP.run_learner(_seed_tables(fresh))
    pts = pd.read_csv(fresh["out"] / "seed_1" / "records" / "seed_points.csv")
    real = pts[pts["group"] == "real/unseen"]
    assert set(real["comparison"]) >= {"learner_full - learner_cheap", "learner_full - full",
                                       "learner_full - no_curvature", "learner_full - xgboost",
                                       "learner_full - dst_age"}


def _stage_u_spec(w):
    fresh_reals = [realisation(w["tmp"], r, seed=5) for r in (3,)]
    return {**w["final"], "stage": "U", "realisations": fresh_reals,
            "pooled_realisations": w["final"]["realisations"]}


def test_stage_u_scores_fresh_and_pooled(fresh):
    before = {p: p.stat().st_mtime_ns for p in (fresh["out"] / "records").iterdir()}
    REP.run_learner(_stage_u_spec(fresh))
    u = fresh["out"] / "u" / "records"
    names = {p.name for p in u.iterdir()}
    assert any(n.startswith("delta_main_") for n in names) and any(n.startswith("delta_pooled_") for n in names)
    pooled = json.loads(next(u.glob("delta_pooled_learner_full__dst_age__*")).read_text(encoding="utf-8"))
    assert pooled["realisations"] == [0, 3]
    s = json.loads((u / "summary.json").read_text(encoding="utf-8"))
    assert set(s["stage_u"]) == {"claim_1", "claim_2"}
    after = {p: p.stat().st_mtime_ns for p in (fresh["out"] / "records").iterdir()}
    assert after == before  # nothing written outside eval/learner/u/ (records of the first test untouched)


def test_later_stages_read_two_claims(fresh):
    REP.run_learner(_stage_u_spec(fresh))
    s = json.loads((fresh["out"] / "u" / "records" / "summary.json").read_text(encoding="utf-8"))
    assert set(s["claims"]) == {"claim_1", "claim_2"}


def _refrozen(world, tmp, status, generator=None):
    """A copy of the unopened world frozen again with stage_t.status (and the generator path) set before K3f, as
    the yaml is pinned; the first result is marked done."""
    w = copy_world(world, tmp)
    set_stage_t(w["repo"], status, generator=generator)
    freeze(w, rehearsed=False, status=status)
    (w["out"] / "manifest_K3.json").write_text("{}", encoding="utf-8")
    return w


def test_stage_t_needs_status(world, tmp_path):
    w = _refrozen(world, tmp_path / "a", "withdrawn")
    with pytest.raises(ValueError, match="withdrawn"):
        REP.run_learner({**w["final"], "stage": "T"})
    gen_rel = "src/citecurv/eval/stage_t_gen.py"
    fresh = _refrozen(world, tmp_path / "b", "deferred", generator=gen_rel)
    spec = {**fresh["final"], "stage": "T"}
    with pytest.raises(ValueError, match="freeze_t"):
        REP.run_learner(spec)  # deferred without its own freeze file: nothing scores a stage T stream
    (fresh["repo"] / gen_rel).write_text("# generator\n", encoding="utf-8")
    (fresh["out"] / "t").mkdir(exist_ok=True)
    (fresh["out"] / "t" / "manifest_T0.json").write_text("{}", encoding="utf-8")
    import yaml

    D.write_stage_t_freeze(fresh["out"], fresh["repo"],
                           yaml.safe_load((fresh["repo"] / "configs/learner.yaml").read_text(encoding="utf-8")))
    REP.run_learner(spec)
    t = fresh["out"] / "t" / "records"
    comps = {json.loads(p.read_text(encoding="utf-8"))["comparison"][1] for p in t.glob("delta_main_*")}
    assert comps == set(D.COMPARISON_T) | {"learner_cheap", "learner_no_curv", "learner_no_curv_core",
                                           "learner_no_tgn", "learner_no_tgn_core"}
    s = json.loads((t / "summary.json").read_text(encoding="utf-8"))
    assert s["label"] == REP.SECOND_TEST_LABEL and set(s["claims"]) == {"claim_1", "claim_2"}
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in t.glob("*.json") if p.name != "summary.json"]
    assert recs and all(r["settings"]["label"] == REP.SECOND_TEST_LABEL for r in recs)  # every one (review C3)
    md = (fresh["out"] / "t" / "report_tables" / "tables.md").read_text(encoding="utf-8")
    assert REP.SECOND_TEST_LABEL in md


def test_final_checks_run_in_every_stage(fresh):
    x = fresh["final"]["realisations"][0]
    rp = D.code_record_path(x["table"])
    rec = json.loads(rp.read_text(encoding="utf-8"))
    rec["src/citecurv/pipeline.py"] = "1" * 64
    rp.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="other code"):
        REP.run_learner(_stage_u_spec(fresh) | {"pooled_realisations": [x]})
    spec = _seed_tables(fresh)
    rp1 = D.code_record_path(spec["realisations"][0]["table"])
    rp1.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="other code"):
        REP.run_learner(spec)


# ----------------------------------------------------------------------------- diagnostics


def test_planted_feature_shift_reports_levels(world):
    L = world["L"]
    reals = world["final"]["realisations"]
    tt = {x["r"]: pd.read_parquet(x["table"]) for x in reals}
    tr = {x["r"]: pd.read_parquet(Path(x["planted"]) / "truth.parquet") for x in reals}
    out = REP.planted_feature_shift({r: F.val_rows(t) for r, t in L["tables"].items()}, L["truth"], tt, tr)
    assert set(out["level"]) == set(T.LEVELS) and set(out["feature"]) == {"burst_z", "s_temp"}
    assert (out["n_learning"] > 0).all() and (out["n_test"] > 0).all()
    assert out["ks"].between(0, 1).all()


def test_period_drift_is_numpy_only(tmp_path):
    code = ("import sys\nimport numpy as np, pandas as pd\n"
            "from citecurv.eval.learner.report import period_drift\n"
            "from citecurv.eval.learner.features import FEATURES\n"
            "rng = np.random.default_rng(0)\n"
            "a = pd.DataFrame(rng.standard_normal((200, len(FEATURES))), columns=FEATURES)\n"
            "b = a + 0.5\n"
            "d = period_drift(a, b)\n"
            "assert len(d) == 17 and (d['ks'] > 0.1).all()\n"
            "bad = [m for m in ('scipy', 'sklearn') if m in sys.modules]\n"
            "print('LOADED', bad)\n")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "LOADED []" in res.stdout


# ----------------------------------------------------------------------------- record reuse


def _made(w, root=None):
    root = root or w["out"] / "records"
    return {p.name: json.loads(p.read_text(encoding="utf-8")).get("made_at") for p in root.glob("*.json")
            if p.name not in ("summary.json", "anchor.json")}


@pytest.fixture()
def ran(world, tmp_path):
    """A copy of the unopened world after its own first final phase (record inputs name this copy's files)."""
    w = copy_world(world, tmp_path / "w")
    REP.run_learner(w["final"])
    return w


def test_records_reused_only_when_inputs_equal(ran):
    fresh = ran
    before = _made(fresh)
    REP.run_learner(fresh["final"])
    assert _made(fresh) == before  # nothing changed: every record reused
    f = fresh["final"]["realisations"][0]["frames"]["dst_age"]["path"]
    df = pd.read_parquet(f)
    df.loc[0, "score"] += 1.0
    df.to_parquet(f)
    REP.run_learner(fresh["final"])
    after = _made(fresh)
    changed = {n for n in before if after[n] != before[n]}
    # the matched reading reads dst_age's age as a matching variable, so its record is remade too
    assert changed and all("dst_age" in n or n == "matched_first.json" for n in changed)
    assert "matched_first.json" in changed


def test_record_remade_after_report_change(ran):
    fresh = ran
    before = _made(fresh)
    p = fresh["repo"] / "src/citecurv/eval/learner/records_ring.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# amended (fault fixed after the opening)\n", encoding="utf-8")
    REP.run_learner(fresh["final"])
    after = _made(fresh)
    ring = {n for n in before if n.startswith(("delta_", "learner_", "contributions_"))}
    assert ring and all(after[n] != before[n] for n in ring)
    assert all(after[n] == before[n] for n in before if n.startswith("real_"))


def test_record_code_is_per_kind(ran):
    fresh = ran
    before = _made(fresh)
    p = fresh["repo"] / "src/citecurv/eval/learner/records_capped.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# amended\n", encoding="utf-8")
    REP.run_learner(fresh["final"])
    assert _made(fresh) == before  # no capped record in this run: nothing remade
    q = fresh["repo"] / "src/citecurv/eval/learner/records_real.py"
    q.write_text(q.read_text(encoding="utf-8") + "\n# amended\n", encoding="utf-8")
    REP.run_learner(fresh["final"])
    after = _made(fresh)
    assert {n for n in before if after[n] != before[n]} == {n for n in before if n.startswith("real_")}


def test_posthoc_records_have_their_own_folder(ran):
    fresh = ran
    (fresh["out"] / "posthoc_ack.json").write_text(json.dumps({"date": "2026-12-23", "words": "yes", "reason": "x"}),
                                                   encoding="utf-8")
    first = _made(fresh)
    freeze(fresh, rehearsed=False, post_hoc=True)
    REP.run_learner(fresh["final"])
    ph = fresh["out"] / "posthoc_1" / "records"
    assert (ph / "summary.json").exists() and _made(fresh, ph)
    s = json.loads((ph / "summary.json").read_text(encoding="utf-8"))
    assert s["freeze"]["post_hoc"] is True
    assert all(json.loads((ph / n).read_text(encoding="utf-8"))["settings"]["post_hoc"] is True for n in _made(fresh, ph))
    assert _made(fresh) == first  # the first freeze's records stay where they are


# ----------------------------------------------------------------------------- final review fixes (Fable 5.2, 2026-12-21)


def test_record_remade_after_a_fix_to_report_py(ran):
    # broken (review C2): report.py builds the sides of every delta and real record, yet a fix there remade nothing
    before = _made(ran)
    p = ran["repo"] / "src/citecurv/eval/learner/report.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# amended (fault fixed after the opening)\n", encoding="utf-8")
    REP.run_learner(ran["final"])
    after = _made(ran)
    assert before and all(after[n] != before[n] for n in before)


def test_seed_final_refuses_a_test_table_beyond_the_tgn(fresh):
    # broken (review L2, ruling R28): a seed-k test table that differs from K3b's outside s_embed and s_curvdyn was
    # scored, so the seed-k points rested on other features
    spec = _seed_tables(fresh)
    x = spec["realisations"][0]
    t = pd.read_parquet(x["table"])
    D.save_table(t.assign(venue_gini=t["venue_gini"] + 0.5), x["table"], REPO)
    with pytest.raises(ValueError, match="seed-1 test table"):
        REP.run_learner(spec)
    assert not (fresh["out"] / "seed_1" / "records" / "summary.json").exists()


def test_seed_stability_reads_every_seed0_comparator(fresh):
    # broken (review C1): full_learned (no seed-k run) was left out before seed 0's outcome was recomputed, so a claim
    # that seed 0 did not establish read "stable"
    p = fresh["out"] / "records" / "summary.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    c1 = s["claims"]["claim_1"]
    c1["auroc_intervals"] = {m: {lv: {"point": 0.05, "lo": 0.01, "hi": 0.09} for lv in T.LEVELS}
                             for m in c1["comparators"]}
    c1["auroc_intervals"]["full_learned"] = {lv: {"point": 0.01, "lo": -0.02, "hi": 0.04} for lv in T.LEVELS}
    c1["verdict"] = D.claim_outcome(c1["auroc_intervals"])
    p.write_text(json.dumps(s), encoding="utf-8")
    REP.run_learner(_seed_tables(fresh))
    st = json.loads((fresh["out"] / "seed_1" / "records" / "summary.json").read_text(encoding="utf-8"))["stability"]
    assert st["claim_1"]["outcome_seed0"] == "not established" and st["claim_1"]["stability"] == "not applicable"


def test_seed_stage_refuses_a_comparator_without_a_point(fresh):
    # broken (review C1, T6): a comparator with no seed-k score gave a NaN point, and NaN never lies below a bound
    spec = _seed_tables(fresh)
    spec["realisations"] = [{**x, "frames": {m: f for m, f in x["frames"].items() if m != "xgboost"}}
                            for x in spec["realisations"]]
    with pytest.raises(ValueError, match="no finite seed-1 point"):
        REP.run_learner(spec)


def test_first_stage_needs_its_gates(world, tmp_path):
    # broken (review C6): without slice_works the verdict view silently became "all"; without the learning tables
    # the NaN-share gate did not run
    w = copy_world(world, tmp_path / "w")
    for drop in ("slice_works", "learning_tables"):
        with pytest.raises(ValueError, match=drop):
            REP.run_learner({k: v for k, v in w["final"].items() if k != drop})
    assert not (w["out"] / "opened.json").exists()


def test_tree_clean_reads_git(tmp_path):
    # shown able to fail (review B2, T4): K3f's clean-tree refusal rests on this
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@example.org", "-c", "user.name=t", *a],
                       check=True, capture_output=True)

    assert REP.tree_clean(tmp_path)[0] is False  # not a git tree
    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "a")
    assert REP.tree_clean(tmp_path)[0] is True
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")  # an untracked file counts
    assert REP.tree_clean(tmp_path)[0] is False


def test_delta_sides_come_from_their_fold(world, tmp_path, monkeypatch):
    # broken (review T1): the learner side of a ring delta read from another fold's model (the circular "all")
    w = copy_world(world, tmp_path / "w")
    truth = pd.concat([pd.read_parquet(Path(x["planted"]) / "truth.parquet") for x in w["final"]["realisations"]])
    group_of = dict(zip(truth["event_id"], truth["group"]))
    real_frame = REP._Final.frame

    def marker(self, row, fold, table, left_out=None):
        f = real_frame(self, row, fold, table, left_out)
        if row != "learner_full" or left_out is not None:
            return f
        hot = f["event_id"].map(group_of).eq(f"age_matched/{fold[5:]}") if fold.startswith("lolo_") else False
        return f.assign(score=np.where(hot, 1.0, 0.0))  # only the fold's own held-out level scores high

    monkeypatch.setattr(REP._Final, "frame", marker)
    REP.run_learner(w["final"])
    s = json.loads((w["out"] / "records" / "summary.json").read_text(encoding="utf-8"))
    for lv in T.LEVELS:
        assert s["claims"]["claim_1"]["auroc_intervals"]["dst_age"][lv]["point"] > 0.1, lv


def test_real_interval_direction_is_left_minus_right():
    # broken (review T2): a swap test cannot tell left - right from right - left
    ev, labels, a, b = _pair_frames()
    recs = learner_real_intervals([("a", a, "b", b)], labels, ev, BATCHES, n_draws=50)
    assert recs and all(r["delta"] > 0 for r in recs)  # a carries 1.5 x the signal, b 0.5 x


# ----------------------------------------------------------------------------- the tables step (review C3)


def test_first_result_writes_its_tables(final):
    d = final["out"] / "report_tables"
    assert (d / "tables.md").exists()
    main = pd.read_csv(d / "injection_main.csv")
    assert {"learner_full", "learner_cheap", "learner_rings_only"} <= set(main["method"])
    real_only = main["method"].str.startswith("learner_real_only")
    assert set(main.loc[main["method"].str.startswith("learner_") & ~real_only, "training"]) == {REP.TRAINED_ON_RINGS}
    assert set(main.loc[real_only, "training"]) == {REP.LEARNER_REAL_ONLY}
    delta = pd.read_csv(d / "injection_delta.csv")
    row = delta[delta["comparison"] == "learner_full - dst_age"]
    assert len(row) and set(row["right side"]) == {REP.NOT_TRAINED_ON_RINGS}
    assert set(delta.loc[delta["comparison"] == "learner_full - learner_cheap", "right side"]) == {REP.TRAINED_ON_RINGS}
    real = pd.read_csv(d / "real_rows.csv")
    assert {"learner_full", "learner_tier2", "xgboost", "full"} <= set(real["method"])
    assert {"main", "unseen"} <= set(real["view"])
    assert {"all", "citing_side", "cited_side", "per_citing_paper", "per_cited_paper"} == set(real["label view"])
    assert {"AUROC", "AP", "P@100", "R@1000"} <= set(real.columns)
    assert set(real.loc[real["method"] == "xgboost", "training"]) == {REP.NOT_TRAINED_ON_RINGS}
    lf = real[(real["method"] == "learner_full") & (real["view"] == "main") & (real["label view"] == "all")]
    assert len(lf) == 1 and 0.0 <= float(lf["AUROC"].iloc[0]) <= 1.0


def test_tables_join_the_stored_methods(fresh):
    stored = fresh["tmp"] / "stored"
    stored.mkdir()
    pd.DataFrame([{"method": "dst_age", "method kind": "control", "cartel group": "age_matched/blatant",
                   "view": "primary", "rows": "scored", "AUROC": "0.600 ± 0.010"},
                  {"method": "full", "method kind": "model", "cartel group": "age_matched/blatant",
                   "view": "primary", "rows": "scored", "AUROC": "0.500 ± 0.010"}]).to_csv(stored / "injection_main.csv",
                                                                                          index=False)
    pd.DataFrame([{"track": "real", "method": "xgboost", "kind": "baseline", "cartel group": "all",
                   "AUROC": 0.6}]).to_csv(stored / "capped.csv", index=False)
    REP.run_learner({**fresh["final"], "stored_tables": str(stored)})
    main = pd.read_csv(fresh["out"] / "report_tables" / "injection_main.csv")
    got = main[main["method"] == "dst_age"]
    assert len(got) == 1 and got["training"].iloc[0] == REP.NOT_TRAINED_ON_RINGS
    assert got["source"].iloc[0] == "stored (results/s44_s45_2026-11)"
    assert {"learner_full", "learner_cheap", "learner_rings_only"} <= set(main["method"])
    capped = pd.read_csv(fresh["out"] / "report_tables" / "capped.csv")
    assert "xgboost" in set(capped["method"])


def test_report_lists_amendments_and_version_warnings(fresh, monkeypatch):
    am = [{"date": "2026-12-30", "commit": "abc1234", "what": "fixed a label in report.py", "why": "typo",
           "word": "Maor, 2026-12-30"}]
    (fresh["out"] / "freeze_amendments.json").write_text(json.dumps(am), encoding="utf-8")
    monkeypatch.setattr(D, "_versions", lambda: {"xgboost": "9.9.9", "numpy": "1", "pandas": "1"})
    REP.run_learner(fresh["final"])
    s = json.loads((fresh["out"] / "records" / "summary.json").read_text(encoding="utf-8"))
    assert s["amendments"] == am
    assert any(ln.startswith("amendment 2026-12-30 (abc1234)") for ln in s["lines"])
    assert any(ln.startswith("WARNING: package versions differ from the freeze") and "xgboost" in ln
               for ln in s["lines"])


def test_first_result_without_amendments_says_none(final):
    s = final["summary"]
    assert s["amendments"] == [] and not any(ln.startswith("WARNING") for ln in s["lines"])


def test_nan_share_gate_fails_on_a_shifted_feature(world):
    # never shown able to fail before (review T4): a feature NaN on every test row and on no learning row
    learn = {int(r): pd.read_parquet(p) for r, p in world["final"]["learning_tables"].items()}
    test = pd.read_parquet(world["final"]["realisations"][0]["table"])
    ok = REP.nan_share_gate(learn, {0: test}, points=100.0)
    assert ok["status"] == "PASS"
    f = F.FEATURES[0]
    learn = {r: t.assign(**{f: 1.0}) for r, t in learn.items()}
    bad = REP.nan_share_gate(learn, {0: test.assign(**{f: np.nan})}, points=5.0)
    assert bad["status"] == "FAIL" and bad["value"]["differs"] == [f]


def test_later_stage_reads_the_first_summary_of_its_own_freeze(tmp_path):
    # review B5: under a post hoc freeze the first result lives under posthoc_<n>/, not under the first freeze's folder
    from types import SimpleNamespace

    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "summary.json").write_text('{"which": "first freeze"}', encoding="utf-8")
    ph = tmp_path / "posthoc_1"
    (ph / "records").mkdir(parents=True)
    (ph / "records" / "summary.json").write_text('{"which": "post hoc"}', encoding="utf-8")
    me = SimpleNamespace(out=tmp_path, base_root=ph)
    assert REP._Final._first_summary(me)["which"] == "post hoc"


# ----------------------------------------------------------------------------- the matched reading (rule v2)


def test_first_summary_holds_the_matched_reading(final):
    m = final["summary"]["matched"]
    assert m["readings"]["label"] == D.MATCHED_FIRST_ONLY and m["readings"]["fresh"]["present"] is False
    raw = m["raw"]["first"]
    assert set(raw["levels"]) == set(T.LEVELS)
    for lv, st in raw["levels"].items():
        assert st["n_planted"] > 0 and st["n_covered"] + sum(st["reasons"].values()) == st["n_planted"]
    # the hand-made streams hold 300 natural rows: every level falls on coverage, and nothing raises
    assert not m["readings"]["first"]["readable"] and "coverage" in m["readings"]["first"]["why"]
    assert set(raw["claims"]["claim_1"]) == set(D.COMPARISON_A) and set(raw["claims"]["claim_2"]) == {"learner_cheap"}
    assert set(raw["shares"]) == {"curvature", "tgn"}
    lines = "\n".join(final["summary"]["lines"])
    assert REP.MATCHED_LABEL in lines and D.MATCHED_FIRST_ONLY in lines
    assert REP.MATCHED_AGE_NOTE in lines and "covered share" in lines and REP.MATCHED_SET_NOTE in lines
    assert rec_named(final, "matched_first")["record_kind"] == "matched"


def test_matched_record_code_is_listed():
    assert "src/citecurv/eval/learner/records_ring.py" in REP.RECORD_CODE["matched"]
    assert "src/citecurv/eval/learner/report.py" in REP.RECORD_CODE["matched"]


def test_stage_u_reads_matched_fresh_and_pooled(fresh):
    REP.run_learner(_stage_u_spec(fresh))
    s = json.loads((fresh["out"] / "u" / "records" / "summary.json").read_text(encoding="utf-8"))
    rd = s["matched"]["readings"]
    assert rd["first"]["present"] and rd["fresh"]["present"] and rd["pooled"]["present"] and "label" not in rd
    assert set(s["matched"]["raw"]) == {"fresh", "pooled"}
    assert any(ln.startswith(f"[{REP.MATCHED_LABEL}] fresh") for ln in s["lines"])
    assert rec_named(fresh, "matched_pooled", fresh["out"] / "u" / "records")["realisations"] == [0, 3]
    assert rec_named(fresh, "matched_fresh", fresh["out"] / "u" / "records")["realisations"] == [3]


def test_matched_wiring_reads_learner_full_minus_the_comparator(fresh, monkeypatch):
    """With loose sets (every natural row a candidate) and learner_full scoring every planted row on top while each
    comparator scores it at the bottom, every comparison reads exactly +1: the sides, their order and the natural and
    planted rows are wired as decide.matched_delta expects."""
    fin = REP._Final(fresh["final"])
    fin._guards()
    fin.reals = [fin._realisation(x) for x in fresh["final"]["realisations"]]
    fin._learner_frames(fin.reals, list(D.ROWS))
    for k, v in (("window_frac", 1.0), ("quad", 2), ("caliper", 100.0)):
        monkeypatch.setitem(D.MATCHED_READING, k, v)

    def side(x, method, fold):
        run = x.full_run()
        planted = run["event_id"].isin(x.truth["event_id"]).to_numpy()
        top = 1e3 if method == "learner_full" else -1e3
        return pd.DataFrame({"event_id": run["event_id"], "total": np.where(planted, top, 0.0)}), []

    monkeypatch.setattr(fin, "_side", side)
    monkeypatch.setattr(fin, "_side_inputs", lambda x, m, f: [])
    raw = fin._matched(fin.reals, "wiring", D.COMPARISON_A)
    points = [c["point"] for iv in (*raw["claims"]["claim_1"].values(), *raw["claims"]["claim_2"].values())
              for c in iv.values()]
    assert len(points) == 3 * (len(D.COMPARISON_A) + 1) and all(p == 1.0 for p in points)
    assert all(st["n_covered"] > 0 for st in raw["levels"].values())


# ----------------------------------------------------------------------------- the matched reading after the review


def _dress(x, seed):
    """Cosine and age frames with real coverage: whole-day ages (ties, negatives), a few NaN cells, rows unshuffled
    for the age frame and shuffled for the cosine frame."""
    rng = np.random.default_rng(seed)
    run = pd.read_parquet(Path(x["cells"]["full"]) / "scores.parquet")
    truth = pd.read_parquet(Path(x["planted"]) / "truth.parquet")
    isp = run["event_id"].isin(truth["event_id"]).to_numpy()
    n = len(run)
    cos = np.where(isp, rng.normal(0.866, 0.008, n), rng.normal(0.87, 0.012, n))
    age = np.round(np.where(isp, rng.gamma(2.0, 650.0, n), rng.gamma(2.0, 700.0, n)) - 60)
    cos[rng.random(n) < 0.01] = np.nan
    age[rng.random(n) < 0.03] = np.nan
    pd.DataFrame({"event_id": run["event_id"], "score": -cos}).sample(frac=1, random_state=1).to_parquet(
        x["frames"]["text_cosine"]["path"])
    pd.DataFrame({"event_id": run["event_id"], "score": -age}).to_parquet(x["frames"]["dst_age"]["path"])
    x["frames"]["text_cosine"].update(family="control", sign=1)       # as C0 stores it: fixed sign, NaN allowed
    return x


def _independent(fin, xs, comps):
    """The rule read by brute force: W = ceil(0.05 N) on finite rows sorted by (age, id); 25 + 25 per side sorted by
    (cosine, id); u over 100 rows, NaN last; learner_full - m pooled; clusters (r, cartel); 1000 draws, seed 0."""
    lab = set(fin.labels.loc[fin.labels["label"] == 1, "event_id"])
    res = {}
    for lv in T.LEVELS:
        fold = f"lolo_{lv}"
        u = {m: [] for m in ["learner_full", *comps]}
        cl, n_pl, why, per_r = [], 0, {}, {}
        for x in xs:
            run = x.full_run()
            cos = -x.frame("text_cosine").set_index("event_id")["score"]
            age = -x.frame("dst_age").set_index("event_id")["score"]
            ok = run[(run["split"] == "test") & ~run["cold_start"].astype(bool)]
            nat = ok[~ok["event_id"].isin(x.truth["event_id"]) & ~ok["event_id"].isin(lab)
                     & ok["dst_id"].astype(str).isin(fin.slice_ids)]
            pool = [(age.get(e, np.nan), e, cos.get(e, np.nan)) for e in nat["event_id"]]
            pool = sorted(p for p in pool if np.isfinite(p[0]) and np.isfinite(p[2]))   # NaN out before sorting
            w = int(np.ceil(0.05 * len(pool)))
            pl = x.truth[(x.truth["group"] == f"age_matched/{lv}") & x.truth["event_id"].isin(ok["event_id"])]
            score = {m: fin._side(x, m, fold)[0].set_index("event_id")["total"] for m in u}
            n_pl += len(pl)
            covered = 0
            for e, cart in zip(pl["event_id"], pl["cartel_id"]):
                c, a = cos.get(e, np.nan), age.get(e, np.nan)
                bad = "no_cosine" if not np.isfinite(c) else ("no_age" if not np.isfinite(a) else None)
                members = []
                if bad is None:
                    sides = (("younger", [p for p in pool if p[0] < a][-w:]), ("older", [p for p in pool if p[0] > a][:w]))
                    for name, side in sides:
                        q = sorted((p[2], p[1]) for p in side)
                        lo, hi = [z for z in q if z[0] < c][-25:], [z for z in q if z[0] >= c][:25]
                        if len(lo) < 25 or lo[0][0] - c < -0.01:
                            bad = f"{name}_below"
                            break
                        if len(hi) < 25 or hi[-1][0] - c > 0.01:
                            bad = f"{name}_above"
                            break
                        members += [z[1] for z in lo + hi]
                if bad:
                    why[bad] = why.get(bad, 0) + 1
                    continue
                covered += 1
                cl.append(f"{x.r}:{cart}")
                for m in u:
                    s = score[m]
                    fin_v = s[np.isfinite(s)]
                    low = float(fin_v.min()) - 1.0 if len(fin_v) else 0.0
                    g = (lambda k, s=s, low=low: float(s.get(k, np.nan)) if np.isfinite(s.get(k, np.nan)) else low)
                    p = g(e)
                    u[m].append(sum((g(k) < p) + 0.5 * (g(k) == p) for k in members) / 100)
            per_r[str(x.r)] = (len(pl), covered)
        full = np.array(u["learner_full"])
        labs, inv = np.unique(np.array(cl), return_inverse=True)
        idx = np.random.default_rng(0).integers(0, len(labs), size=(1000, len(labs)))
        ivs = {}
        for m in comps:
            d = full - np.array(u[m])
            s, k = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
            b = s[idx].sum(1) / k[idx].sum(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            ivs[m] = (d.mean(), lo, hi)
        res[lv] = {"n": n_pl, "cov": len(full), "why": why, "cartels": len(labs), "ivs": ivs, "per_r": per_r}
    return res


def test_matched_end_to_end_against_an_independent_reading(fresh, monkeypatch):
    """Two dressed realisations with real coverage, every comparison, against _independent (review of 171bc06, F2)."""
    monkeypatch.setitem(globals(), "N_NAT", 6000)
    reals = [_dress(realisation(fresh["tmp"], r, seed=3, n_cartels=8), 40 + r) for r in (0, 1)]
    fin = REP._Final({**fresh["final"], "realisations": reals})
    fin._guards()
    fin.reals = [fin._realisation(x) for x in reals]
    fin._learner_frames(fin.reals, list(D.ROWS))
    comps = [*D.COMPARISON_A, "learner_cheap", *REP.SHARE_ROWS["curvature"], *REP.SHARE_ROWS["tgn"]]
    raw = fin._matched(fin.reals, "e2e", D.COMPARISON_A)
    ind = _independent(fin, fin.reals, comps)
    allc = {**raw["claims"]["claim_1"], **raw["claims"]["claim_2"]}
    for b, (up, low) in REP.SHARE_ROWS.items():
        allc[up], allc[low] = raw["shares"][b]["upper"], raw["shares"][b]["lower"]
    for lv, r in ind.items():
        st = raw["levels"][lv]
        assert r["cov"] > 30 and (st["n_planted"], st["n_covered"], st["n_cartels"]) == (r["n"], r["cov"], r["cartels"])
        assert {k: v for k, v in st["reasons"].items() if v} == r["why"]
        for rr, (n, cov) in r["per_r"].items():
            pr = raw["per_realisation"][lv][rr]
            assert (pr["n_planted"], pr["n_covered"]) == (n, cov)
        for m, (p, lo, hi) in r["ivs"].items():
            c = allc[m][lv]
            assert abs(c["point"] - p) < 1e-12 and abs(c["lo"] - lo) < 1e-12 and abs(c["hi"] - hi) < 1e-12, (lv, m)


def test_matched_per_realisation_is_stored_and_printed(final):
    m = final["summary"]["matched"]
    per = m["raw"]["first"]["per_realisation"]
    assert set(per) == set(T.LEVELS) and all(set(v) == {"0"} for v in per.values())
    for lv, by_r in per.items():
        assert by_r["0"]["n_planted"] == m["raw"]["first"]["levels"][lv]["n_planted"]
    lines = "\n".join(final["summary"]["lines"])
    assert "first blatant inj0: covered share" in lines and "lost: no_cosine" in lines
    assert "natural rows used" in lines


def _readable_raw(seed=0):
    def iv(p):
        return {lv: {"point": p, "lo": p - 0.01, "hi": p + 0.01} for lv in T.LEVELS}

    lv_st = {lv: {"n_planted": 100, "n_covered": 90, "coverage": 0.9, "n_cartels": 12, "age_u": 0.5,
                  "reasons": {r: 0 for r in D.MATCHED_REASONS}, "natural_rows_used": 4000,
                  "mix_plus": {"mean_u": 0.5, "se": 0.001}, "mix_minus": {"mean_u": 0.5, "se": 0.001},
                  "gate": [True, None]} for lv in T.LEVELS}
    claims = {"claim_1": {m: iv(0.05) for m in D.COMPARISON_A}, "claim_2": {"learner_cheap": iv(-0.05)}}
    claims["claim_1"]["xgboost"] = iv(-0.05)
    shares = {b: {"upper": iv(0.0), "lower": iv(0.0)} for b in ("curvature", "tgn")}
    return {"levels": lv_st, "claims": claims, "shares": shares,
            "per_realisation": {lv: {"0": lv_st[lv]} for lv in T.LEVELS}}


def test_matched_claim_lines_carry_share_note_and_comparators(final):
    fin = REP._Final.__new__(REP._Final)
    fin.cfg, fin.stage = D._load_yaml(final["repo"] / D.YAML), "U"
    raw = _readable_raw()
    m = {"raw": {"fresh": raw, "pooled": raw},
         "readings": D.matched_reading(raw, raw, raw)}
    m["raw"]["first"] = raw
    lines = fin._matched_lines(m)
    c1 = [ln for ln in lines if " fresh claim_1:" in ln][0]
    assert "CONTRADICTED" in c1 and "contradicted by: xgboost" in c1
    assert "covered share blatant 0.900 (90 of 100)" in c1 and REP.MATCHED_AGE_NOTE in c1
    c2 = [ln for ln in lines if " fresh claim_2:" in ln][0]
    assert "CONTRADICTED" in c2 and "learner_cheap" in c2
    assert any(fin.cfg["share_wording"]["curvature"]["null"] in ln for ln in lines)
    first = [ln for ln in lines if "] first" in ln][0]
    assert "not blind for the stored methods" in first


def test_a_fault_in_the_matched_step_leaves_the_first_summary(world, tmp_path, monkeypatch):
    w = copy_world(world, tmp_path / "w")

    def boom(*a, **k):
        raise ValueError("matched_level: the age reading is not exactly 0.5: code fault")

    monkeypatch.setattr(D, "matched_level", boom)
    with pytest.raises(ValueError, match="code fault"):
        REP.run_learner(w["final"])
    s = json.loads((w["out"] / "records" / "summary.json").read_text(encoding="utf-8"))
    assert set(s["claims"]) == {"claim_1", "claim_2", "claim_3"} and "matched" not in s


# ----------------------------------------------------------------------------- the retraction-notice rule (2026-12-23)


def _scored_natural():
    ev, labels = natural()
    scored = ev[(ev["split"] == "test") & ~ev["cold_start"].to_numpy(dtype=bool)]
    y = labels.set_index("event_id")["label"]
    unseen = unseen_identity_mask(ev, labels, C)
    in_unseen = unseen.reindex(scored["event_id"]).to_numpy(dtype=bool)
    return scored, y, in_unseen


def test_the_planted_notices_sit_where_the_tests_need_them():
    scored, y, in_unseen = _scored_natural()
    ids = scored["event_id"].tolist()
    assert all(i in ids for i in NOTICES) and all(int(y[i]) == v for i, v in NOTICES.items())
    unseen_ids = set(scored["event_id"][in_unseen])
    assert 100 not in unseen_ids and {280, 111, 291, 188, 248} <= unseen_ids
    ev, labels = natural()
    v = ev.set_index("event_id")
    assert all(v.loc[i, "split"] == "val" and bool(v.loc[i, "cold_start"]) == c for i, c in VAL_NOTICES.items())
    assert all(int(y[i]) == 0 for i in VAL_NOTICES)


def test_final_refuses_without_titles(world, tmp_path):
    # broken: the notice rule found missing after opened.json is written
    w = copy_world(world, tmp_path / "w")
    spec = {**w["final"], "natural": {k: v for k, v in w["final"]["natural"].items() if k != "titles"}}
    with pytest.raises(ValueError, match="natural.titles"):
        REP.run_learner(spec)
    assert not (w["out"] / "opened.json").exists()


def test_notice_counts_and_lines_in_the_first_summary(final):
    # broken: a view's count off, or the validation count over every validation row (validation_sign reads only
    # the ones that are not cold: row 8 counts, the cold row 68 does not)
    n = final["summary"]["notices"]
    assert n["main"] == {"rows": 6, "positives": 3} and n["without_flagged"] == {"rows": 6, "positives": 3}
    assert n["unseen"] == {"rows": 5, "positives": 2} and n["validation (directions)"] == {"rows": 1, "positives": 0}
    lines = final["summary"]["lines"]
    assert REP.SIGN_LIMIT in lines
    assert any(ln.startswith("retraction notices left out") and "main 6 rows (3 positives)" in ln
               and "unseen 5 rows (2 positives)" in ln and "validation (directions) 1 rows" in ln for ln in lines)


@pytest.fixture(scope="module")
def without_notices(world, tmp_path_factory):
    """The same final phase on title files that hold no notice."""
    w = copy_world(world, tmp_path_factory.mktemp("no_notices") / "w")
    write_titles(w["tmp"], notices=False)
    REP.run_learner(w["final"])
    w["summary"] = json.loads((w["out"] / "records" / "summary.json").read_text(encoding="utf-8"))
    return w


def _records(w):
    out = {}
    for p in sorted((w["out"] / "records").glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        out[p.name] = rec
    return out


def test_every_real_view_loses_the_notice_rows(final, without_notices):
    # broken: any real-case reading that keeps the notices (main, unseen, without_flagged, both interval sets of
    # comparison D, the cluster counts of the floor, the masked view), or one that drops more than them
    a, b = _records(final), _records(without_notices)
    scored, y, in_unseen = _scored_natural()
    lost = {"main": (6, 3), "unseen": (5, 2), "without_flagged": (6, 3)}
    rows_a = {(r["method"], r["view"], r["label view"]): r for r in a["real_rows.json"]["rows"]}
    rows_b = {(r["method"], r["view"], r["label view"]): r for r in b["real_rows.json"]["rows"]}
    assert set(rows_a) == set(rows_b) and {k[1] for k in rows_a} == set(lost)
    for k, ra in rows_a.items():
        if k[2] != "all":
            continue
        rb = rows_b[k]
        assert (rb["n"] - ra["n"], rb["n_pos"] - ra["n_pos"]) == lost[k[1]], k
    # the view without notices is the main view of the other run minus the four rows, nothing more
    full_main = rows_b[("full", "main", "all")]
    assert full_main["n"] == len(scored) and full_main["n_pos"] == int(y.reindex(scored["event_id"]).sum())
    n_iv = 0
    for name, ra in a.items():
        if not name.startswith("real_scored_") and not name.startswith("real_unseen_"):
            continue
        view = "main" if name.startswith("real_scored_") else "unseen"
        for ia, ib in zip(ra["intervals"], b[name]["intervals"]):
            assert ia["view"] == ib["view"]
            assert (ib["n_rows"] - ia["n_rows"], ib["n_pos"] - ia["n_pos"]) == lost[view], (name, ia["view"])
            n_iv += 1
    assert n_iv == 2 * 2 * len(D.COMPARISON_D)
    ca, cb = final["summary"]["claims"]["claim_3"], without_notices["summary"]["claims"]["claim_3"]
    assert cb["counts_main"]["n_pos"] - ca["counts_main"]["n_pos"] == 3
    assert cb["counts_unseen"]["n_pos"] - ca["counts_unseen"]["n_pos"] == 2
    mv_a = {(r["method"], r.get("seed")): r for r in a["real_masked_views.json"]["records"]}
    mv_b = {(r["method"], r.get("seed")): r for r in b["real_masked_views.json"]["records"]}
    assert mv_a and set(mv_a) == set(mv_b)
    for k, ra in mv_a.items():
        ta, tb = ra["test"], mv_b[k]["test"]
        assert (tb["n"] - ta["n"], tb["n_pos"] - ta["n_pos"]) == lost["without_flagged"], k


def test_ring_readings_are_byte_equal_with_and_without_notices(final, without_notices):
    # broken: the notice rule reaching a ring reading (claims 1 and 2, the matched reading) or a fit
    a, b = _records(final), _records(without_notices)
    ring = [n for n, r in a.items() if r.get("record_kind") in ("ring", "matched")]
    assert len(ring) > 10 and set(ring) == {n for n, r in b.items() if r.get("record_kind") in ("ring", "matched")}
    def same_form(rec, w):  # without its time stamp, and with the world's own folder named alike in both runs
        rec = {k: v for k, v in rec.items() if k != "made_at"}
        return json.dumps(rec, sort_keys=True).replace(json.dumps(str(w["tmp"]))[1:-1], "<world>")

    for n in ring:
        assert same_form(a[n], final) == same_form(b[n], without_notices), n
    sa, sb = final["summary"], without_notices["summary"]
    for k in ("claim_1", "claim_2"):
        assert json.dumps(sa["claims"][k], sort_keys=True) == json.dumps(sb["claims"][k], sort_keys=True)
    assert json.dumps(sa["matched"], sort_keys=True) == json.dumps(sb["matched"], sort_keys=True)
    assert json.dumps(sa["shares"], sort_keys=True) == json.dumps(sb["shares"], sort_keys=True)
    for p in sorted((final["out"] / "records").glob("contributions_*.parquet")):
        assert p.read_bytes() == (without_notices["out"] / "records" / p.name).read_bytes()
    # and the real readings do differ: the comparison above can fail
    assert a["real_rows.json"]["rows"] != b["real_rows.json"]["rows"]


def test_seed_points_leave_the_notices(fresh, monkeypatch):
    # broken: stage S's real points read the unseen view with the notices in
    from citecurv.eval import metrics as M

    seen = []
    real = M.ranking_metrics

    def watch(score, y, *a, **kw):
        seen.append((len(y), int(np.sum(y))))
        return real(score, y, *a, **kw)

    scored, y, in_unseen = _scored_natural()
    sc = scored[in_unseen]
    kept = sc[~sc["event_id"].isin(NOTICES)]
    want = (len(kept), int(y.reindex(kept["event_id"]).sum()))
    monkeypatch.setattr(M, "ranking_metrics", watch)
    spec = _seed_tables(fresh)
    REP.run_learner(spec)
    s1 = json.loads((fresh["out"] / "seed_1" / "records" / "summary.json").read_text(encoding="utf-8"))
    assert s1["notices"]["unseen"] == {"rows": 5, "positives": 2}
    assert s1["notices"]["validation (directions)"] == {"rows": 1, "positives": 0}
    assert any(ln.startswith("retraction notices left out") for ln in s1["lines"]) and REP.SIGN_LIMIT in s1["lines"]
    real_calls = [c for c in seen if c[0] in (want[0], len(sc))]
    assert real_calls and all(c == want for c in real_calls), (want, real_calls)




def _capped_real_dir(root: Path) -> Path:
    """A capped real-track subset of every scored natural test row, saved as run_s44.save_capped writes it."""
    from citecurv.eval.baselines.run_s44 import CappedSubset, save_capped

    scored, y, _ = _scored_natural()
    ids = scored["event_id"].to_numpy(dtype=np.int64)
    cls = y.reindex(ids).to_numpy().astype(np.int8)
    nodes = np.array(sorted(set(scored["src_id"]) | set(scored["dst_id"])), dtype=object)
    sub = CappedSubset(node_ids=nodes, edge_index=np.zeros((2, 0), dtype=np.int64), event_ids=ids,
                       reserve_ids=np.array([], dtype=object),
                       masks={k: np.zeros(len(nodes), dtype=bool) for k in ("train", "val", "test")},
                       meta={"track": "real", "t_snap": int(C), "base_rate_natural": 0.01, "groups": ["real"],
                             "n_nodes": len(nodes), "n_pairs": 0, "max_edge_t": int(C), "class_counts": {},
                             "node_bound": len(nodes), "nodes_by_role": {}},
                       event_class=cls, event_group=np.where(cls == 1, "real", "").astype(object),
                       weights=np.ones(len(ids)), reserve_labelled=np.zeros(0, dtype=bool))
    d = root / "eval" / "s44" / "capped_real"
    save_capped(sub, d)
    return d


def test_capped_real_record_keeps_the_notices_and_counts_them(fresh):
    # broken: the real capped row filtered (it must stand on the stored rows of the methods beside it), its notice
    # count taken from the stored record (a later fix of the rule would leave the old count), or no count printed
    d = _capped_real_dir(fresh["tmp"])
    spec = {**fresh["final"], "capped": [{"track": "real", "dir": str(d)}]}
    REP.run_learner(spec)
    rec = rec_named(fresh, "capped_real")
    scored, _, _ = _scored_natural()
    r = rec["records"][0]
    assert r["n_rows"] == len(scored) and "notices_left" not in r
    assert "notices" not in rec["settings"] and not any(k.endswith("works.parquet") for k in rec["inputs"])
    s = json.loads((fresh["out"] / "records" / "summary.json").read_text(encoding="utf-8"))
    assert s["notices_capped_real"] == {"rows": 6, "positives": 3} and "capped_real" not in s["notices"]
    assert REP.CAPPED_KEPT.format(n=6) in s["lines"]
    # the same stored record, titles without notices: the record is reused and the count follows the titles
    write_titles(fresh["tmp"], notices=False)
    REP.run_learner(spec)
    again = rec_named(fresh, "capped_real")
    s2 = json.loads((fresh["out"] / "records" / "summary.json").read_text(encoding="utf-8"))
    assert again["made_at"] == rec["made_at"] and s2["notices_capped_real"] == {"rows": 0, "positives": 0}
    assert REP.CAPPED_KEPT.format(n=0) in s2["lines"]
