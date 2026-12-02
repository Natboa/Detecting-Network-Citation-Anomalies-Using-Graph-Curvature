"""CurvGAD input, masks, records and the sealed notebook (citecurv.eval.baselines.curvgad_io, notebooks/55_curvgad.ipynb;
plan 2026-11-29 S4.4/S4.5, Task 9; ledger rows G20, G23, G26; curvgad_notes.md sections 2 to 6).

Every test says in a comment what a broken implementation would do. CurvGAD itself never runs here (no torch or dgl
on the laptop); the driver file is checked as source and runs for the first time in Colab step D2.

Fixture: a synthetic stream shaped like the full run (papers of 2015 to 2023, cutoff 2023-03-30). Test rows are
t > CUTOFF; val rows the 120 days before it. "Retracted" papers are chosen by hand: training-period papers (the
reserve's labelled pool) and, on the real track, some test-period citing papers whose rows are the positives.
"""

import ast
import hashlib
import dataclasses
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citecurv.data.cited import prior_citation_counts
from citecurv.data.synthetic import generate_citation_stream
from citecurv.eval.baselines import curvgad_io as CI
from citecurv.eval.baselines import pygod_tier as pg
from citecurv.eval.baselines import run_s44 as R
from citecurv.eval.inject import OBVIOUSNESS, inject_cartel
from citecurv.eval.metrics import ranking_metrics

CUTOFF = int((pd.Timestamp("2023-03-30") - pd.Timestamp("1970-01-01")).days)
COLS = ["event_id", "src_id", "dst_id", "t"]
CAP = dict(max_nodes=10_000, pos_cap=40, neg_ratio=4, nbr_quota=3, reserve=25, seed=0)
NB = Path(__file__).resolve().parents[1] / "notebooks" / "55_curvgad.ipynb"


def _split(ev, cutoff=CUTOFF, val_days=120):
    t = ev["t"].to_numpy()
    part = np.where(t > cutoff, "test", np.where(t > cutoff - val_days, "val", "train"))
    return pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "split": part})


def _scored(ev, cutoff=CUTOFF):
    ok = (ev["t"].to_numpy() > cutoff) & (prior_citation_counts(ev) >= 3)
    return ev["event_id"].to_numpy()[ok]


def _eligible(ev, split):
    sp = split.set_index("event_id")["split"].reindex(ev["event_id"]).to_numpy()
    tr, vt = ev[sp == "train"], ev[sp != "train"]
    train_nodes = set(tr["src_id"].astype(str)) | set(tr["dst_id"].astype(str))
    vt_nodes = set(vt["src_id"].astype(str)) | set(vt["dst_id"].astype(str))
    return sorted(train_nodes - vt_nodes), vt_nodes


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def stream():
    s = generate_citation_stream(n_works=6000, n_fields=3, years=(2015, 2023), refs_mean=8, emb_dim=8, seed=11)
    return s["works"], s["events"][COLS].reset_index(drop=True), s["embeddings"]


@pytest.fixture(scope="module")
def real(stream):
    """Real track: cutoff snapshot; positives are the scored rows touching a retracted paper."""
    works, ev, emb = stream
    split = _split(ev)
    scored = _scored(ev)
    elig, vt_nodes = _eligible(ev, split)
    rows = ev.set_index("event_id").loc[scored]
    test_src = np.sort(rows["src_id"].astype(str).unique())
    late = set(np.random.default_rng(0).choice(test_src, size=15, replace=False))
    retracted = set(elig[:30]) | late
    touch = rows["src_id"].astype(str).isin(retracted) | rows["dst_id"].astype(str).isin(retracted)
    pos = rows.index[touch.to_numpy()].to_numpy()
    sub = R.capped_subset(ev, {"real": pos}, scored, split, t_snap=CUTOFF, labelled_train=retracted, track="real",
                          **CAP)
    assert sub.meta["reserve"]["status"] == "ok" and sub.meta["reserve"]["n_labelled"] == 25
    return {"ev": ev, "split": split, "scored": scored, "pos": pos, "sub": sub, "labels": retracted, "emb": emb,
            "elig": elig, "late": late, "vt_nodes": vt_nodes}


@pytest.fixture(scope="module")
def inj(stream):
    """Injection track inj0: one blatant plain cartel after the cutoff, end-of-test snapshot."""
    works, ev0, emb = stream
    ob = {k: v for k, v in OBVIOUSNESS["blatant"].items() if k != "window_days"}
    res = inject_cartel(ev0, works, 1, t_min=CUTOFF + 1, window_days=120, seed=0, **ob)
    ev = res.events[COLS].reset_index(drop=True)
    truth = set(res.truth_event_ids.tolist())
    members = set(res.cartels["work_id"].astype(str))
    split = _split(ev)
    scored = _scored(ev)
    elig, _ = _eligible(ev, split)
    retracted = set(elig[:30])  # natural retracted papers of the training period
    pos = np.array([e for e in scored if e in truth], dtype=np.int64)
    assert len(pos) >= 10
    t_end = R.snapshot_time("inj0", CUTOFF, ev)
    sub = R.capped_subset(ev, {"plain/blatant": pos}, scored, split, t_snap=t_end, labelled_train=retracted,
                          track="inj0", **CAP)
    assert sub.meta["reserve"]["status"] == "ok"
    return {"ev": ev, "truth": truth, "members": members, "pos": pos, "sub": sub, "labels": retracted, "emb": emb,
            "t_end": t_end}


# ----------------------------------------------------------------------------- the input and its masks


def test_masks_follow_g26(real, tmp_path):
    # broken: masks rebuilt by the older notes-4.3 rule (every snapshot node that is no val or test endpoint in the
    # train mask), labels that are not exactly the paper-level set, a test-mask node also in train or val on the
    # real track, a mutated subset whose masks are not the reserve split accepted silently, or features taken in
    # another node order
    sub, labels = real["sub"], real["labels"]
    out = CI.curvgad_input(sub, real["emb"], labels, tmp_path / "in.npz")
    assert out["status"] == "ok" and Path(out["path"]).exists()
    z = _load(tmp_path / "in.npz")
    ids = z["node_ids"].astype(str)
    assert np.array_equal(ids, sub.node_ids.astype(str))
    for k in ("train", "val", "test"):
        assert z[k].dtype == bool and np.array_equal(z[k], sub.masks[k]), k
    is_res = np.isin(ids, sub.reserve_ids.astype(str))
    assert np.array_equal(z["train"] | z["val"], is_res) and not (z["train"] & z["val"]).any()
    assert np.array_equal(z["test"], ~is_res)  # real track: no overlap
    assert np.array_equal(z["label"], np.isin(ids, list(labels)).astype(np.int64))
    assert out["counts"]["train"] == {"n": 40, "pos": 20, "neg": 20}
    assert out["counts"]["val"] == {"n": 10, "pos": 5, "neg": 5}
    assert out["counts"]["test"]["pos"] >= 1 and out["counts"]["test"]["neg"] >= 1
    assert out["counts"] == CI.input_summary(tmp_path / "in.npz")["counts"]
    # G23: a train or val paper is an endpoint of no val or test event
    assert not set(ids[z["train"] | z["val"]]) & real["vt_nodes"]
    x, n_missing = R.node_feature_matrix(real["emb"], sub.node_ids)
    assert np.array_equal(z["x"], x) and out["n_zero_feature_rows"] == n_missing
    # masks that are not the subset's reserve split raise (a quota neighbour put into the train mask)
    nbr = np.flatnonzero(~is_res)[-1]
    bad = dict(sub.masks)
    bad["train"] = sub.masks["train"].copy()
    bad["train"][nbr] = True
    with pytest.raises(ValueError, match="G26"):
        CI.curvgad_input(dataclasses.replace(sub, masks=bad), real["emb"], labels, tmp_path / "bad.npz")
    assert not (tmp_path / "bad.npz").exists()
    # the reserve must agree with the label set it was drawn with
    with pytest.raises(ValueError, match="labelled reserve"):
        CI.curvgad_input(sub, real["emb"], labels - set(sub.reserve_ids[sub.reserve_labelled][:1]),
                         tmp_path / "bad2.npz")


def test_input_holds_the_subset_edges_not_the_induced_snapshot(inj, tmp_path):
    # broken: the edges come from pygod_tier.snapshot_graph on the subset's nodes, which induces every snapshot edge
    # between them and hands CurvGAD the planted edges among the sampled members (Design notes, "Capped subgraph
    # edges"); or a subset with an edge after t_snap is written
    sub = inj["sub"]
    CI.curvgad_input(sub, inj["emb"], inj["labels"], tmp_path / "in.npz", members=inj["members"])
    z = _load(tmp_path / "in.npz")
    assert np.array_equal(z["edge_index"], sub.edge_index)
    induced, _, _ = pg.snapshot_edges(inj["ev"], inj["t_end"], sub.node_ids, undirected=True)
    assert induced.shape[1] > z["edge_index"].shape[1]
    ids = sub.node_ids.astype(str)
    planted = {tuple(sorted(p)) for p in
               inj["ev"][inj["ev"]["event_id"].isin(inj["truth"])][["src_id", "dst_id"]].astype(str).to_numpy()}
    as_pairs = lambda ei: {tuple(sorted((ids[a], ids[b]))) for a, b in ei.T}  # noqa: E731
    assert len(as_pairs(induced) & planted) > len(as_pairs(z["edge_index"]) & planted)
    late = dataclasses.replace(sub, meta={**sub.meta, "max_edge_t": sub.meta["t_snap"] + 1})
    with pytest.raises(ValueError, match="t_snap"):
        CI.curvgad_input(late, inj["emb"], inj["labels"], tmp_path / "late.npz", members=inj["members"])


def _drop_from_reserve(sub, ids_to_drop):
    """The subset with some reserve papers moved out of the reserve (they stay nodes, now in the test mask)."""
    drop = set(map(str, ids_to_drop))
    keep = ~np.isin(sub.reserve_ids.astype(str), list(drop))
    at = np.isin(sub.node_ids.astype(str), list(drop))
    masks = {k: v.copy() for k, v in sub.masks.items()}
    masks["train"][at] = False
    masks["val"][at] = False
    masks["test"][at] = True
    return dataclasses.replace(sub, reserve_ids=sub.reserve_ids[keep], reserve_labelled=sub.reserve_labelled[keep],
                               masks=masks)


def test_every_mask_has_both_classes_or_not_run(real, tmp_path):
    # broken: only "some positive" is checked (19 train positives pass), a single-class val or test mask passes,
    # the subset's own "not run" reserve is ignored, or the npz is written although CurvGAD is not run
    sub, labels, emb = real["sub"], real["labels"], real["emb"]
    ok = CI.curvgad_input(sub, emb, labels, tmp_path / "ok.npz")
    assert ok["status"] == "ok" and all(c["pos"] and c["neg"] for c in ok["counts"].values())
    assert ok["counts"]["train"]["pos"] == CI.MIN_TRAIN_POS

    lab_res = sub.reserve_ids[sub.reserve_labelled].astype(str)
    in_mask = lambda m: set(sub.node_ids.astype(str)[sub.masks[m]])  # noqa: E731
    one_train = [p for p in lab_res if p in in_mask("train")][:1]
    cases = {
        # labels on the reserve only: no test-mask node is a positive
        "test": (sub, set(lab_res)),
        # one labelled train paper leaves the reserve: 19 train positives
        "train": (_drop_from_reserve(sub, one_train), labels),
        # every labelled val paper leaves the reserve: the val mask holds negatives only
        "val": (_drop_from_reserve(sub, [p for p in lab_res if p in in_mask("val")]), labels),
    }
    for name, (s, lab) in cases.items():
        path = tmp_path / f"{name}.npz"
        r = CI.curvgad_input(s, emb, lab, path)
        assert r["status"] == "not run" and name in r["reason"], (name, r)
        assert set(r) >= {"status", "reason", "counts"}
        assert not path.exists(), name
    assert CI.curvgad_input(cases["train"][0], emb, labels, tmp_path / "t.npz")["counts"]["train"]["pos"] == 19

    # a subset whose labelled reserve fell under 25 ("not run" in capped_subset) is not run either
    few = R.capped_subset(real["ev"], {"real": real["pos"]}, real["scored"], real["split"], t_snap=CUTOFF,
                          labelled_train=set(real["elig"][:24]) | real["late"], track="real", **CAP)
    r = CI.curvgad_input(few, emb, set(real["elig"][:24]) | real["late"], tmp_path / "few.npz")
    assert r["status"] == "not run" and "capped subset" in r["reason"] and not (tmp_path / "few.npz").exists()
    # the rule itself, at its boundary
    base = {"train": {"n": 40, "pos": 20, "neg": 20}, "val": {"n": 10, "pos": 5, "neg": 5},
            "test": {"n": 99, "pos": 3, "neg": 96}}
    assert CI.mask_verdict(base) == []
    assert CI.mask_verdict({**base, "train": {"n": 39, "pos": 19, "neg": 20}})
    assert CI.mask_verdict({**base, "train": {"n": 20, "pos": 20, "neg": 0}})
    assert CI.mask_verdict({**base, "val": {"n": 5, "pos": 5, "neg": 0}})


def test_injection_track_never_labels_planted_members(inj, tmp_path):
    # broken: labels taken from the planted truth or from the sampled rows' class (members would be positives), a
    # label set holding a member passes silently, an injection subset is written without checking members at all,
    # or a member lands in the train or val mask
    sub, members, labels, emb = inj["sub"], inj["members"], inj["labels"], inj["emb"]
    out = CI.curvgad_input(sub, emb, labels, tmp_path / "in.npz", members=members)
    assert out["status"] == "ok" and out["n_members_in_subset"] >= 2
    z = _load(tmp_path / "in.npz")
    ids = z["node_ids"].astype(str)
    is_mem = np.isin(ids, list(members))
    assert is_mem.sum() == out["n_members_in_subset"]
    assert (z["label"][is_mem] == 0).all()
    assert not (z["train"] | z["val"])[is_mem].any() and z["test"][is_mem].all()
    # G26: on the injection track the labelled reserve is also in the test mask, so the test mask has both classes
    lab_res = np.isin(ids, sub.reserve_ids[sub.reserve_labelled].astype(str))
    assert z["test"][lab_res].all() and out["counts"]["test"]["pos"] >= lab_res.sum()
    # the rows' classes, groups and weights never reach the input
    flipped = dataclasses.replace(sub, event_class=(1 - sub.event_class).astype(np.int8),
                                  event_group=np.full(len(sub.event_ids), "x", dtype=object),
                                  weights=np.ones(len(sub.event_ids)))
    CI.curvgad_input(flipped, emb, labels, tmp_path / "flipped.npz", members=members)
    z2 = _load(tmp_path / "flipped.npz")
    assert set(z) == set(z2) and all(np.array_equal(z[k], z2[k]) for k in z)
    # a member in the reserve (a member without a planted event can pass its eligibility rule) would be a training
    # node: not run, nothing written
    m = next(i for i, x in enumerate(ids) if x in members and not lab_res[i])
    moved = {k: v.copy() for k, v in sub.masks.items()}
    moved["train"][m], moved["test"][m] = True, False
    in_res = dataclasses.replace(sub, masks=moved, reserve_ids=np.r_[sub.reserve_ids, [ids[m]]].astype(object),
                                 reserve_labelled=np.r_[sub.reserve_labelled, [False]])
    r = CI.curvgad_input(in_res, emb, labels, tmp_path / "inres.npz", members=members)
    assert r["status"] == "not run" and "members are reserve papers" in r["reason"]
    assert not (tmp_path / "inres.npz").exists()
    # a member in the label set raises; so does an injection subset without its members
    with pytest.raises(ValueError, match="member"):
        CI.curvgad_input(sub, emb, labels | {sorted(members)[0]}, tmp_path / "leak.npz", members=members)
    with pytest.raises(ValueError, match="members"):
        CI.curvgad_input(sub, emb, labels, tmp_path / "nomembers.npz")
    assert not (tmp_path / "leak.npz").exists() and not (tmp_path / "nomembers.npz").exists()


# ----------------------------------------------------------------------------- the leak check


def test_permuted_input_moves_only_test_only_labels(real, inj, tmp_path):
    # broken: the permutation reaches train or val labels (on the injection track the labelled reserve sits in the
    # test mask too, so permuting "every test-mask label" would change training labels), changes class counts, or
    # changes another array
    for name, d, kw in (("real", real, {}), ("inj", inj, {"members": inj["members"]})):
        src = tmp_path / f"{name}.npz"
        CI.curvgad_input(d["sub"], d["emb"], d["labels"], src, **kw)
        info = CI.permuted_input(src, tmp_path / f"{name}_perm.npz", seed=0)
        a, b = _load(src), _load(tmp_path / f"{name}_perm.npz")
        only = a["test"] & ~a["train"] & ~a["val"]
        assert np.array_equal(a["label"][~only], b["label"][~only]), name
        assert sorted(a["label"][only]) == sorted(b["label"][only]), name
        assert info["n_changed"] == int((a["label"] != b["label"]).sum())
        assert info["n_test_only"] == int(only.sum())
        for k in CI.INPUT_KEYS:
            if k != "label":
                assert np.array_equal(a[k], b[k]), (name, k)
        assert CI.input_summary(src)["counts"] == CI.input_summary(tmp_path / f"{name}_perm.npz")["counts"]
        if name == "real":
            assert info["n_changed"] > 0  # the test-only nodes hold both classes on the real track


def _scores_file(path, ids, score, *, seed=0, input_sha256="a" * 64):
    with open(path, "wb") as f:
        np.savez(f, node_ids=np.asarray(ids).astype(str), score=np.asarray(score, dtype=np.float64),
                 seed=np.int64(seed), input_sha256=np.array(input_sha256), curvgad_commit=np.array(CI.CURVGAD_COMMIT))
    return path


def test_label_check_passes_within_the_repeat_spread(tmp_path):
    # broken: a fixed tolerance instead of the measured repeat spread, a difference measured on a subset of nodes,
    # node lists or inputs that differ between the three runs accepted, or a vacuous permutation not marked
    ids = [f"W{i}" for i in range(50)]
    base = np.linspace(0.1, 0.9, 50)
    b = _scores_file(tmp_path / "b.npz", ids, base)
    r = _scores_file(tmp_path / "r.npz", ids, base + 1e-6)
    near = base.copy()
    near[7] += 1e-6
    far = base.copy()
    far[49] += 2e-6
    info = {"n_changed": 4, "n_test_only": 30, "source_sha256": "a" * 64, "sha256": "p" * 64}
    p_ok = _scores_file(tmp_path / "pok.npz", ids, near, input_sha256="p" * 64)
    p_bad = _scores_file(tmp_path / "pbad.npz", ids, far, input_sha256="p" * 64)
    g = CI.label_check(b, r, p_ok, info)
    assert g["status"] == "PASS" and g["value"]["repeat_spread"] == pytest.approx(1e-6)
    assert not g["value"]["vacuous"]
    assert CI.label_check(b, r, p_bad, info)["status"] == "FAIL"
    same = _scores_file(tmp_path / "same.npz", ids, base)
    assert CI.label_check(b, same, same, {**info, "sha256": "a" * 64})["status"] == "PASS"  # deterministic: spread 0
    tiny = base.copy()
    tiny[0] += 1e-12
    p_tiny = _scores_file(tmp_path / "ptiny.npz", ids, tiny, input_sha256="p" * 64)
    assert CI.label_check(b, same, p_tiny, info)["status"] == "FAIL"  # spread 0: any difference fails
    assert CI.label_check(b, r, p_ok, {**info, "n_changed": 0})["value"]["vacuous"]
    with pytest.raises(ValueError, match="node list"):
        CI.label_check(b, r, _scores_file(tmp_path / "o.npz", ids[::-1], base[::-1]), info)
    with pytest.raises(ValueError, match="permuted"):
        CI.label_check(b, r, p_ok, {**info, "sha256": "q" * 64})


# ----------------------------------------------------------------------------- records


def _full_run(ev, split, folder, rng):
    folder.mkdir(parents=True, exist_ok=True)
    sp = split.set_index("event_id")["split"].reindex(ev["event_id"]).to_numpy()
    pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "src_id": ev["src_id"].astype(str),
                  "dst_id": ev["dst_id"].astype(str), "t": ev["t"].to_numpy(), "split": sp,
                  "cold_start": prior_citation_counts(ev) < 3, "total": rng.normal(size=len(ev)),
                  "total_cold": np.nan}).to_parquet(folder / "scores.parquet", index=False)
    return folder


def test_curvgad_records_map_nodes_to_events(real, tmp_path):
    # broken: node scores mapped by position instead of id (the file below is in another node order), an event
    # scored by its mean, src or dst endpoint instead of max(score(src), score(dst)), a score file of another
    # subset or input accepted, a NaN passed into the capped table, or the label-check status lost
    sub, ev = real["sub"], real["ev"]
    rng = np.random.default_rng(3)
    full = _full_run(ev, real["split"], tmp_path / "full_0", rng)
    inp = tmp_path / "curvgad" / "input.npz"
    sha = CI.curvgad_input(sub, real["emb"], real["labels"], inp)["sha256"]
    out = tmp_path / "curvgad" / "input_out"
    out.mkdir()
    ids = sub.node_ids.astype(str)
    order = rng.permutation(len(ids))
    node_score = {s: rng.random(len(ids)) for s in (0, 1)}
    for s in (0, 1):
        _scores_file(out / f"node_scores_seed{s}.npz", ids[order], node_score[s][order], seed=s, input_sha256=sha)
    _scores_file(out / "node_scores_seed0_repeat.npz", ids, node_score[0], input_sha256=sha)  # not a seed file
    gate_pass = {"status": "PASS", "value": {}, "rule": "shape"}
    (out / "label_check.json").write_text(json.dumps({"status": "PASS", "value": {}, "rule": "labels"}))
    recs = CI.curvgad_records(out, sub, ev, full, gate=gate_pass, input_path=inp, records_dir=tmp_path / "runs")
    assert [r["seed"] for r in recs] == [0, 1]
    rows = ev.set_index("event_id").loc[sub.event_ids]
    for r in recs:
        by_id = dict(zip(ids, node_score[r["seed"]]))
        want = np.maximum(rows["src_id"].astype(str).map(by_id).to_numpy(), rows["dst_id"].astype(str).map(by_id).to_numpy())
        frame = CI.curvgad_event_scores(out / f"node_scores_seed{r['seed']}.npz", sub, ev, input_sha256=sha)
        assert np.array_equal(frame["event_id"].to_numpy(), sub.event_ids)
        assert np.allclose(frame["score"].to_numpy(), want, rtol=0, atol=0)
        assert r["test"] == ranking_metrics(want, sub.event_class.astype(np.int64), (100,))
        assert r["kind"] == "baseline" and r["method"] == "curvgad" and r["status"] == "ok"
        assert r["tags"]["group"] == "capped" and r["tags"]["track"] == "real"
        assert r["tags"]["curvgad_commit"] == CI.CURVGAD_COMMIT
        written = tmp_path / "runs" / f"curvgad_real_{r['seed']}"
        assert json.loads((written / "metrics.json").read_text())["status"] == "ok"
        assert np.allclose(pd.read_parquet(written / "event_scores.parquet")["score"].to_numpy(), want)
    from citecurv.eval.ablation import tables

    cap = tables(tmp_path / "runs")["capped"]
    assert set(cap["method"]) == {"curvgad"} and set(cap["status"]) == {"ok"}
    # statuses: no label check, a failed one, a failed shape gate
    (out / "label_check.json").unlink()
    assert {r["status"] for r in CI.curvgad_records(out, sub, ev, full)} == {"label check not run"}
    assert CI.curvgad_records(out, sub, ev, full, label_check={"status": "FAIL"})[0]["status"] == "label check failed"
    assert CI.curvgad_records(out, sub, ev, full, gate={"status": "FAIL"},
                              label_check={"status": "PASS"})[0]["status"] == "shape gate failed"
    # another subset's, another input's or a NaN score file raises. The foreign id replaces the last node, a quota
    # neighbour that is no row endpoint, so only the node-set check (not the max rule's endpoint lookup) can catch it
    assert ids[-1] not in set(rows["src_id"].astype(str)) | set(rows["dst_id"].astype(str))
    _scores_file(out / "node_scores_seed1.npz", np.r_[ids[:-1], ["FOREIGN"]], node_score[1], seed=1,
                 input_sha256=sha)
    with pytest.raises(ValueError, match="another node set"):
        CI.curvgad_records(out, sub, ev, full, seeds=[1])
    _scores_file(out / "node_scores_seed1.npz", ids, node_score[1], seed=1, input_sha256="b" * 64)
    with pytest.raises(ValueError, match="another input"):
        CI.curvgad_records(out, sub, ev, full, seeds=[1], input_path=inp)
    bad = node_score[1].copy()
    bad[0] = np.nan
    _scores_file(out / "node_scores_seed1.npz", ids, bad, seed=1, input_sha256=sha)
    with pytest.raises(ValueError, match="non-finite"):
        CI.curvgad_records(out, sub, ev, full, seeds=[1])
    with pytest.raises(ValueError, match="runs"):
        CI.curvgad_records(out, sub, ev, full, seeds=[0], records_dir=tmp_path / "elsewhere")


def test_not_run_record_reaches_the_capped_table(real, tmp_path):
    # broken: a "not run" case leaves no record (the table then silently lacks CurvGAD), or the record carries
    # metrics although nothing ran
    sub = real["sub"]
    res = CI.curvgad_input(sub, real["emb"], set(sub.reserve_ids[sub.reserve_labelled]), tmp_path / "x.npz")
    assert res["status"] == "not run"
    rec = CI.curvgad_not_run_record(sub, res, records_dir=tmp_path / "runs")
    assert rec["status"] == "not run" and rec["test"] is None and "test" in rec["reason"]
    from citecurv.eval.ablation import tables

    cap = tables(tmp_path / "runs")["capped"]
    assert list(cap["status"]) == ["not run"] and cap["AUROC"].isna().all()
    with pytest.raises(ValueError):
        CI.curvgad_not_run_record(sub, {"status": "ok"})


# ----------------------------------------------------------------------------- the driver and the notebook


def test_driver_is_sealed_and_follows_notes_section_5(tmp_path):
    # broken: the driver imports citecurv (the sealed environment has none), scores nodes another way than the
    # repository's own test forward pass, omits the run-log items the plan names, or does not parse
    src = CI.DRIVER_SOURCE
    tree = ast.parse(src)
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "citecurv" not in imported and {"numpy", "torch", "dgl", "utils", "compute_curvature", "models"} <= imported
    for name in ("save_graphs(\"datasets/citecurv\"", "data.split(False, 0)", "use_accelerated=True",
                 "save_matrix=True", "CurvGADDetector(train_config, model_config, data)", "det.train()",
                 "compute_combined_anomaly_scores", "softmax(dim=1)[:, 1]", "register_optimizer_step_post_hook",
                 "max_memory_allocated", "ru_maxrss", "ricci_flow_weights_file", "input_sha256", "curvgad_commit",
                 "torch.cuda.manual_seed_all(seed)", "allow_pickle=False"):
        assert name in src, name
    assert CI.write_driver(tmp_path / "d.py").read_text(encoding="utf-8") == src
    train, model = CI.curvgad_configs()
    assert train["epochs"] == 200 and train["patience"] == 100 and train["optimizer"] == "riemannian_adam"
    assert model == {"model": "CurvGAD", "lr": 0.01, "drop_rate": 0.0, "K": 7, "manifolds_config_str": "H32S32E32"}


def _runnable(src: str) -> str:
    return "\n".join(re.sub(r"^(\s*)[!%].*$", r"\1pass", line) for line in src.splitlines())


def _code_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return [("".join(c["source"]) if isinstance(c["source"], list) else c["source"])
            for c in nb["cells"] if c["cell_type"] == "code"]


def test_curvgad_notebook_cells_parse_and_name_the_pieces():
    # broken: a cell that does not parse, a missing piece of the plan (the CUDA DGL check, the CPU fallback with
    # seed 0 only, the permuted-label check, the watchdog, the Drive flush, the CurvGAD commit), CurvGAD's pins
    # installed into the kernel's (citecurv) environment, the kernel's PYTHONPATH leaking into the sealed run, or the
    # CUDA check placed after the first CurvGAD run
    cells = _code_cells()
    assert cells
    imported = set()
    for i, src in enumerate(cells):
        tree = ast.parse(_runnable(src), filename=f"55_curvgad cell {i}")
        imported |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    text = "\n".join(cells)
    for name in ("CUDA DGL check", "dgl.graph(([0], [1])).to('cuda')", "cuda_check.json", "CPU recipe",
                 'MAX_HOURS = 5 if ROUTE == "gpu" else 8', 'SEEDS = [0, 1, 2, 3, 4] if ROUTE == "gpu" else [0]',
                 'CHECK_TRACKS = None if ROUTE == "gpu" else {"real"}', "CI.permuted_input(", "CI.label_check(",
                 "CI.input_summary(", "CI.write_driver(", "start_watchdog(MAX_HOURS", "flush_and_unmount",
                 "runtime.unassign", "81a9d94a0bc023ebc1eb551e2b515819f46ba0d2", "CI.CURVGAD_COMMIT == CURVGAD_COMMIT",
                 "rev-parse HEAD", "uv pip freeze", "UV_PYTHON_INSTALL_DIR", "only-managed", "tar -cf", "tar -xf",
                 "start_new_session=True", "os.killpg", '"PYTHONPATH"', "PYTHONNOUSERSITE", "env=sealed_env()",
                 'EVAL / "s44" / "curvgad"', '"s45/inj*/curvgad/*.npz"', "label_check.json", "node_scores_seed",
                 "run_log_"):
        assert name in text, name
    # the kernel never imports CurvGAD or its stack, and never pip-installs it
    assert not imported & {"dgl", "torch", "geoopt", "torch_geometric", "GraphRicciCurvature", "models", "utils",
                           "compute_curvature"}, imported
    for line in text.splitlines():
        if line.lstrip().startswith("!pip install"):
            assert not re.search(r"\b(dgl|torch|geoopt|GraphRicciCurvature)\b", line), line
    # order: watchdog, environment, CUDA check, runs; per subset seed 0, repeat, permuted, check, other seeds
    assert (text.index("WATCHDOG = start_watchdog(MAX_HOURS") < text.index("uv venv")
            < text.index("dgl.graph(([0], [1])).to('cuda')") < text.index("def run_driver(") < text.index("INPUTS ="))
    loop = text[text.index("INPUTS ="):]
    assert (loop.index('f"{track}_seed0"') < loop.index('f"{track}_seed0_repeat"')
            < loop.index('f"{track}_seed0_permuted"') < loop.index("CI.label_check(") < loop.index("for s in SEEDS[1:]"))
    assert text.rstrip().endswith('release("55_curvgad finished")')


def test_failed_record_reaches_the_capped_table(real, tmp_path):
    # broken (final review I5): a CurvGAD output that cannot be mapped (NaN node scores, a missing seed) raises in D4
    # and blocks every report, instead of becoming one "failed" row of the capped table
    sub = real["sub"]
    rec = CI.curvgad_failed_record(sub, ValueError("seed 0: non-finite node scores"), records_dir=tmp_path / "runs")
    assert rec["status"] == "failed" and rec["test"] is None and "non-finite" in rec["reason"]
    from citecurv.eval.ablation import tables

    cap = tables(tmp_path / "runs")["capped"]
    assert list(cap["status"]) == ["failed"] and cap["AUROC"].isna().all()


def test_permuted_input_is_not_rewritten_on_a_rerun(real, tmp_path, monkeypatch):
    # broken (final review M4, graded up): every D2 run rewrites input_permuted.npz with new zip timestamps, so its
    # sha changes, the permuted run is never resumed, and a skipped run then fails label_check mid-loop on the L4
    src = tmp_path / "real.npz"
    CI.curvgad_input(real["sub"], real["emb"], real["labels"], src)
    first = CI.permuted_input(src, tmp_path / "perm.npz", seed=0)
    writes = []
    real_write = CI._write_npz
    monkeypatch.setattr(CI, "_write_npz", lambda p, a: writes.append(p) or real_write(p, a))
    again = CI.permuted_input(src, tmp_path / "perm.npz", seed=0)
    assert writes == [] and again == first
    other = CI.permuted_input(src, tmp_path / "perm.npz", seed=1)  # another permutation is written
    assert len(writes) == 1 and (other["sha256"] != first["sha256"] or other["n_changed"] == 0)


def test_curvgad_notebook_releases_the_runtime_on_any_error():
    # broken (final review I1): an error in input_summary, permuted_input or label_check left the L4 running until
    # MAX_HOURS; from the watchdog on, any Exception (not an operator's interrupt) shows its traceback and releases
    text = "\n".join(_code_cells())
    reg = "get_ipython().set_custom_exc((Exception,), _release_on_error)"
    assert reg in text
    assert text.index("WATCHDOG = start_watchdog(MAX_HOURS") < text.index(reg) < text.index("uv venv")
    handler = text[text.index("def _release_on_error("):text.index(reg)]
    assert "showtraceback" in handler and "release(" in handler and '_RELEASED["done"]' in handler


# ----------------------------------------------------------------------------- D2 GPU fix (2026-12-01): DGL's CUDA
# build from DGL's own conda package. data.dgl.ai died when the dgl.ai domain expired (D2 attempt 1); the dglteam conda
# channel still serves dgl 2.1.0 cu121 py312 (repodata of dglteam/label/cu121/linux-64, read 2026-12-01).

DGL_URL = "https://conda.anaconda.org/dglteam/label/cu121/linux-64/dgl-2.1.0.cu121-py312_0.tar.bz2"
DGL_SHA = "3b3db7b3b81c412b53c6d027381a01309c2831e491b183844db8782fb377ce16"


def test_dgl_conda_source_matches_the_channel_listing():
    # broken: a size, hash, name or dependency list that differs from the channel's repodata, or an address on the
    # dead dgl.ai domain (a parked domain must never be an install source)
    d = CI.DGL_CONDA
    assert d["url"] == DGL_URL and d["size"] == 377_740_752 and d["sha256"] == DGL_SHA
    assert (d["name"], d["version"], d["build"], d["python"]) == ("dgl", "2.1.0.cu121", "py312_0", "3.12")
    assert d["depends"] == ["networkx", "numpy", "psutil", "python >=3.12,<3.13.0a0", "requests", "scipy", "tqdm"]
    root = Path(__file__).resolve().parents[1]
    for p in (root / "src" / "citecurv" / "eval" / "baselines").glob("curvgad*"):
        assert "dgl.ai" not in p.read_text(encoding="utf-8"), p


def _blob(tmp_path, data=b"package bytes " * 1000):
    src = tmp_path / "src.bin"
    src.write_bytes(data)
    return src, len(data), hashlib.sha256(data).hexdigest()


def test_fetch_checked_keeps_only_a_file_of_the_listed_size_and_hash(tmp_path):
    # broken: a truncated download, a changed file or a wrong hash is kept and unpacked into the sealed venv
    src, size, sha = _blob(tmp_path)
    got = CI.fetch_checked(src.as_uri(), tmp_path / "a" / "pkg.tar.bz2", size, sha)
    assert got["bytes"] == size and got["sha256"] == sha and Path(got["path"]).read_bytes() == src.read_bytes()
    for bad_size, bad_sha in ((size + 1, sha), (size, "0" * 64)):
        dest = tmp_path / "b" / "pkg.tar.bz2"
        with pytest.raises(ValueError, match="expected"):
            CI.fetch_checked(src.as_uri(), dest, bad_size, bad_sha)
        assert not dest.exists() and not list(dest.parent.glob("*"))


def test_fetch_checked_retries_a_dropped_download(tmp_path, monkeypatch):
    # broken (review M2): one timeout or reset from the channel fails the paid GPU run, which then needs a second one
    import urllib.error
    import urllib.request

    src, size, sha = _blob(tmp_path)
    real_open = urllib.request.urlopen
    calls = []

    def flaky(url, timeout=None):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.URLError("connection reset")
        return real_open(url, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr(CI.time, "sleep", lambda s: None)
    got = CI.fetch_checked(src.as_uri(), tmp_path / "a" / "pkg", size, sha, attempts=3)
    assert got["attempts"] == 3 and got["sha256"] == sha
    calls.clear()
    with pytest.raises(urllib.error.URLError):
        CI.fetch_checked(src.as_uri(), tmp_path / "b" / "pkg", size, sha, attempts=2)
    assert len(calls) == 2 and not (tmp_path / "b" / "pkg").exists()


def _conda_pkg(tmp_path, *, index=None, files=None, name="pkg.tar.bz2"):
    import io
    import tarfile

    index = {"name": "dgl", "version": "2.1.0.cu121", "build": "py312_0", "depends": CI.DGL_CONDA["depends"],
             **(index or {})}
    if files is None:
        files = {"lib/python3.12/site-packages/dgl/__init__.py": b"__version__ = '2.1.0'\n",
                 "lib/python3.12/site-packages/dgl/libdgl.so": b"\x7fELF fake",
                 "lib/python3.12/site-packages/dgl/graphbolt/libgraphbolt_pytorch_2.2.1.so": b"\x7fELF fake",
                 "lib/python3.12/site-packages/dgl-2.1.0-py3.12.egg-info/PKG-INFO": b"Name: dgl\n"}
    files = {"info/index.json": json.dumps(index).encode(), "info/files": "\n".join(files).encode(), **files}
    path = tmp_path / name
    with tarfile.open(path, "w:bz2") as t:
        for arc, data in files.items():
            ti = tarfile.TarInfo(arc)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return path


def _venv(tmp_path):
    prefix = tmp_path / "venv"
    sp = prefix / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    (sp / "numpy").mkdir()
    (sp / "numpy" / "__init__.py").write_text("")
    return prefix, sp


def test_install_conda_package_lays_its_prefix_into_the_venv(tmp_path):
    # broken: the package's site-packages land outside the venv's site-packages (so `import dgl` fails), its info/
    # folder is copied, the venv's own packages are touched, or the unpacked copy stays on the runtime's disk
    pkg = _conda_pkg(tmp_path)
    prefix, sp = _venv(tmp_path)
    info = CI.install_conda_package(pkg, prefix, CI.DGL_CONDA, scratch=tmp_path / "unpack")
    assert (sp / "dgl" / "__init__.py").read_text() == "__version__ = '2.1.0'\n"
    assert (sp / "dgl" / "graphbolt" / "libgraphbolt_pytorch_2.2.1.so").exists()
    assert (sp / "numpy" / "__init__.py").exists() and not (prefix / "info").exists()
    assert info["n_files"] == 4 and info["index"]["version"] == "2.1.0.cu121"
    assert "lib/python3.12/site-packages/dgl/libdgl.so" in info["libs"]
    assert not (tmp_path / "unpack").exists()


@pytest.mark.parametrize("case", ["name", "version", "build", "depends", "no_init", "has_prefix", "conflict_first",
                                  "conflict_last"])
def test_install_conda_package_refuses_a_wrong_package_before_copying_anything(tmp_path, case):
    # broken: another package or build (name, version, build string, dependencies), a layout without dgl/__init__.py,
    # a package conda would have rewritten (info/has_prefix), or a file already in the venv is installed anyway, or
    # some files are copied before the refusal (review T1: a clash checked file by file inside the copy loop is caught
    # only by a clash on the file copied last)
    files = None
    index = {"name": {"name": "dgl-cpu"}, "version": {"version": "2.1.0"}, "build": {"build": "py312_1"},
             "depends": {"depends": CI.DGL_CONDA["depends"] + ["pytorch"]}}.get(case, {})
    if case == "no_init":
        files = {"lib/python3.12/site-packages/dgl/libdgl.so": b"x"}
    elif case == "has_prefix":
        files = {"lib/python3.12/site-packages/dgl/__init__.py": b"", "info/has_prefix": b"/opt/x text a.py"}
    pkg = _conda_pkg(tmp_path, index=index, files=files)
    prefix, sp = _venv(tmp_path)
    if case == "conflict_first":  # "dgl-2.1.0-..." sorts before "dgl/..."
        (sp / "dgl-2.1.0-py3.12.egg-info").mkdir()
        (sp / "dgl-2.1.0-py3.12.egg-info" / "PKG-INFO").write_text("old")
    elif case == "conflict_last":
        (sp / "dgl").mkdir()
        (sp / "dgl" / "libdgl.so").write_text("old")

    def state():
        return {p.relative_to(prefix).as_posix(): (p.read_bytes() if p.is_file() else None) for p in prefix.rglob("*")}

    before = state()
    with pytest.raises(ValueError):
        CI.install_conda_package(pkg, prefix, CI.DGL_CONDA, scratch=tmp_path / "unpack")
    assert state() == before and not (tmp_path / "unpack").exists()


def test_install_refusal_carries_the_package_layout(tmp_path):
    # broken (review I1): a package laid out another way is refused with only its top folder ("lib"), so learning
    # where its dgl, its libraries and its metadata sit costs another paid GPU run
    files = {"lib/python3.12/site-packages/dgl_cu121/__init__.py": b"",
             "lib/python3.12/site-packages/dgl_cu121/libdgl.so": b"x",
             "lib/python3.12/site-packages/dgl_cu121/tensoradapter/pytorch/libtensoradapter_pytorch_2.2.1.so": b"x",
             "lib/python3.12/site-packages/dgl-2.1.0.dist-info/METADATA": b"Name: dgl\n"}
    pkg = _conda_pkg(tmp_path, files=files)
    prefix, _ = _venv(tmp_path)
    with pytest.raises(ValueError) as e:
        CI.install_conda_package(pkg, prefix, CI.DGL_CONDA, scratch=tmp_path / "unpack")
    lay = e.value.layout
    assert lay["n_files"] == 4 and lay["inits"] == ["lib/python3.12/site-packages/dgl_cu121/__init__.py"]
    assert "lib/python3.12/site-packages/dgl_cu121/libdgl.so" in lay["libs"] and len(lay["libs"]) == 2
    assert lay["meta"] == ["lib/python3.12/site-packages/dgl-2.1.0.dist-info"]
    assert "dgl_cu121/libdgl.so" in str(e.value)


def _cell_with(text_piece):
    return next(c for c in _code_cells() if text_piece in c)


def test_curvgad_notebook_installs_cuda_dgl_from_the_checked_conda_package():
    # broken: the GPU route still reads the dead data.dgl.ai index, installs DGL without the size and hash check, puts
    # DGL in before the pins (torch 2.2.1), keys the cached env without the package, drops the CPU route's PyPI
    # wheel, or checks only a copy to the GPU (no CUDA kernel runs)
    text = "\n".join(_code_cells())
    assert "dgl.ai" not in NB.read_text(encoding="utf-8")
    c4 = _cell_with("def build_env(")
    build = c4[c4.index("def build_env("):c4.index('sh("pip install -q uv")')]
    cpu, gpu = build.split('if ROUTE == "cpu":  # the CPU recipe')[1].split("return", 1)
    assert 'DGL_SPEC = "dgl==2.1.0"' in c4 and "{shlex.quote(DGL_SPEC)}" in cpu
    assert (gpu.index('uv pip install -p {SEALED_PY} {pins}")') < gpu.index("CI.fetch_checked(")
            < gpu.index("CI.install_conda_package("))
    assert 'CI.DGL_CONDA["url"]' in gpu and 'CI.DGL_CONDA["sha256"]' in gpu and 'CI.DGL_CONDA["size"]' in gpu
    assert "attempts=3" in gpu  # review M2: one dropped connection must not fail the paid run
    assert '"dgl_conda": CI.DGL_CONDA if ROUTE == "gpu" else None' in c4
    # review T4: the fetch and the install sit inside the try whose except records the failure (else cell 4 crashes
    # with no record); a download failure is told apart from an install failure (review M2)
    tried = gpu[gpu.index("try:"):gpu.index("except Exception as e:")]
    assert "CI.fetch_checked(" in tried and "CI.install_conda_package(" in tried
    assert tried.index('DGL_INSTALL_STAGE = "download"') < tried.index("CI.fetch_checked(")
    assert tried.index('DGL_INSTALL_STAGE = "install"') < tried.index("CI.install_conda_package(")
    handler = gpu[gpu.index("except Exception as e:"):]
    assert "DGL_INSTALL_ERROR = repr(e)" in handler and 'DGL_LAYOUT = getattr(e, "layout", None)' in handler
    # the check: a copy to the GPU, one message-passing step whose sum is checked, and the modules the driver imports
    c5 = _cell_with("CUDA DGL check first")
    assert "update_all(" in c5 and "dgl.graph(([0], [1])).to('cuda')" in c5 and "dgl.data.utils" in c5
    ok_line = next(line for line in c5.splitlines() if line.lstrip().startswith("CUDA_OK = _r.returncode"))
    assert '"device": "cuda' in ok_line and '"h_sum": 3.0' in ok_line  # review T3
    assert '"stage": DGL_INSTALL_STAGE' in c5 and "dgl_layout=DGL_LAYOUT" in c5
    assert "'optional_imports'" in c5 and "libs_torch_2_2_1=" in c5  # review M4: recorded, not gated


def test_curvgad_notebook_records_failures_outside_the_dgl_install():
    # broken (review M2, M3): a failed download opens the CPU route as if DGL's CUDA build were broken, or a failed
    # pins install, uv python install or freeze in cell 4 releases the runtime with no record on Drive
    c3 = _cell_with("def _release_on_error(")
    assert '_prior.get("stage") != "download"' in c3
    c4 = _cell_with("def build_env(")
    guard = c4[c4.index("try:  # any failure building or restoring"):]
    body, handler = guard.rsplit("except Exception as e:", 1)  # the guard's own handler is the cell's last one
    assert "env_failure_" in handler and "raise" in handler
    assert 'sh("pip install -q uv")' in body and "build_env()" in body and "FREEZE = freeze()" in body


def test_curvgad_notebook_check_only_mode_stops_after_the_cuda_check():
    # broken: the short paid GPU check runs CurvGAD, keeps the GPU after the check, saves a cached env on the paid
    # runtime, runs on a CPU runtime (no CUDA to check), keeps the 5-hour watchdog, or leaves no record on Drive
    cells = _code_cells()
    c1 = cells[0]
    assert "CHECK_ONLY = False" in c1
    assert c1.index('MAX_HOURS = 5 if ROUTE == "gpu" else 8') < c1.index("if CHECK_ONLY:")
    tail = c1[c1.index("if CHECK_ONLY:"):]
    assert "MAX_HOURS = 1" in tail and 'ROUTE != "gpu"' in tail and "raise RuntimeError" in tail
    assert "SAVE_ENV_TAR = not CHECK_ONLY" in _cell_with("def build_env(")
    c5 = _cell_with("CUDA DGL check first")
    assert 'mode="check_only" if CHECK_ONLY else "full"' in c5
    assert c5.index("CUDA_CHECK.write_text") < c5.index("if CHECK_ONLY:")
    stop = c5[c5.index("if CHECK_ONLY:"):]
    assert "WATCHDOG.cancel()" in stop and 'release("check only:' in stop and '_RELEASED["done"] = True' in stop
    # review M1: release first, so a failed release still reaches the error handler's release and the watchdog
    assert stop.index('release("check only:') < stop.index('_RELEASED["done"] = True')
    assert stop.index('release("check only:') < stop.index("WATCHDOG.cancel()")
    assert stop.index('_RELEASED["done"] = True') < stop.index('raise SystemExit("check only:')  # review T4
    c6 = _cell_with("CURVGAD_DIR = Path(")
    assert c6.split("\n")[2].startswith("assert not CHECK_ONLY")


# ----------------------------------------------------------------------------- D2 loader fix (2026-12-01): the GPU
# check of 17:38 on an L4 failed at `import dgl`: dgl/graphbolt/libgraphbolt_pytorch_2.2.1.so needs libnvrtc.so.12,
# which torch 2.2.1's nvidia-cuda-nvrtc-cu12 wheel puts in site-packages/nvidia/cuda_nvrtc/lib, a folder the dynamic
# loader does not search and torch does not preload. The sealed runs now get those folders on LD_LIBRARY_PATH.

def _cuda_venv(tmp_path, *, drop=()):
    prefix, sp = _venv(tmp_path)
    libs = {"cuda_nvrtc": "libnvrtc.so.12", "nvtx": "libnvToolsExt.so.1", "cuda_runtime": "libcudart.so.12",
            "cublas": "libcublas.so.12", "cusparse": "libcusparse.so.12"}
    for pkg, so in libs.items():
        if so in drop:
            continue
        (sp / "nvidia" / pkg / "lib").mkdir(parents=True)
        (sp / "nvidia" / pkg / "lib" / so).write_bytes(b"\x7fELF fake")
        (sp / "nvidia" / pkg / "__init__.py").write_text("")
    (sp / "nvidia" / "cudnn" / "include").mkdir(parents=True)  # a wheel folder without lib/ is not listed
    (sp / "torch" / "lib").mkdir(parents=True)
    (sp / "torch" / "lib" / "libtorch_cuda.so").write_bytes(b"\x7fELF fake")
    return prefix, sp


def test_sealed_ld_library_path_lists_the_cuda_wheel_folders_first(tmp_path, monkeypatch):
    # broken: libnvrtc.so.12 (or libnvToolsExt.so.1) stays off the loader path, so `import dgl` fails in the sealed
    # run; the runtime's own LD_LIBRARY_PATH (where Colab keeps libcuda.so.1) is dropped; a folder without lib/ or a
    # missing venv adds a dead entry. Relative paths: a Windows drive letter's ':' is not a Linux path's.
    monkeypatch.chdir(tmp_path)
    prefix, sp = (p.relative_to(tmp_path) for p in _cuda_venv(tmp_path))
    want = [(sp / "nvidia" / p / "lib").as_posix() for p in ("cublas", "cuda_nvrtc", "cuda_runtime", "cusparse", "nvtx")]
    want.append((sp / "torch" / "lib").as_posix())
    assert CI.sealed_lib_dirs(prefix) == want
    assert CI.sealed_ld_library_path(prefix, None) == ":".join(want)
    assert CI.sealed_ld_library_path(prefix, "") == ":".join(want)
    assert CI.sealed_ld_library_path(prefix, "/usr/lib64-nvidia:/usr/local/nvidia/lib64") == ":".join(
        want + ["/usr/lib64-nvidia", "/usr/local/nvidia/lib64"])
    again = CI.sealed_ld_library_path(prefix, CI.sealed_ld_library_path(prefix, "/usr/lib64-nvidia"))
    assert again == ":".join(want + ["/usr/lib64-nvidia"])  # a second call adds nothing twice
    assert CI.sealed_lib_dirs("no_venv") == []
    assert CI.sealed_ld_library_path("no_venv", "/usr/lib64-nvidia") == "/usr/lib64-nvidia"


def test_missing_cuda_libs_names_what_the_venv_lacks(tmp_path):
    # broken: the recheck fails on the next missing library (the 13:21 listing: graphbolt, sparse and tensoradapter
    # 2.2.1 also need libnvToolsExt.so.1; libdgl.so needs libcudart, libcublas, libcusparse 12) with no record of it
    assert {"libnvrtc.so.12", "libnvToolsExt.so.1", "libcudart.so.12", "libcublas.so.12",
            "libcusparse.so.12"} <= set(CI.DGL_CUDA_LIBS)
    assert "libcuda.so.1" not in CI.DGL_CUDA_LIBS  # the host driver's, not a wheel's
    prefix, _ = _cuda_venv(tmp_path / "full")
    assert CI.missing_cuda_libs(prefix) == []
    prefix, _ = _cuda_venv(tmp_path / "part", drop=("libnvToolsExt.so.1", "libnvrtc.so.12"))
    assert CI.missing_cuda_libs(prefix) == ["libnvToolsExt.so.1", "libnvrtc.so.12"]


def test_notebook_sealed_env_puts_the_cuda_wheels_on_the_loader_path(tmp_path, monkeypatch):
    # broken: the CUDA check and the driver runs (both started with env=sealed_env()) still see no nvidia/*/lib
    # folder, or the sealed env loses its PYTHONPATH guard while gaining the loader path
    import os

    c3 = _cell_with("def sealed_env(")
    fn = c3[c3.index("def sealed_env("):c3.index("def kill_live_driver(")]
    monkeypatch.chdir(tmp_path)
    prefix, sp = (p.relative_to(tmp_path) for p in _cuda_venv(tmp_path))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia")
    monkeypatch.setenv("PYTHONPATH", "/content/citecurv/src")
    ns = {"os": os, "CI": CI, "ENV_DIR": prefix}
    exec(fn, ns)
    env = ns["sealed_env"]()
    assert env["LD_LIBRARY_PATH"] == CI.sealed_ld_library_path(prefix, "/usr/lib64-nvidia")
    assert (sp / "nvidia" / "cuda_nvrtc" / "lib").as_posix() in env["LD_LIBRARY_PATH"].split(":")
    assert "PYTHONPATH" not in env and env["PYTHONNOUSERSITE"] == "1"
    # review: both sealed launches use it, each pinned on its own line (a count over the cells no longer tells them
    # apart, since cell 5's ldd diagnostic uses it too)
    c5 = _cell_with("CUDA DGL check first")
    check_line = next(l for l in c5.splitlines() if 'subprocess.run([str(SEALED_PY), "-c", code]' in l)
    assert "env=sealed_env()" in check_line
    run = _cell_with("def run_driver(")
    popen = run[run.index("subprocess.Popen([str(SEALED_PY), str(DRIVER)"):]
    assert "env=sealed_env()" in popen[:popen.index("\n", popen.index("cwd=")) + 1]


# ----------------------------------------------------------------------------- D2 kernel variables (2026-12-02): the
# full run of 10:51 on an L4 failed in every driver run at CurvGAD's `import matplotlib.pyplot` ("Key backend:
# 'module://matplotlib_inline.backend_inline' is not a valid value for backend"): sealed_env() copied the Colab
# kernel's MPLBACKEND, a backend that exists only in the kernel's Python, into the sealed venv.

def test_notebook_sealed_env_keeps_the_kernels_matplotlib_and_jupyter_variables_out(tmp_path, monkeypatch):
    # broken: the kernel's MPLBACKEND (matplotlib_inline) reaches the sealed runs again, the sealed runs get no
    # headless backend when the kernel sets none, another variable only the kernel's Python, IPython or Jupyter reads
    # (its startup file, user base, IPython folder, matplotlib config folder, JPY_* and JUPYTER_*) reaches the sealed
    # venv, or the cleanup drops the runtime's CUDA, loader or shell variables
    import os

    c3 = _cell_with("def sealed_env(")
    fn = c3[c3.index("def sealed_env("):c3.index("def kill_live_driver(")]
    monkeypatch.chdir(tmp_path)
    prefix, _ = (p.relative_to(tmp_path) for p in _cuda_venv(tmp_path))
    kernel_only = {"MPLCONFIGDIR": "/root/.config/kernel-matplotlib", "PYTHONSTARTUP": "/etc/kernel_startup.py",
                   "PYTHONUSERBASE": "/root/.local", "IPYTHONDIR": "/root/.ipython", "JPY_PARENT_PID": "77",
                   "JPY_SESSION_NAME": "/content/55_curvgad.ipynb", "JUPYTER_PLATFORM_DIRS": "1"}
    kept = {"CUDA_VERSION": "12.2.140", "NVIDIA_VISIBLE_DEVICES": "all", "CUDA_VISIBLE_DEVICES": "0",
            "CLICOLOR": "1", "TF_CPP_MIN_LOG_LEVEL": "1", "UV_CACHE_DIR": "/content/uv_cache"}
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    for k, v in {**kernel_only, **kept}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia")
    ns = {"os": os, "CI": CI, "ENV_DIR": prefix}
    exec(fn, ns)
    env = ns["sealed_env"]()
    assert env["MPLBACKEND"] == "Agg"  # headless; CurvGAD's train() saves its plots with savefig
    assert sorted(set(kernel_only) & set(env)) == []  # names only: a failure never prints the whole environment
    assert {k: env.get(k) for k in kept} == kept
    assert env["PATH"] == os.environ["PATH"]
    assert env["LD_LIBRARY_PATH"] == CI.sealed_ld_library_path(prefix, "/usr/lib64-nvidia")
    assert "PYTHONPATH" not in env and env["PYTHONNOUSERSITE"] == "1"
    monkeypatch.delenv("MPLBACKEND")  # a kernel without MPLBACKEND: the sealed runs still draw with Agg
    assert ns["sealed_env"]()["MPLBACKEND"] == "Agg"


def test_notebook_cuda_check_records_the_loader_path_and_missing_libraries():
    # broken: a failed check again shows only the import traceback, not which CUDA libraries the venv lacks or which
    # ones the 2.2.1 libraries still cannot resolve (ldd), so the next recheck fails blind
    c5 = _cell_with("CUDA DGL check first")
    assert "missing_cuda_libs=CI.missing_cuda_libs(ENV_DIR)" in c5
    assert 'ld_library_path=sealed_env().get("LD_LIBRARY_PATH")' in c5
    assert "ldd_not_found=" in c5 and '["ldd",' in c5
    lines = c5[c5.index("def _ldd_not_found("):].splitlines()
    body = "\n".join([lines[0]] + list(itertools.takewhile(lambda s: not s or s[0] in " #", lines[1:])))
    assert "env=sealed_env()" in body and '"not found"' in body  # ldd sees the same loader path as the check
    assert c5.index("def _ldd_not_found(") < c5.index("CUDA_CHECK.write_text")


def test_notebook_ldd_diagnostic_never_raises(tmp_path):
    # broken (review): an error inside _ldd_not_found (ldd missing, a glob or path error) aborts _rec.update, so the
    # error handler releases the runtime with no cuda_check.json on Drive and the failure is lost
    import types

    c5 = _cell_with("CUDA DGL check first")
    fn = c5[c5.index("def _ldd_not_found("):c5.index('if ROUTE == "gpu":')]
    dgl_dir = tmp_path / "lib" / "python3.12" / "site-packages" / "dgl"
    (dgl_dir / "graphbolt").mkdir(parents=True)
    (dgl_dir / "libdgl.so").write_bytes(b"x")
    (dgl_dir / "graphbolt" / "libgraphbolt_pytorch_2.2.1.so").write_bytes(b"x")

    def boom(*a, **k):
        raise FileNotFoundError("ldd")

    ns = {"ENV_DIR": tmp_path, "subprocess": types.SimpleNamespace(run=boom), "sealed_env": dict}
    exec(fn, ns)
    out = ns["_ldd_not_found"]()
    assert set(out) == {"libdgl.so", "graphbolt/libgraphbolt_pytorch_2.2.1.so"}
    assert all("FileNotFoundError" in v[0] for v in out.values())
    ns["ENV_DIR"] = 42  # not a path at all: the diagnostic still returns a dict
    bad = ns["_ldd_not_found"]()
    assert isinstance(bad, dict) and "error" in bad


# ----------------------------------------------------------------------------- D2 plots (2026-12-02): the next full
# run trained in every driver run, then failed inside det.train() at CurvGAD's generate_plots
# (models/curvgad_detector.py line 588, `fig.legend([l1, ..., l5], labels=[...])`): matplotlib 3.11 raises "When
# passing handles and labels, they must both be passed positionally or both as keywords" (3.10 only warns), and the
# bare "matplotlib" pin had installed 3.11.2. No node scores were saved. The plots never enter the scores (the
# driver's score step is its own forward pass in eval mode), so a failing plot is recorded, not fatal, and a short
# smoke run proves the whole driver run before the full run starts.


def _pins():
    tree = ast.parse(_runnable(_cell_with("def build_env(")))
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "PINS" for t in n.targets))
    return ast.literal_eval(node.value)


def test_curvgad_notebook_pins_matplotlib_below_3_11():
    # broken: a bare "matplotlib" (or any 3.11+) reaches the sealed venv again, where line 588's legend call is a
    # TypeError inside det.train(); a pin outside CurvGAD's own range (requirements.txt: matplotlib>=3.5.0); or the
    # recipe of curvgad_notes.md section 2 names another matplotlib than the notebook installs
    mpl = [p for p in _pins() if re.match(r"matplotlib($|[=<>!~ ;\[])", p)]
    assert len(mpl) == 1, mpl
    m = re.fullmatch(r"matplotlib==(\d+)\.(\d+)\.(\d+)", mpl[0])
    assert m, mpl[0]
    ver = tuple(int(g) for g in m.groups())
    assert ver[:2] == (3, 10) and (3, 5, 0) <= ver < (3, 11, 0), ver
    notes = (Path(__file__).resolve().parents[1] / "src" / "citecurv" / "eval" / "baselines" /
             "curvgad_notes.md").read_text(encoding="utf-8")
    recipe = notes[notes.index("CPU recipe"):notes.index("GPU recipe")]
    assert f'"{mpl[0]}"' in recipe


def _driver_function(name):
    tree = ast.parse(CI.DRIVER_SOURCE)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(CI.DRIVER_SOURCE, fn)


def test_driver_records_a_failing_plot_and_carries_on(capsys):
    # broken: a plot error (the 3.11 legend TypeError) still ends det.train(), so no node scores are written; the
    # failure is not recorded (or not in log["plots"]); its traceback is lost or unbounded; a clean plot is not
    # recorded as "ok" or loses its arguments or return value; or an operator's interrupt (KeyboardInterrupt) or a
    # SystemExit is swallowed like an error
    import traceback

    ns = {"log": {}, "traceback": traceback}
    exec(_driver_function("nonfatal"), ns)
    log, nonfatal = ns["log"], ns["nonfatal"]

    def legend_call(*args, **kwargs):
        raise TypeError("When passing handles and labels, they must both be passed positionally or both as keywords"
                        + "." * 5000)

    assert nonfatal(legend_call, "plots")([1, 2], labels=["a", "b"]) is None
    assert log["plots"].startswith("failed: TypeError('When passing handles and labels")
    tb = log["plots_traceback"]
    assert len(tb) == 3000 and tb.rstrip().endswith("....")  # the last 3000 characters
    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    calls = []
    out = nonfatal(lambda *a, **k: calls.append((a, k)) or "drawn", "plots")(1, x=2)
    assert out == "drawn" and calls == [((1,), {"x": 2})]
    assert log["plots"] == "ok" and "plots_traceback" not in log
    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    for stop in (KeyboardInterrupt, SystemExit):
        def halt():
            raise stop()

        with pytest.raises(stop):
            nonfatal(halt, "plots")()


def test_driver_wraps_curvgad_plots_between_the_detector_and_training():
    # broken: the wrapper is set before the detector exists, after det.train() (too late: the error is inside
    # train()), on the class instead of this run's detector, in a way `self.generate_plots(...)` inside train() does
    # not go through, or the run log no longer says which matplotlib drew. Review M4: the driver's own statements
    # from the detector to det.train() run against a detector whose train() plots last, as CurvGAD's does.
    import time
    import traceback

    src = CI.DRIVER_SOURCE
    tree = ast.parse(src)
    body = next(n for n in tree.body if isinstance(n, ast.Try)).body
    first = next(i for i, n in enumerate(body) if "CurvGADDetector(" in ast.unparse(n) and isinstance(n, ast.Assign))
    last = next(i for i, n in enumerate(body) if ast.unparse(n) == "out = det.train()")
    assert first < last

    class Detector:  # CurvGAD's shape: train() ends with self.generate_plots(...) before `return test_score`
        def __init__(self, train_config, model_config, data):
            self.trained = False

        def train(self):
            self.trained = True
            self.generate_plots([0.1], [0.2], [0.3], [0], [True])
            return {"AUPRC": 0.25}

        def generate_plots(self, *arrays):
            raise TypeError("When passing handles and labels, they must both be passed positionally or both as "
                            "keywords.")

    original = Detector.generate_plots
    ns = {"log": {}, "traceback": traceback, "time": time, "CurvGADDetector": Detector, "train_config": {},
          "model_config": {}, "data": None}
    exec(_driver_function("nonfatal"), ns)
    exec(compile(ast.Module(body=body[first:last + 1], type_ignores=[]), "driver train step", "exec"), ns)
    assert ns["out"] == {"AUPRC": 0.25} and ns["det"].trained
    assert ns["log"]["plots"].startswith("failed: TypeError('When passing handles and labels")
    assert Detector.generate_plots is original  # the class is left as it is; only this run's detector is wrapped
    assert "matplotlib" in {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert "matplotlib=matplotlib.__version__" in src
    assert src.index("matplotlib=matplotlib.__version__") < src.index('phase("graph")')  # recorded with the others


def _run_cell_ns(tmp_path, popen):
    import os
    import shutil
    import signal
    import subprocess
    import time
    import types

    local = tmp_path / "local"
    local.mkdir()
    repo = tmp_path / "curvgad"
    (repo / "models").mkdir(parents=True)
    ns = {"CI": CI, "json": json, "os": os, "signal": signal, "shutil": shutil, "time": time,
          "subprocess": types.SimpleNamespace(Popen=popen, TimeoutExpired=subprocess.TimeoutExpired,
                                              STDOUT=subprocess.STDOUT),
          "LOCAL": local, "CURVGAD_DIR": repo, "SEALED_PY": tmp_path / "python", "DRIVER": tmp_path / "driver.py",
          "sealed_env": dict, "LIVE": {"pgid": None}, "DEADLINE": time.time() + 5 * 3600, "ROUTE": "gpu",
          "TRAIN_CONFIG": dict(CI.TRAIN_CONFIG), "MODEL_CONFIG": dict(CI.MODEL_CONFIG), "HEAD": CI.CURVGAD_COMMIT,
          "GPU_NAME": "NVIDIA L4", "FREEZE": "pkg==1\n", "COMMIT": "abc1234"}
    exec(_runnable(_cell_with("def run_driver(")), ns)
    return ns


def _fake_driver(jobs, *, status="ok", plots="ok", write_scores=True):
    """A Popen stand-in for the sealed driver: records the job, writes the run log (and node scores) it is told to."""

    class FakePopen:
        def __init__(self, args, **kwargs):
            job = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            jobs.append(job)
            if write_scores:
                np.savez(job["out"], node_ids=np.array(["w1"]), score=np.array([0.5]), seed=np.int64(job["seed"]),
                         input_sha256=np.array(job["input_sha256"]), curvgad_commit=np.array(job["curvgad_commit"]))
            kwargs["stdout"].write("phase train\nEpoch 0, Loss 0.7\n" + ("" if status == "ok" else "driver boom\n"))
            failed_plot = bool(plots) and plots.startswith("failed")
            Path(job["log"]).write_text(json.dumps({
                "status": status, "plots": plots, "matplotlib": "3.10.9", "wall_s": 1.0,
                "error": None if status == "ok" else "boom",
                "traceback": None if status == "ok" else "Traceback (most recent call last): driver boom",
                "plots_traceback": "Traceback: fig.legend handles and labels" if failed_plot else None,
                "n_nonfinite_scores": 0 if write_scores else None}), encoding="utf-8")
            self.pid, self.returncode = 4242, 0 if status == "ok" else 1

        def wait(self, timeout=None):
            return self.returncode

        def poll(self):
            return self.returncode

    return FakePopen


def test_run_driver_overrides_the_epochs_of_one_run_only(tmp_path):
    # broken: the smoke run's 2 epochs leak into TRAIN_CONFIG (every real run would train 2 epochs), the override is
    # ignored (the smoke run trains 200 epochs), or a run without the override does not get TRAIN_CONFIG as it is
    jobs = []
    ns = _run_cell_ns(tmp_path, _fake_driver(jobs))
    inp = tmp_path / "in.npz"
    inp.write_bytes(b"input")
    out = tmp_path / "out"
    out.mkdir()
    assert ns["run_driver"](inp, out / "a.npz", 0, "t_a", out, epochs=2)["status"] == "ok"
    ns["run_driver"](inp, out / "b.npz", 1, "t_b", out)
    assert jobs[0]["train_config"] == {**CI.TRAIN_CONFIG, "epochs": 2}
    assert jobs[1]["train_config"] == CI.TRAIN_CONFIG and ns["TRAIN_CONFIG"] == CI.TRAIN_CONFIG


@pytest.mark.parametrize("case", ["ok", "driver_failed", "plots_failed", "no_scores"])
def test_smoke_run_passes_only_with_scores_and_drawn_plots(tmp_path, case):
    # broken: a smoke run passes although the driver failed, its plots failed (the 3.11 legend error) or it wrote
    # no node scores (a leftover file from an earlier smoke run counted instead); its 2-epoch outputs land beside
    # the inputs on Drive (where the resume check and D4 would take them for real scores); it trains more than a few
    # epochs or another seed; or its short wall clock is left as the time check of the real runs
    jobs = []
    fake = _fake_driver(jobs, status="failed" if case == "driver_failed" else "ok",
                        plots={"ok": "ok", "driver_failed": None, "no_scores": "ok",
                               "plots_failed": "failed: TypeError('When passing handles and labels ...')"}[case],
                        write_scores=case in ("ok", "plots_failed"))
    ns = _run_cell_ns(tmp_path, fake)
    smoke = ns["SMOKE_DIR"]
    assert smoke.is_relative_to(ns["LOCAL"])
    smoke.mkdir(parents=True)
    np.savez(smoke / "node_scores_smoke.npz", input_sha256=np.array("old input"),  # an earlier smoke run's file
             curvgad_commit=np.array(CI.CURVGAD_COMMIT))
    inp = tmp_path / "eval" / "s44" / "curvgad" / "real.npz"
    inp.parent.mkdir(parents=True)
    inp.write_bytes(b"input")
    entry = ns["smoke_run"](inp)
    (job,) = jobs
    assert job["train_config"] == {**CI.TRAIN_CONFIG, "epochs": ns["SMOKE_EPOCHS"]} and ns["SMOKE_EPOCHS"] <= 3
    assert job["seed"] == 0 and job["input"] == str(inp)
    assert Path(job["out"]).parent == smoke and Path(job["log"]).parent == smoke
    assert not list(inp.parent.glob("*_out")) and sorted(p.name for p in inp.parent.iterdir()) == ["real.npz"]
    assert ns["LAST_WALL"]["s"] is None
    assert (entry["problems"] == []) == (case == "ok"), entry
    assert entry["status"] == ("failed" if case == "driver_failed" else "ok")
    assert entry["scores_written"] == (case in ("ok", "plots_failed")) and entry["matplotlib"] == "3.10.9"
    assert entry["n_nonfinite_scores"] == (0 if case in ("ok", "plots_failed") else None)
    # review I1: the smoke run's run log and stdout stay on local disk, which the release erases; a failed smoke run
    # carries their tails in its entry (written to the summary on Drive), so finding where it broke costs no rerun
    if case == "ok":
        assert not {"traceback", "plots_traceback", "stdout_tail"} & set(entry)
    else:
        assert "Epoch 0, Loss 0.7" in entry["stdout_tail"] and len(entry["stdout_tail"]) <= 3000
        assert ("driver boom" in (entry["traceback"] or "")) == (case == "driver_failed")
        assert ("fig.legend" in (entry["plots_traceback"] or "")) == (case == "plots_failed")


def _smoke_block():
    c8 = _cell_with("for inp in INPUTS:")
    tree = ast.parse(_runnable(c8))
    block = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "not CHECK_ONLY")
    return tree, block


def test_full_run_starts_with_the_smoke_run_and_stops_on_its_failure(tmp_path):
    # broken: the full run starts before (or without) the smoke run, starts although the smoke run failed, keeps no
    # record of the smoke run on Drive, smokes another input than the first one, or runs it in a check-only session
    tree, block = _smoke_block()
    body = tree.body
    empty = next(i for i, n in enumerate(body) if isinstance(n, ast.If) and ast.unparse(n.test) == "not INPUTS")
    loop = next(i for i, n in enumerate(body) if isinstance(n, ast.For) and ast.unparse(n.target) == "inp")
    assert empty < body.index(block) < loop
    code = compile(ast.Module(body=[block], type_ignores=[]), "55_curvgad cell 8 smoke", "exec")
    inputs = [tmp_path / "a.npz", tmp_path / "b.npz"]
    for problems in ([], ["plots failed: TypeError('When passing handles ...')"]):
        calls = []
        ns = {"CHECK_ONLY": False, "INPUTS": inputs, "SUMMARY": {"subsets": {}}, "json": json,
              "SUMMARY_PATH": tmp_path / f"summary_{len(problems)}.json",
              "smoke_run": lambda inp: calls.append(inp) or {"status": "ok", "problems": problems}}
        if problems:
            with pytest.raises(RuntimeError, match="smoke"):
                exec(code, ns)
        else:
            exec(code, ns)
        assert calls == [inputs[0]]
        assert json.loads(ns["SUMMARY_PATH"].read_text(encoding="utf-8"))["smoke"]["problems"] == problems
    ns = {"CHECK_ONLY": True, "smoke_run": lambda inp: pytest.fail("a check-only session runs no smoke run")}
    exec(code, ns)
