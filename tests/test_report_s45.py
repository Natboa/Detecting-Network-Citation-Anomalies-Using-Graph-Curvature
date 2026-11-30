"""S4.4/S4.5 Task 7: the planted-cartel evaluator, the real-track comparisons and the tables
(citecurv.eval.report_s45, citecurv.eval.report_s43.masked_view_records, citecurv.eval.ablation.tables;
plan docs/superpowers/plans/2026-11-29-s44-s45-baselines-and-cartels.md, Task 7 and its Design notes).

Every test below names, in a comment, what a broken implementation would do and so why the test can fail.
The fixtures are small hand-made realisations: natural events 0..399 (100 validation rows, 300 test rows),
planted rows after them, cartels of three members, scores written as run folders the way the pipeline does.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citecurv.eval import ablation as A
from citecurv.eval import report_s43 as R
from citecurv.eval import report_s45 as R45
from citecurv.eval.metrics import ranking_metrics

GROUPS2 = ("plain/blatant", "plain/moderate")
SCORE_COLS = ["event_id", "src_id", "dst_id", "t", "split", "cold_start", "total", "total_cold"]


def toy(r=0, *, n_cartels=6, same_ids=False, touch=True, cold_group=None, n_cold=0, seed=0):
    """One realisation. Natural rows 0..399; test rows 100..399, rows 390..399 cold. Cartel c (group
    GROUPS2[c % 2]) has members m<r>_<c>_0..2 and 5 planted rows (donors 0 and 1 cite member 2) at t 700 + c.
    touch: natural test rows 250 + 2c and 251 + 2c are made by member 0 of cartel c (natural events touching
    members). cold_group: that group's planted rows are cold (all of them, or the last n_cold of cartel 0 when
    n_cold > 0). Returns a dict with full / no_curvature scores, truth, cartels, labels, events, a control."""
    rng = np.random.default_rng(1000 + 17 * r + seed)
    n_val, n_test = 100, 300
    nat = np.arange(n_val + n_test, dtype=np.int64)
    t = np.r_[100 + np.arange(n_val), 300 + np.arange(n_test)].astype(np.int64)
    src = np.array([f"p{i % 120}" for i in nat], dtype=object)
    dst = np.array([f"q{i % 90}" for i in nat], dtype=object)
    split = np.r_[np.full(n_val, "val"), np.full(n_test, "test")].astype(object)
    cartels, prow = [], []
    pid = 100000 + r * 1000
    for c in range(n_cartels):
        cid = c + 1 if same_ids else r * 10000 + c + 1
        g = GROUPS2[c % 2]
        mem = [f"m{r}_{c}_{k}" for k in range(3)]
        for k, w in enumerate(mem):
            cartels.append({"work_id": w, "cartel_id": cid, "group": g, "role": "donor" if k < 2 else "recipient"})
        for j in range(5):
            prow.append((pid, mem[j % 2], mem[2], 700 + c, cid, g))
            pid += 1
        if touch:
            src[250 + 2 * c] = mem[0]
            src[251 + 2 * c] = mem[0]
    planted = pd.DataFrame(prow, columns=["event_id", "src_id", "dst_id", "t", "cartel_id", "group"])
    n_p = len(planted)
    ids = np.r_[nat, planted["event_id"].to_numpy()]
    is_p = np.r_[np.zeros(len(nat), bool), np.ones(n_p, bool)]
    cold = np.r_[np.zeros(len(nat) - 10, bool), np.ones(10, bool), np.zeros(n_p, bool)]
    if cold_group is not None:
        sel = (planted["group"] == cold_group).to_numpy()
        if n_cold:
            first = planted.index[(planted["cartel_id"] == planted.loc[sel, "cartel_id"].iloc[0])][-n_cold:]
            sel = planted.index.isin(first)
        cold[len(nat):] = sel
    ev = pd.DataFrame({"event_id": ids, "src_id": np.r_[src, planted["src_id"].to_numpy(dtype=object)],
                       "dst_id": np.r_[dst, planted["dst_id"].to_numpy(dtype=object)],
                       "t": np.r_[t, planted["t"].to_numpy()], "split": np.r_[split, np.full(n_p, "test", object)],
                       "cold_start": cold})
    lab = np.zeros(len(ids), dtype=np.int64)
    lab[[5, 25, 45, 65, 85]] = 1                      # validation positives
    lab[120 + 20 * np.arange(10)] = 1                 # natural test positives (retraction labels)
    labels = pd.DataFrame({"event_id": ids, "label": lab, "via_src": lab, "via_dst": 0})

    def scores(boost):
        tot = rng.normal(size=len(ids)) + boost * is_p
        tot[cold] = np.nan
        tc = np.where(cold, rng.normal(size=len(ids)) + boost * is_p, np.nan)
        return ev.assign(total=tot, total_cold=tc)

    ctl = rng.normal(size=len(ids)) - 1.5 * lab      # higher = less suspicious on validation: direction -1
    return {"r": r, "full": scores(2.0), "nocurv": scores(0.5), "events": ev[["event_id", "src_id", "dst_id", "t"]],
            "truth": planted[["event_id", "group", "cartel_id"]].astype({"cartel_id": np.int64}),
            "cartels": pd.DataFrame(cartels), "labels": labels,
            "control": pd.DataFrame({"event_id": ids, "score": ctl})}


def write_run(root, name, scores, *, method, seed=0, group="injection", level="inj0", r=0, test=None):
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(d / "scores.parquet")
    tags = {"group": group, "level": level, "injection_seed": r}
    (d / "metrics.json").write_text(json.dumps({"kind": "model", "method": method, "seed": seed, "tags": tags,
                                                "test": test}))
    return d


def scored_ids(scores):
    s = scores
    return s.loc[(s["split"] == "test") & ~s["cold_start"], "event_id"].to_numpy()


# ----------------------------------------------------------------------------- views


def test_group_view_drops_other_groups():
    # broken: other groups' planted rows kept as negatives (or counted as positives) of this group's view
    x = toy()
    v = R45.group_view(x["full"], x["truth"], x["labels"], "plain/blatant", part_rows=scored_ids(x["full"]),
                       col="total")
    tr = x["truth"]
    mine = set(tr.loc[tr["group"] == "plain/blatant", "event_id"])
    other = set(tr.loc[tr["group"] != "plain/blatant", "event_id"])
    assert set(v["event_id"]) & other == set()
    assert set(v.loc[v["y"] == 1, "event_id"]) == mine
    assert list(v.columns) == ["event_id", "score", "y"]


def test_group_view_drops_retraction_labelled_rows():
    # broken: retraction positives stay in the view as negatives of the planted truth
    x = toy()
    part = scored_ids(x["full"])
    v = R45.group_view(x["full"], x["truth"], x["labels"], "plain/moderate", part_rows=part, col="total")
    labelled = set(x["labels"].loc[x["labels"]["label"] == 1, "event_id"])
    assert set(v["event_id"]) & labelled == set()
    natural = [i for i in part if i < 100000]
    assert int((v["y"] == 0).sum()) == len(set(natural) - labelled)


def test_primary_view_keeps_in_slice_negatives_only():
    # broken: the in_slice mask ignored (primary == all) or also applied to the planted rows
    x = toy()
    slice_ids = {f"q{i}" for i in range(0, 90, 2)}  # members are not slice works here
    ins = R45.in_slice_mask(x["events"], slice_ids)
    part = scored_ids(x["full"])
    prim = R45.group_view(x["full"], x["truth"], x["labels"], "plain/blatant", part_rows=part, in_slice=ins,
                          col="total")
    allv = R45.group_view(x["full"], x["truth"], x["labels"], "plain/blatant", part_rows=part, col="total")
    neg = x["events"].set_index("event_id").loc[prim.loc[prim["y"] == 0, "event_id"], "dst_id"]
    assert neg.isin(slice_ids).all()
    assert (prim["y"] == 1).sum() == (allv["y"] == 1).sum() == 15
    assert (prim["y"] == 0).sum() < (allv["y"] == 0).sum()


def test_recall_at_n_on_a_toy_ranking():
    # broken: recall at a fixed k, or k not equal to the view's scored planted rows
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    y = np.array([1, 0, 1, 1, 1, 0])
    got = R45.recall_at_n(s, y)
    assert got["k"] == 4 and got["found"] == 3 and got["recall"] == pytest.approx(0.75)


def test_recall_skips_a_view_without_scored_positives(tmp_path):
    # broken: a view whose planted rows are all cold gives recall 0 (or raises) instead of a skip with n_pos 0
    x = toy(cold_group="plain/moderate")
    d = write_run(tmp_path, "full_0", x["full"], method="full")
    rec = R45.injection_record("full", "model", None, x["truth"], x["labels"], d, injection_seed=0,
                               snapshot="stream")
    v = rec["groups"]["plain/moderate"]["views"]["all"]
    assert v["n_pos"] == 0 and v["test"] is None
    assert v["recall_at_n"]["k"] == 0 and v["recall_at_n"]["recall"] is None and "note" in v["recall_at_n"]
    assert rec["groups"]["plain/moderate"]["short"] is True
    b = rec["groups"]["plain/blatant"]["views"]["all"]
    assert b["n_pos"] == 15 and b["recall_at_n"]["k"] == 15


def test_cold_planted_rows_are_counted_not_ranked(tmp_path):
    # broken: cold planted rows ranked in the main view (by a NaN total) or not counted at all
    x = toy(cold_group="plain/blatant", n_cold=3)
    d = write_run(tmp_path, "full_0", x["full"], method="full")
    rec = R45.injection_record("full", "model", None, x["truth"], x["labels"], d, injection_seed=0,
                               snapshot="stream")
    g = rec["groups"]["plain/blatant"]
    assert g["n_planted"] == 15 and g["n_pos_cold"] == 3 and g["n_pos_scored"] == 12
    assert g["views"]["all"]["n_pos"] == 12
    assert g["cold"]["all"]["n_pos"] == 3          # ranked on the total_cold line, among the cold test rows
    assert g["cold"]["all"]["n"] == 3 + 10
    ctl = R45.injection_record("dst_age", "control", x["control"], x["truth"], x["labels"], d, injection_seed=0,
                               snapshot="t<=T_END")
    assert "cold" not in ctl["groups"]["plain/blatant"]


# ----------------------------------------------------------------------------- families


def test_nan_rules_follow_the_method_family(tmp_path):
    # broken: NaN kept (rows dropped later, so the interval rows differ from the headline rows), NaN filled on
    # the wrong side of the sign, or a baseline NaN silently accepted
    x = toy()
    full = x["full"]
    frame = x["control"].copy()
    frame.loc[frame.index[::7], "score"] = np.nan
    c = R45.as_scores_frame(full, frame, sign=-1, nan_rule="last")
    assert list(c.columns) == ["event_id", "split", "cold_start", "total", "total_cold"]
    assert (c["event_id"].to_numpy() == full["event_id"].to_numpy()).all() and c["total_cold"].isna().all()
    nan = frame["score"].isna().to_numpy()
    fin = c["total"].to_numpy()[~nan]
    assert np.allclose(fin, -frame["score"].to_numpy()[~nan])
    assert (c["total"].to_numpy()[nan] < fin.min()).all()        # last after the sign
    t1 = R45.as_scores_frame(full, frame, sign=1, nan_rule="neutral", neutral=0.3)
    assert np.allclose(t1["total"].to_numpy()[nan], 0.3)
    with pytest.raises(ValueError, match="neutral"):
        R45.as_scores_frame(full, frame, sign=1, nan_rule="neutral")
    with pytest.raises(ValueError, match="NaN"):
        R45.as_scores_frame(full, frame, sign=1, nan_rule="none")
    missing = x["control"][x["control"]["event_id"] != scored_ids(full)[0]]
    with pytest.raises(ValueError, match="scored test rows"):
        R45.as_scores_frame(full, missing, sign=1, nan_rule="none")
    ok = R45.as_scores_frame(full, x["control"], sign=1, nan_rule="none")
    assert np.allclose(ok["total"].to_numpy(), x["control"]["score"].to_numpy())
    # the family's sign comes from the retraction validation rows
    d = write_run(tmp_path, "full_0", full, method="full")
    rec = R45.injection_record("dst_age", "control", frame, x["truth"], x["labels"], d, injection_seed=0,
                               snapshot="t<=T_END")
    assert rec["direction"] == -1
    v = rec["groups"]["plain/blatant"]["views"]["all"]
    assert v["n_nan"] == int(np.isnan(R45._frame_series(frame).reindex(
        R45.group_view(full, x["truth"], x["labels"], "plain/blatant", part_rows=scored_ids(full),
                       col="total")["event_id"]).to_numpy()).sum())
    assert v["orientation_reading"]["auroc"] >= 0.5 and "planted truth" in v["orientation_reading"]["note"]
    with pytest.raises(ValueError, match="NaN"):
        R45.injection_record("xgboost", "baseline", frame, x["truth"], x["labels"], d, injection_seed=0,
                             snapshot="t<=T_END")


# ----------------------------------------------------------------------------- the cartel bootstrap


def _delta_inputs(xs):
    return ({x["r"]: (x["full"], x["nocurv"]) for x in xs}, {x["r"]: x["truth"] for x in xs},
            {x["r"]: x["cartels"] for x in xs}, {x["r"]: x["events"] for x in xs})


def test_cartel_delta_never_drops_all_negatives(monkeypatch):
    # broken: negatives that touch no member resampled (or weighted 0 when no cartel is drawn), so a draw can
    # lose every negative and AUROC turns NaN
    xs = [toy(r, touch=False) for r in range(3)]
    pairs, truth, members, events = _delta_inputs(xs)
    calls = []

    class Rec(R45._Ranked):
        def metrics(self, w=None):
            calls.append((self.y.copy(), None if w is None else np.asarray(w, float)[self.order]))
            return super().metrics(w)

    monkeypatch.setattr(R45, "_Ranked", Rec)
    labels = xs[0]["labels"]
    res = R45.cartel_delta(pairs, truth, members, labels, events_by_r=events, n_draws=40, seed=1)
    out = res["plain/blatant"]["all"]
    assert out["n_clusters"] == 9 and np.isfinite(out["auroc"]["lo"]) and np.isfinite(out["auroc"]["hi"])
    weighted = [(y, w) for y, w in calls if w is not None]
    assert weighted
    for y, w in weighted:
        assert (w[y == 0] == 1.0).all()          # every negative keeps weight 1 in every draw


def test_cartel_clusters_hold_members_natural_events(monkeypatch):
    # broken: natural events touching a member left at weight 1 (only planted rows resampled), or a citing and a
    # cited member of two cartels assigned to the cited paper's cartel
    x = toy(n_cartels=10)  # cartel c has id c + 1; odd c are plain/moderate; rows 250 + 2c, 251 + 2c cite from c
    ev = x["events"].copy()
    ev.loc[ev["event_id"] == 252, "dst_id"] = "m0_3_2"      # citing member of c = 1, cited member of c = 3
    ev.loc[ev["event_id"] == 301, "dst_id"] = "m0_1_2"      # a natural row citing a member of c = 1
    ev.loc[ev["event_id"] == 302, "dst_id"] = "m0_0_2"      # citing a member of c = 0 (plain/blatant)
    part = scored_ids(x["full"])
    v = R45.group_view(x["full"], x["truth"], x["labels"], "plain/moderate", part_rows=part, col="total")
    cl = R45.cartel_clusters(v["event_id"], x["truth"], x["cartels"], ev, "plain/moderate")
    tr = x["truth"].set_index("event_id")["cartel_id"]
    pos = v.loc[v["y"] == 1, "event_id"]
    assert (cl.reindex(pos).to_numpy() == tr.reindex(pos).to_numpy()).all()
    assert cl[252] == 2 and cl[253] == 2 and cl[256] == 4    # the citing paper's cartel wins
    assert cl[301] == 2                                      # a cited member pulls the row into its cartel
    assert np.isnan(cl[250]) and np.isnan(cl[302])           # cartels of another group: weight 1 here
    touched = {250 + k for k in range(20)} | {301, 302}
    other = v.loc[(v["y"] == 0) & ~v["event_id"].isin(touched), "event_id"]
    assert cl.reindex(other).isna().all()
    # in every draw the natural rows of a cartel carry that cartel's weight
    calls = []

    class Rec(R45._Ranked):
        def __init__(self, score, y):
            super().__init__(score, y)
            self.y0 = np.asarray(y, float)

        def metrics(self, w=None):
            calls.append((self.y0, None if w is None else np.asarray(w, float)))
            return super().metrics(w)

    monkeypatch.setattr(R45, "_Ranked", Rec)
    R45.cartel_delta({0: (x["full"], x["nocurv"])}, {0: x["truth"]}, {0: x["cartels"]}, x["labels"],
                     events_by_r={0: ev}, n_draws=15, seed=2)
    codes = cl.to_numpy()
    hit = 0
    for y0, w in calls:
        if w is None or len(y0) != len(v) or not np.array_equal(y0, v["y"].to_numpy(float)):
            continue
        hit += 1
        for c in np.unique(codes[np.isfinite(codes)]):
            assert len(set(w[codes == c])) == 1
        assert (w[~np.isfinite(codes)] == 1.0).all()
    assert hit >= 15


def test_same_cartel_id_in_two_realisations_are_two_clusters():
    # broken: clusters keyed by cartel_id alone, so cartel 1 of r = 0 and cartel 1 of r = 1 merge
    xs = [toy(r, same_ids=True) for r in range(2)]
    pairs, truth, members, events = _delta_inputs(xs)
    res = R45.cartel_delta(pairs, truth, members, xs[0]["labels"], events_by_r=events, n_draws=10)
    assert res["plain/blatant"]["all"]["n_clusters"] == 6


# ----------------------------------------------------------------------------- per paper and confounds


def test_paper_reading_bins_by_event_count(tmp_path):
    # broken: members compared with every non-member (the 0-score single-event papers then lift the AUROC above
    # 0.5), or retraction-labelled papers kept among the non-members
    rows = []
    eid = 0

    def add(src, dst, score, t=500, split="test", label=0):
        nonlocal eid
        rows.append((eid, src, dst, t, split, False, score, np.nan, label))
        eid += 1

    for p in ("M1", "M2", "H1", "H2", "H3", "H4"):
        for k in range(16):
            add(p, f"D{p}{k}", 5.0)
    for k in range(16):
        add("X", f"DX{k}", 0.0, label=1 if k == 0 else 0)  # X is retraction-labelled
    for k in range(20):
        add(f"L{k}", f"DL{k}", 0.0)
    for k in range(5):
        add("V", f"DV{k}", 0.0, split="val")
    planted_ids = []
    for k in range(5):
        planted_ids.append(10000 + k)
        rows.append((10000 + k, "M1", "M2", 600, "test", False, 5.0, np.nan, 0))
    df = pd.DataFrame(rows, columns=SCORE_COLS + ["label"])
    labels = df[["event_id", "label"]].assign(via_src=df["label"], via_dst=0)
    d = write_run(tmp_path, "full_0", df.drop(columns="label"), method="full")
    truth = pd.DataFrame({"event_id": planted_ids, "group": "plain/blatant", "cartel_id": 7})
    cartels = pd.DataFrame({"work_id": ["M1", "M2"], "cartel_id": 7, "group": "plain/blatant"})
    rec = R45.paper_records("full", "model", None, truth, cartels, labels, d, injection_seed=0, snapshot="stream",
                            n_perm=20)
    g = rec["groups"]["plain/blatant"]["all"]
    assert g["auroc_bin_matched"] == pytest.approx(0.5)
    assert g["pooled"]["auroc"] > 0.5 and g["max"]["note"] == "count-biased"
    bins = {b["bin"]: b for b in g["bins"]}
    assert bins["16+"]["n_members"] == 2 and bins["16+"]["n_nonmembers"] == 4
    assert bins["1"]["n_members"] == 0
    assert g["n_labelled_excluded"] == 1
    assert g["null"]["n_perm"] == 20 and rec["kind"] == "report"


def test_null_pairs_avoid_every_cartel():
    # broken: v' drawn among cartel members, from another field, after t, or repeating an existing citation
    works = pd.DataFrame({"work_id": [f"W{i}" for i in range(10)] + ["M", "B45", "U"],
                          "pub_date": [str(pd.Timestamp("1970-01-01") + pd.Timedelta(days=10 * i))[:10]
                                       for i in range(10)] + ["1970-02-15", "1970-02-15", "1970-04-01"],
                          "field": ["A"] * 10 + ["A", "B", "A"]})
    planted = pd.DataFrame({"event_id": [900, 901], "src_id": ["U", "U"], "dst_id": ["M", "W2"], "t": [100, 100]})
    events = pd.DataFrame({"event_id": [1], "src_id": ["U"], "dst_id": ["W3"], "t": [90]})
    exclude = {"M", "W4", "W5", "U", "W2"}
    out = R45.null_pairs(planted, works, exclude=exclude, events=events, seed=0)
    assert list(out["event_id"]) == [900, 901]
    got = out.set_index("event_id")["dst_id"]
    assert got[900] == "W6"               # W3 (same gap) is an existing citation of U; W4, W5 are members
    assert not set(out["dst_id"].dropna()) & exclude
    assert "B45" not in set(out["dst_id"])  # another field, although its day equals M's
    assert got[901] == "W1"               # W1 and W3 are 10 days from W2; U already cites W3
    assert (out["age_gap_days"] == [15, 10]).all()


# ----------------------------------------------------------------------------- the real track


def real_runs(tmp_path, seeds=(0, 1)):
    """Two full seeds on one natural stream; metrics.json test = ranking_metrics on the scored test rows."""
    x = toy(touch=False)
    nat = x["full"][x["full"]["event_id"] < 100000].reset_index(drop=True)
    labels = x["labels"][x["labels"]["event_id"] < 100000]
    rng = np.random.default_rng(5)
    dirs = []
    for s in seeds:
        sc = nat.copy()
        sc["total"] = np.where(sc["cold_start"], np.nan, rng.normal(size=len(sc)) + 0.8 * labels["label"].to_numpy())
        keep = (sc["split"] == "test") & ~sc["cold_start"]
        y = labels.set_index("event_id")["label"].reindex(sc.loc[keep, "event_id"]).to_numpy()
        test = ranking_metrics(sc.loc[keep, "total"].to_numpy(), y)
        dirs.append(write_run(tmp_path / "real", f"full_{s}", sc, method="full", seed=s, group="matrix",
                              level="real", test=test))
    ctl = x["control"][x["control"]["event_id"] < 100000].reset_index(drop=True)
    return dirs, labels, ctl


def test_masked_views_for_a_baseline_frame(tmp_path):
    # broken: the frame's own rows used instead of the full run's scored test rows, or an unprocessed frame
    # with NaN accepted
    dirs, labels, ctl = real_runs(tmp_path)
    sc = pd.read_parquet(dirs[0] / "scores.parquet")
    filled = R45.as_scores_frame(sc, ctl, sign=1, nan_rule="none")
    keep = pd.Series(sc["event_id"].to_numpy() % 3 != 0, index=sc["event_id"].to_numpy())
    rec = R.masked_view_records(dirs[0], labels, {"thirds": keep}, frame=filled, method="xgboost")[0]
    rows = sc[(sc["split"] == "test") & ~sc["cold_start"]]
    k = keep.reindex(rows["event_id"]).to_numpy()
    y = labels.set_index("event_id")["label"].reindex(rows["event_id"]).to_numpy()
    want = ranking_metrics(ctl.set_index("event_id")["score"].reindex(rows["event_id"]).to_numpy()[k], y[k])
    assert rec["method"] == "xgboost" and rec["mask"] == "thirds" and rec["n_dropped"] == int((~k).sum())
    assert rec["test"]["auroc"] == pytest.approx(want["auroc"], abs=1e-12)
    assert rec["seed"] == 0 and rec["tags"]["group"] == "masked_view"
    bad = ctl.copy()
    bad.loc[bad["event_id"] == rows["event_id"].iloc[0], "score"] = np.nan
    with pytest.raises(ValueError, match="as_scores_frame"):
        R.masked_view_records(dirs[0], labels, {"thirds": keep}, frame=bad, method="xgboost")


def test_baseline_interval_delta_equals_table_delta(tmp_path):
    # broken: the control frame passed raw, so the interval drops its NaN rows and its delta differs from the
    # difference of the two headline records (control NaN last on every scored row)
    dirs, labels, ctl = real_runs(tmp_path)
    ctl = ctl.copy()
    rng = np.random.default_rng(3)
    ctl.loc[rng.choice(len(ctl), size=len(ctl) // 10, replace=False), "score"] = np.nan
    recs = R45.real_track_records(dirs, {"dst_age": {"frame": ctl, "family": "control"}}, labels, {}, None,
                                  compare=("dst_age",), n_draws=20)
    for d in dirs:
        m = json.loads((d / "metrics.json").read_text())
        head = R.control_records(d, {"dst_age": ctl}, labels)[0]
        iv = [r for r in recs if r["tags"]["group"] == "interval" and r["seed"] == m["seed"]
              and r["view"] == "scored:auroc"]
        assert len(iv) == 1 and iv[0]["comparison"] == ["full", "dst_age"] and iv[0]["family"] == "control"
        assert abs(iv[0]["per_seed"][0] - (m["test"]["auroc"] - head["test"]["auroc"])) <= 1e-12
        fin = [r for r in recs if r["tags"]["group"] == "interval" and r["seed"] == m["seed"]
               and r["view"] == "scored_finite:auroc"]
        assert len(fin) == 1 and fin[0]["n_nan"] == iv[0]["n_nan"] > 0
        assert abs(fin[0]["delta"] - iv[0]["delta"]) > 1e-9
    pooled = [r for r in recs if r["tags"]["group"] == "interval" and r["seed"] == -1 and r["view"] == "scored:auroc"]
    assert len(pooled) == 1 and len(pooled[0]["per_seed"]) == 2


# ----------------------------------------------------------------------------- the runner and the tables


def realisation_folder(root, x):
    r = x["r"]
    pdir = root / f"inj{r}"
    pdir.mkdir(parents=True, exist_ok=True)
    x["truth"].to_parquet(pdir / "truth.parquet")
    x["cartels"].to_parquet(pdir / "cartels.parquet")
    for name, key in (("full", "full"), ("no_curvature", "nocurv")):
        write_run(pdir, f"{name}_0", x[key], method=name, level=f"inj{r}", r=r)
    x["control"].to_parquet(pdir / "dst_age.parquet")
    cos = pd.DataFrame({"event_id": x["events"]["event_id"],
                        "cosine": np.random.default_rng(r).uniform(size=len(x["events"]))})
    cos.to_parquet(pdir / "cosine.parquet")
    ov = pd.DataFrame({"event_id": x["events"]["event_id"],
                       "overlap": np.random.default_rng(r + 9).uniform(size=len(x["events"]))})
    ov.to_parquet(pdir / "coupling.parquet")
    return {"r": r, "planted": str(pdir), "runs": str(pdir / "runs"), "snapshot": "t<=T_END",
            "frames": {"dst_age": {"path": str(pdir / "dst_age.parquet"), "family": "control"}},
            "cosine": str(pdir / "cosine.parquet"), "coupling": str(pdir / "coupling.parquet")}


def report_spec(tmp_path, xs):
    labels = xs[0]["labels"]
    labels.to_parquet(tmp_path / "labels.parquet")
    works = pd.DataFrame({"work_id": sorted(set(xs[0]["events"]["dst_id"]) | set(xs[0]["events"]["src_id"])
                                            | {w for x in xs for w in x["cartels"]["work_id"]}), "field": "F"})
    works["pub_date"] = "1970-01-02"
    works.to_parquet(tmp_path / "works.parquet")
    dirs, rlabels, ctl = real_runs(tmp_path)
    rlabels.to_parquet(tmp_path / "rlabels.parquet")
    ctl.to_parquet(tmp_path / "rctl.parquet")
    pd.DataFrame({"event_id": rlabels["event_id"], "keep": rlabels["event_id"] % 2 == 0}).to_parquet(
        tmp_path / "mask_even.parquet")
    return {"out": str(tmp_path / "s45"), "labels": str(tmp_path / "labels.parquet"),
            "works": str(tmp_path / "works.parquet"), "n_draws": 10, "n_perm": 5,
            "realisations": [realisation_folder(tmp_path / "s45", x) for x in xs],
            "deltas": [["full", "no_curvature"], ["full", "dst_age"]],
            "real": {"full_dirs": [str(d) for d in dirs], "labels": str(tmp_path / "rlabels.parquet"),
                     "frames": {"dst_age": {"path": str(tmp_path / "rctl.parquet"), "family": "control"}},
                     "masks": {"even": str(tmp_path / "mask_even.parquet")}, "compare": ["dst_age"]}}


def test_report_records_are_reused_on_rerun(tmp_path, monkeypatch):
    # broken: a rerun recomputes every record (no emit/reuse), or reuses under unstable names
    xs = [toy(r, n_cartels=10) for r in range(2)]
    spec = report_spec(tmp_path, xs)
    recs = R45.run_report(spec)
    groups = {r["tags"]["group"] for r in recs}
    assert {"injection", "injection_delta", "injection_papers", "injection_confounds", "masked_view",
            "interval"} <= groups
    assert any(r["kind"] == "injection" and r["method"] == "dst_age" for r in recs)
    assert (tmp_path / "s45" / "runs" / "full_inj0" / "metrics.json").is_file()

    def boom(*a, **k):
        raise AssertionError("recomputed")

    for name in ("injection_record", "cartel_delta", "paper_records", "confound_readings",
                 "paired_paper_bootstrap_both", "masked_view_records"):
        monkeypatch.setattr(R45, name, boom)
    again = R45.run_report(spec)
    key = lambda r: (r["tags"]["group"], r["method"], r.get("view") or "", r.get("mask") or "", r["seed"],
                     r["tags"].get("level", ""))
    assert sorted(map(key, again)) == sorted(map(key, recs))


def s43_rec(method, seed, ap, auroc, *, kind="model", level="real", group=None, **extra):
    tags = {"level": level}
    if group:
        tags["group"] = group
    test = {"n": 1000, "n_pos": 20, "auroc": auroc, "ap": ap, "p_at_100": 0.05, "found_at_100": 5,
            "p_at_1000": 0.01, "found_at_1000": 10}
    return {"kind": kind, "method": method, "seed": seed, "tags": tags, "test": test, "config_hash": "abc",
            "data_hash": f"d{seed}", "test_n_pos_all": 25, **extra}


def test_tables_with_three_injected_realisations(tmp_path):
    # broken: injection, base or capped runs (or the cold2 cells) leak into the S4.3 main / ablation tables, a
    # new table raises, a baseline interval lands among the ablation intervals, or the bundle drops a field
    s43 = [s43_rec("full", 0, 0.30, 0.70), s43_rec("full", 1, 0.32, 0.71), s43_rec("no_curvature", 0, 0.25, 0.66),
           s43_rec("no_curvature", 1, 0.26, 0.67), s43_rec("forman_only", 0, 0.29, 0.69),
           s43_rec("forman_only", 1, 0.30, 0.70)]
    ivl = R.interval_record(("full", "no_curvature"), "scored:auroc",
                            {"delta": 0.04, "lo": 0.01, "hi": 0.07, "per_key": {"src": {"lo": 0.01, "hi": 0.07}},
                             "n_pos": 20, "per_seed": [0.04]}, -1, [])
    extra = [s43_rec("full_cold2", 0, 0.30, 0.70), s43_rec("xgboost", 0, 0.10, 0.60, kind="baseline")]
    xs = [toy(r, n_cartels=10) for r in range(3)]
    inj = []
    for x in xs:
        r = x["r"]
        d = write_run(tmp_path / f"inj{r}", "full_0", x["full"], method="full", level=f"inj{r}", r=r)
        inj.append(s43_rec("full", 0, 0.01, 0.5, level=f"inj{r}", group="injection", injection_seed=r))
        inj.append(R45.injection_record("full", "model", None, x["truth"], x["labels"], d, injection_seed=r,
                                        snapshot="stream"))
        inj.append(R45.injection_record("dst_age", "control", x["control"], x["truth"], x["labels"], d,
                                        injection_seed=r, snapshot="t<=T_END"))
        inj.append(R45.paper_records("full", "model", None, x["truth"], x["cartels"], x["labels"], d,
                                     injection_seed=r, snapshot="stream", n_perm=5))
        cos = pd.DataFrame({"event_id": x["events"]["event_id"], "cosine": np.linspace(0, 1, len(x["events"]))})
        ov = pd.DataFrame({"event_id": x["events"]["event_id"], "overlap": np.linspace(1, 0, len(x["events"]))})
        nul = pd.DataFrame({"event_id": x["truth"]["event_id"], "overlap": 0.2})
        inj.append(R45.confound_readings(x["full"], x["nocurv"], x["truth"], x["labels"], injection_seed=r,
                                         cosine=cos, coupling=ov, null_overlap=nul, min_per_bin=5))
    pairs, truth, members, events = _delta_inputs(xs)
    res = R45.cartel_delta(pairs, truth, members, xs[0]["labels"], events_by_r=events, n_draws=10)
    inj.append(R45.delta_record(("full", "no_curvature"), "scored", res, realisations=[0, 1, 2]))
    base = [s43_rec("full", 0, 0.30, 0.70, level="base", group="injection_base",
                    gates={"injected_calibration": {"status": "PASS", "value": {"differs": []}, "rule": "equal"}})]
    capped = [{"kind": "baseline", "method": "dominant", "seed": 0,
               "tags": {"group": "capped", "track": "real", "level": "real"},
               "test": {"n": 1000, "n_pos": 200, "auroc": 0.55, "ap": 0.25, "p_at_100": 0.3, "found_at_100": 30},
               "reweighted": {"ap": 0.01, "p_at_100": 0.02}, "base_rate": 0.002, "status": "ok"}]
    dirs, labels, ctl = real_runs(tmp_path)
    real = R45.real_track_records(dirs, {"dst_age": {"frame": ctl, "family": "control"}}, labels, {}, None,
                                  compare=("dst_age",), n_draws=10)
    real += R.control_records(dirs[0], {"dst_age": ctl}, labels)  # an S4.3-style control record (controls table)
    t_s43 = A.tables(s43 + [ivl])
    allrecs = s43 + [ivl] + extra + inj + base + capped + real
    t = A.tables(allrecs)
    main = t["main"]
    pd.testing.assert_frame_equal(main[~main["method"].isin(["xgboost", "dst_age"])].reset_index(drop=True),
                                  t_s43["main"].reset_index(drop=True))
    assert {"xgboost", "dst_age"} <= set(main["method"])         # baseline and control rows added
    assert len(t["controls"]) == 1
    pd.testing.assert_frame_equal(t["ablation"].reset_index(drop=True), t_s43["ablation"].reset_index(drop=True))
    assert set(main["group"]) == {"matrix"} and "full_cold2" not in set(t["ablation"]["method"])
    assert set(t["ablation_intervals"]["comparison"]) == {"full - no_curvature"}
    assert set(t["baseline_intervals"]["comparison"]) == {"full - dst_age"}
    im = t["injection_main"]
    assert set(im["method"]) == {"full", "dst_age"} and set(im["cartel group"]) == set(GROUPS2)
    assert set(im[im["method"] == "full"]["realisations"]) == {3}
    assert not t["injection_delta"].empty and not t["injection_papers"].empty
    assert not t["injection_confounds"].empty and len(t["capped"]) == 1
    assert "injection_base" in set(t["gates"]["group"])
    # the bundle round-trips every table
    folder = tmp_path / "records"
    for i, rr in enumerate(allrecs):
        A.write_run(folder / "runs" / f"r{i:03d}", rr)
    t_folder = A.tables(folder)
    A.write_bundle(A.load_records(folder), tmp_path / "b.jsonl")
    t_bundle = A.tables(tmp_path / "b.jsonl")
    assert set(t_folder) == set(t_bundle)
    for name in t_folder:
        pd.testing.assert_frame_equal(t_folder[name].reset_index(drop=True), t_bundle[name].reset_index(drop=True),
                                      obj=name)
    for name in ("ablation_intervals", "controls", "baseline_intervals", "injection_main", "capped"):
        assert name in t_bundle
    # several sources on the command line
    half = len(allrecs) // 2
    for i, rr in enumerate(allrecs):
        A.write_run(tmp_path / ("one" if i < half else "two") / "runs" / f"r{i:03d}", rr)
    out = tmp_path / "tables"
    assert A.main(["--tables", str(tmp_path / "one"), str(tmp_path / "two"), "--out", str(out)]) == 0
    assert (out / "injection_main.csv").is_file() and (out / "baseline_intervals.csv").is_file()
    md = (out / "tables.md").read_text(encoding="utf-8")
    assert "Planted cartels" in md and "Baseline intervals" in md
    one = A.tables(tmp_path / "one")
    assert len(one["runs"]) + len(A.tables(tmp_path / "two")["runs"]) == len(t["runs"])


def test_report_recomputes_a_record_whose_inputs_changed(tmp_path, monkeypatch):
    # broken (final review I3): a record is reused by name although a file it read changed since (a realisation
    # rerun on another host), so the tables mix the old run's record with the new run's
    xs = [toy(r, n_cartels=10) for r in range(2)]
    spec = report_spec(tmp_path, xs)
    R45.run_report(spec)
    full0 = Path(spec["realisations"][0]["runs"]) / "full_0" / "scores.parquet"
    s = pd.read_parquet(full0)
    s["total"] = s["total"] + 1e-6  # the same ranking, another file
    s.to_parquet(full0, index=False)
    seen = []
    real = R45.injection_record

    def spy(*a, **k):
        seen.append(str(a[5]))  # run_dir
        return real(*a, **k)

    monkeypatch.setattr(R45, "injection_record", spy)
    R45.run_report(spec)
    r0, r1 = (str(Path(z["runs"])) for z in spec["realisations"])
    assert seen and all(d.startswith(r0) for d in seen)
    assert not any(d.startswith(r1) for d in seen)


def test_report_child_beats_when_the_spec_names_a_heartbeat(tmp_path):
    # broken (final review I2): the report child never calls child_setup, so it keeps the kernel's lowered
    # oom_score_adj and gives the runner no heartbeat to judge
    xs = [toy(0, n_cartels=10)]
    spec = report_spec(tmp_path, xs)
    spec["heartbeat"] = str(tmp_path / "hb_report.json")
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    assert R45.main([str(sp)]) == 0
    beat = json.loads((tmp_path / "hb_report.json").read_text())
    assert beat["phase"] == "done"
