"""Planted cartel groups on one stream (citecurv.eval.inject_run; plan 2026-11-29 S4.4/S4.5, Task 3).

A synthetic stream shaped like the full run: papers of 2015 to 2023, cutoff 2023-03-30, so the test period is
about 276 days and every preset window (365 to 1460 days) is longer than it (G21 scales them).
"""

import numpy as np
import pandas as pd
import pytest

from citecurv.curvature.overlap import reference_overlap
from citecurv.curvature.screen import forman_screen
from citecurv.data.cited import prior_citation_counts
from citecurv.data.synthetic import generate_citation_stream
from citecurv.eval import inject_run as IR
from citecurv.eval.inject import inject_cartel

CUTOFF = int((pd.Timestamp("2023-03-30") - pd.Timestamp("1970-01-01")).days)


def _days(dates):
    return (pd.to_datetime(dates) - pd.Timestamp("1970-01-01")).dt.days.to_numpy()


@pytest.fixture(scope="module")
def stream():
    s = generate_citation_stream(n_works=9000, n_fields=3, years=(2015, 2023), refs_mean=8, emb_dim=8, seed=11)
    works, events = s["works"].copy(), s["events"][["event_id", "src_id", "dst_id", "t"]].copy()
    # a dated, same-field slice work that is not a node (no event touches it): it must never be planted
    lonely = works.iloc[[100]].copy()
    lonely["work_id"] = "LONELY"
    lonely["pub_date"] = "2018-06-01"
    works = pd.concat([works, lonely], ignore_index=True)
    node_ids = set(events["src_id"]) | set(events["dst_id"])
    # retraction-style labels: every reference of two citing papers of 2022
    citing = events.loc[(events["t"] > CUTOFF - 400) & (events["t"] < CUTOFF - 30), "src_id"].unique()[:2]
    labels = pd.DataFrame({"event_id": events["event_id"], "label": events["src_id"].isin(citing).astype(int)})
    pos = labels["label"].to_numpy() == 1
    exclude = set(events.loc[pos, "src_id"]) | set(events.loc[pos, "dst_id"])
    # context rows: reference lists of cited-only works (ids above every event id, as build_context gives them)
    rng = np.random.default_rng(3)
    some = events["dst_id"].drop_duplicates().sample(60, random_state=1).to_numpy()
    ctx = pd.DataFrame({"src_id": [f"CX{i}" for i in range(60)], "dst_id": some,
                        "t": rng.integers(CUTOFF - 3000, CUTOFF - 1000, 60)})
    ctx["event_id"] = np.arange(len(ctx)) + int(events["event_id"].max()) + 1
    ctx = ctx[["event_id", "src_id", "dst_id", "t"]]
    return {"works": works, "events": events, "node_ids": node_ids, "labels": labels, "exclude": exclude,
            "context": ctx}


def _plant(st, r=0, **kw):
    kw.setdefault("n_cartels", 2)
    kw.setdefault("min_scored", 0)
    return IR.plant_groups(st["events"], st["works"], CUTOFF, r, node_ids=st["node_ids"], exclude_ids=st["exclude"],
                           context_max_id=int(st["context"]["event_id"].max()), **kw)


@pytest.fixture(scope="module")
def planted(stream):
    return _plant(stream)


def _planted_rows(p):
    return p.events[p.events["event_id"].isin(p.truth["event_id"])]


def test_plant_groups_puts_every_event_after_the_cutoff(stream, planted):
    rows = _planted_rows(planted)
    assert len(rows) == len(planted.truth) > 0
    assert (rows["t"] > CUTOFF).all()
    natural = planted.events[~planted.events["event_id"].isin(planted.truth["event_id"])]
    pd.testing.assert_frame_equal(natural.sort_values("event_id").reset_index(drop=True),
                                  stream["events"].sort_values("event_id").reset_index(drop=True))
    assert set(planted.truth["group"]) == {f"{k}/{lv}" for k, lv in IR.GROUPS}


def test_groups_are_disjoint(planted):
    c = planted.cartels
    assert c["work_id"].is_unique  # no work in two cartels, hence in two groups
    rows = _planted_rows(planted)
    pairs = set(zip(rows["src_id"], rows["dst_id"]))
    assert len(pairs) == len(rows)  # no planted pair repeats
    natural = planted.events[~planted.events["event_id"].isin(planted.truth["event_id"])]
    assert not pairs & set(zip(natural["src_id"], natural["dst_id"]))


def test_realisations_share_no_member(stream, planted):
    p1 = IR.plant_groups(
        stream["events"], stream["works"], CUTOFF, 1, node_ids=stream["node_ids"],
        exclude_ids=stream["exclude"] | planted.members, context_max_id=int(stream["context"]["event_id"].max()),
        n_cartels=2, min_scored=0)
    assert not set(p1.members) & set(planted.members)


def test_members_avoid_labelled_papers_and_non_nodes(stream, planted):
    m = set(planted.members)
    assert m <= stream["node_ids"]
    assert not m & stream["exclude"]
    assert "LONELY" not in m


def test_planted_endpoints_are_nodes(stream, planted):
    rows = _planted_rows(planted)
    assert set(rows["src_id"]) | set(rows["dst_id"]) <= stream["node_ids"]


def test_planted_ids_avoid_context_rows(stream, planted):
    top = max(int(stream["events"]["event_id"].max()), int(stream["context"]["event_id"].max()))
    assert planted.truth["event_id"].min() == top + 1 == planted.meta["id_base"]
    assert planted.events["event_id"].is_unique and planted.truth["event_id"].is_unique


def test_planted_ids_differ_across_realisations(stream, planted):
    p2 = IR.plant_groups(stream["events"], stream["works"], CUTOFF, 2, node_ids=stream["node_ids"],
                         exclude_ids=stream["exclude"] | planted.members,
                         context_max_id=int(stream["context"]["event_id"].max()), n_cartels=2, min_scored=0)
    assert not set(p2.truth["event_id"]) & set(planted.truth["event_id"])
    assert not set(p2.truth["cartel_id"]) & set(planted.truth["cartel_id"])


def test_injected_stream_screens_with_context(stream, planted):
    ctx = stream["context"]
    forman_screen(planted.events, unknown_without_refs=False, context=ctx, return_degrees=True)
    reference_overlap(planted.events, context=ctx)
    # without the renumbering, inject_cartel's own ids start at max(events) + 1 and collide with the context
    raw = inject_cartel(stream["events"], stream["works"][stream["works"]["work_id"].isin(stream["node_ids"])], 1,
                        size_range=(8, 8), window_days=60, t_min=CUTOFF + 1, seed=0, exclude_ids=stream["exclude"])
    with pytest.raises(ValueError, match="context rows must not reuse"):
        forman_screen(raw.events, context=ctx)


def test_windows_follow_the_test_period(stream, planted):
    t_last = int(_days(stream["works"].loc[stream["works"]["work_id"].isin(stream["node_ids"]), "pub_date"]).max())
    L = t_last - (CUTOFF + 1)
    assert planted.meta["L"] == L
    for level, f in IR.WINDOW_FRACTIONS.items():
        assert planted.meta["window_days"][level] == round(f * L)
    c = planted.cartels
    assert (c["effective_window_days"] <= c["t_window_end"] - c["t_window_start"]).all()
    assert (c["effective_window_days"] >= 0).all()


def test_age_reference_window_limits_the_natural_ages(stream):
    works = stream["works"][stream["works"]["work_id"].isin(stream["node_ids"])]
    a = inject_cartel(stream["events"], works, 2, size_range=(8, 8), window_days=100, t_min=CUTOFF + 1, seed=5,
                      exclude_ids=stream["exclude"], age_matched=True, recipient_pool=works, age_ref_days=365)
    b = inject_cartel(stream["events"], works, 2, size_range=(8, 8), window_days=100, t_min=CUTOFF + 1, seed=5,
                      exclude_ids=stream["exclude"], age_matched=True, recipient_pool=works, age_ref_days=10)
    # a 10-day reference holds fewer than 30 field citations, so ages come from all fields of those 10 days:
    # another age distribution, other recipients
    ra = set(a.cartels.loc[a.cartels["role"] == "recipient", "work_id"])
    rb = set(b.cartels.loc[b.cartels["role"] == "recipient", "work_id"])
    assert ra != rb
    # None keeps today's behaviour
    c = inject_cartel(stream["events"], works, 2, size_range=(8, 8), window_days=100, t_min=CUTOFF + 1, seed=5,
                      exclude_ids=stream["exclude"], age_matched=True, recipient_pool=works)
    d = inject_cartel(stream["events"], works, 2, size_range=(8, 8), window_days=100, t_min=CUTOFF + 1, seed=5,
                      exclude_ids=stream["exclude"], age_matched=True, recipient_pool=works, age_ref_days=None)
    pd.testing.assert_frame_equal(c.cartels, d.cartels)


def test_age_source_is_in_slice_citations(stream):
    works = stream["works"][stream["works"]["work_id"].isin(stream["node_ids"])]
    some = set(works["work_id"].sample(400, random_state=2))
    a = inject_cartel(stream["events"], works, 2, size_range=(8, 8), window_days=100, t_min=CUTOFF + 1, seed=9,
                      exclude_ids=stream["exclude"], age_matched=True, recipient_pool=works, age_ref_days=365)
    b = inject_cartel(stream["events"], works, 2, size_range=(8, 8), window_days=100, t_min=CUTOFF + 1, seed=9,
                      exclude_ids=stream["exclude"], age_matched=True, recipient_pool=works, age_ref_days=365,
                      age_dst_ids=some)
    # restricting the cited works whose ages count changes the drawn ages, hence the recipients
    assert set(a.cartels["work_id"]) != set(b.cartels["work_id"])


def _scored(p, group):
    rows = p.truth[p.truth["group"] == group]["event_id"]
    ev = p.events
    cold = prior_citation_counts(ev) < 3
    return int((~cold[ev["event_id"].isin(rows).to_numpy()]).sum())


def test_top_up_adds_cartels_until_min_scored(stream, planted):
    g = "plain/moderate"
    s0 = planted.meta["n_scored"][g]
    p = _plant(stream, min_scored=s0 + 1, max_cartels=20)
    assert p.meta["n_cartels"][g] > planted.meta["n_cartels"][g]
    assert p.meta["n_scored"][g] >= s0 + 1 or p.meta["n_cartels"][g] == 20
    assert p.meta["n_scored"][g] == _scored(p, g)


def test_top_up_stops_at_max_cartels(stream):
    p = _plant(stream, min_scored=10**9, max_cartels=6)
    assert all(n == 6 for n in p.meta["n_cartels"].values())
    assert p.meta["short"] == sorted(p.meta["n_cartels"])


def test_top_up_cartels_share_no_member_with_the_first_batch(stream):
    p = _plant(stream, min_scored=10**9, max_cartels=6)
    assert p.cartels["work_id"].is_unique
    assert set(p.cartels["batch"]) == {0, 1, 2}


def test_cartel_ids_are_unique_across_top_ups(stream):
    p = _plant(stream, min_scored=10**9, max_cartels=6)
    per_group = p.cartels.groupby("group")["cartel_id"].nunique()
    assert (per_group == 6).all()
    owner = p.cartels.set_index("work_id")["cartel_id"]
    rows = p.events.set_index("event_id").loc[p.truth["event_id"]]
    assert (owner.reindex(rows["src_id"]).to_numpy() == p.truth["cartel_id"].to_numpy()).all()


def test_no_planted_pair_repeats(stream):
    p = _plant(stream, min_scored=10**9, max_cartels=6)
    rows = _planted_rows(p)
    assert not rows.duplicated(["src_id", "dst_id"]).any()


def test_plant_groups_is_reproducible(stream, planted):
    again = _plant(stream)
    pd.testing.assert_frame_equal(again.truth, planted.truth)
    pd.testing.assert_frame_equal(again.events, planted.events)
    other = _plant(stream, r=3)  # another realisation draws other members, even without excluding r = 0's
    assert set(other.members) != set(planted.members)


def test_stop_reasons_fire():
    ok = {"groups": {"age_matched/subtle": {"cartels_with_0_events": 0, "dst_age_auroc_primary": 0.5,
                                            "n_scored": 50, "short": False}},
          "age_band": (0.40, 0.60)}
    assert IR.stop_reasons(ok) == []
    empty = {**ok, "groups": {"plain/subtle": {"cartels_with_0_events": 1, "dst_age_auroc_primary": None,
                                               "n_scored": 50, "short": False}}}
    assert any("0 events" in s for s in IR.stop_reasons(empty))
    aged = {**ok, "groups": {"age_matched/blatant": {"cartels_with_0_events": 0, "dst_age_auroc_primary": 0.71,
                                                     "n_scored": 50, "short": False}}}
    assert any("dst_age" in s for s in IR.stop_reasons(aged))
    # a group short of scored rows after its top-ups is marked, not stopped
    short = {**ok, "groups": {"plain/subtle": {"cartels_with_0_events": 0, "dst_age_auroc_primary": None,
                                               "n_scored": 12, "short": True}}}
    assert IR.stop_reasons(short) == []


def _gate_checks(a, se=0.035, n0=0, group="age_matched/blatant"):
    row = {"cartels_with_0_events": 0, "dst_age_auroc_primary": a, "n_scored": 460, "short": False}
    if se is not None:
        row["dst_age_se_primary"] = se
    return {"groups": {group: row,
                       "plain/subtle": {"cartels_with_0_events": n0, "dst_age_auroc_primary": 0.99,
                                        "n_scored": 8, "short": True}},
            "age_band": (0.40, 0.60), "age_backstop": (0.30, 0.70), "directions": {"dst_age": 1}}


def test_split_reasons_notes_a_miss_that_is_within_its_noise():
    # G28 (Maor, 2026-11-30, "Yes, do that" to the Fable 5.2 review): a point outside the band whose cartel-clustered
    # interval (point +- 2 SE) still overlaps it is noted, on either side; an empty cartel stays noted (G27)
    stops, notes = IR.split_reasons(_gate_checks(0.629, se=0.035, n0=1))  # inj0 blatant: [0.559, 0.699]
    assert stops == []
    assert any("0 events" in s for s in notes) and any("dst_age" in s and "0.559" in s for s in notes)
    assert IR.split_reasons(_gate_checks(0.386, se=0.05, group="age_matched/subtle"))[0] == []  # inj1 subtle


def test_split_reasons_still_stops_a_clear_age_miss():
    assert IR.split_reasons(_gate_checks(0.629, se=None))[0]  # no interval: stop
    assert IR.split_reasons(_gate_checks(0.70, se=0.02))[0]  # [0.66, 0.74] lies wholly above the band
    assert IR.split_reasons(_gate_checks(0.33, se=0.01, group="age_matched/subtle"))[0]  # wholly below
    assert IR.split_reasons(_gate_checks(0.72, se=0.10))[0]  # overlaps, but past the backstop 0.70
    assert IR.split_reasons(_gate_checks(0.28, se=0.10, group="age_matched/subtle"))[0]  # past the backstop 0.30


def test_split_reasons_keep_every_stop_reason():
    chk = _gate_checks(0.70, se=0.02, n0=2)
    stops, notes = IR.split_reasons(chk)
    for reason in IR.stop_reasons(chk):
        assert any(s.startswith(reason) for s in stops + notes), reason


def test_clustered_auroc_matches_the_plain_auroc_and_its_noise():
    rng = np.random.default_rng(5)
    score = rng.random(20400)
    pos = np.zeros(len(score), dtype=bool)
    pos[:400] = True
    score[3] = np.nan  # NaN ranks last, as in planted_checks
    neg = ~pos
    clusters = np.arange(400)  # one cluster per positive row
    a, se = IR.clustered_auroc(score, pos, neg, clusters)
    assert a == pytest.approx(IR._auroc_nan_last(np.where(np.isfinite(score), score, np.nan)[pos | neg],
                                                 pos[pos | neg].astype(np.int64)), abs=1e-12)
    assert 0.010 < se < 0.020  # sqrt(1 / (12 * 400)) = 0.0144 for unclustered rows
    # the same rows in 10 clusters of 40 identical scores: the interval widens (fewer independent values)
    score2 = score.copy()
    score2[:400] = np.repeat(rng.random(10), 40)
    _, se10 = IR.clustered_auroc(score2, pos, neg, np.repeat(np.arange(10), 40))
    assert se10 > 2 * se


def test_planted_checks_report_every_group(stream, planted):
    ctx = stream["context"]
    ov = reference_overlap(planted.events, context=ctx)
    chk = IR.planted_checks(planted, stream["works"], stream["labels"], context=ctx, coupling=ov,
                            cited_dates=None, cutoff=CUTOFF)
    assert set(chk["groups"]) == set(planted.truth["group"])
    for g, row in chk["groups"].items():
        assert row["n_planted"] == int((planted.truth["group"] == g).sum())
        assert set(row["controls_primary"]) == {"coupling_share", "cited_ref_count", "citing_ref_count", "dst_age",
                                                "ref_known"}
        assert row["ks_age_primary"] is None or 0.0 <= row["ks_age_primary"] <= 1.0
        assert row["n_scored"] <= row["n_planted"]
        if g.startswith("age_matched") and row["dst_age_auroc_primary"] is not None:
            # G28: the cartel-clustered SE travels with the point, and the point is the same AUROC as before
            assert row["dst_age_se_primary"] is not None and row["dst_age_se_primary"] >= 0.0
            assert row["controls_primary"]["dst_age"] == row["dst_age_auroc_primary"]
    assert isinstance(IR.stop_reasons(chk), list)
    assert tuple(chk["age_backstop"]) == (0.30, 0.70)


def test_load_planted_round_trips_and_checks_shas(stream, planted, tmp_path):
    info = IR.save_planted(planted, tmp_path)
    back = IR.load_planted(tmp_path, stream["events"])
    pd.testing.assert_frame_equal(back.truth, planted.truth)
    pd.testing.assert_frame_equal(back.events, planted.events)
    assert set(back.members) == set(planted.members) and back.meta == planted.meta
    (tmp_path / "truth.parquet").write_bytes((tmp_path / "truth.parquet").read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        IR.load_planted(tmp_path, stream["events"])
    assert info["files"]


# ----------------------------------------------------------------------------- idea 1 plan, Task 2: a boundary
# before the cutoff (learning streams are planted in the validation period, so only rows with t <= B are shared)


def _fake_run(d, *, scores, weights=None, learned=None, host=None, cutoff=200):
    import json

    d.mkdir(parents=True)
    meta = {"tags": {"host": host or {"cpu": "x"}}, "cutoff_t": cutoff, "learned": learned or {"w": [1.0]},
            "cold_start_scoring": {"components": ["s_temp"], "weights": {"s_temp": 1.0}, "zstats": {"m": 0.0},
                                   "n_rows": len(scores)}}
    (d / "metrics.json").write_text(json.dumps(meta))
    (d / "weights.json").write_text(json.dumps(weights or {"s_embed": 0.5}))
    (d / "zstats.json").write_text(json.dumps({"s_embed": [0.0, 1.0]}))
    (d / "thresholds.json").write_text(json.dumps({"forman": 2.0}))
    scores.to_parquet(d / "scores.parquet", index=False)
    return d


def _scores(seed, t):
    rng = np.random.default_rng(seed)
    n = len(t)
    return pd.DataFrame({"event_id": np.arange(n, dtype=np.int64), "t": np.asarray(t, dtype=np.int64),
                         **{c: rng.random(n) for c in ("s_embed", "s_geom", "s_temp", "s_curvdyn", "total_cold")},
                         "cold_start": np.zeros(n, dtype=bool)})


def test_calibration_boundary_ignores_validation_changes(tmp_path):
    t = np.repeat([50, 120, 180, 250], 10)  # boundary 100 < cutoff 200
    base = _scores(0, t)
    inj = _scores(1, t)
    pre = t <= 100
    for c in ("s_embed", "s_geom", "s_temp", "s_curvdyn", "total_cold"):
        inj.loc[pre, c] = base.loc[pre, c]
    # rows after the boundary differ, and so do weights.json and the learned head (validation labels moved)
    a = _fake_run(tmp_path / "inj", scores=inj, weights={"s_embed": 0.7}, learned={"w": [2.0]})
    b = _fake_run(tmp_path / "base", scores=base)
    g = IR.injected_calibration(a, b, boundary_t=100)
    assert g["status"] == "PASS", g["value"]
    assert set(g["value"]["not_compared"]) == {"weights.json", "learned"}
    assert IR.injected_calibration(a, b)["status"] == "FAIL"
    with pytest.raises(ValueError, match="below the run's cutoff"):
        IR.injected_calibration(a, b, boundary_t=200)


def test_calibration_boundary_catches_prefix_change(tmp_path):
    t = np.repeat([50, 120, 180, 250], 10)
    base = _scores(0, t)
    inj = base.copy()
    inj.loc[3, "s_geom"] += 1e-9  # one component value at t <= boundary
    g = IR.injected_calibration(_fake_run(tmp_path / "inj", scores=inj), _fake_run(tmp_path / "base", scores=base),
                                boundary_t=100)
    assert g["status"] == "FAIL" and "s_geom" in g["value"]["differs"]
    # a fitted file that is still compared under a boundary: zstats.json
    import json

    (tmp_path / "inj" / "zstats.json").write_text(json.dumps({"s_embed": [0.0, 2.0]}))
    inj.loc[3, "s_geom"] -= 1e-9
    inj.to_parquet(tmp_path / "inj" / "scores.parquet", index=False)
    g = IR.injected_calibration(tmp_path / "inj", tmp_path / "base", boundary_t=100)
    assert g["status"] == "FAIL" and g["value"]["differs"] == ["zstats.json"]
