# S4.4 Baselines and S4.5 Planted Cartels (full run) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score the comparison methods of S4.4 on the full run's test events, and run the planted-cartel test of S4.5 on the real stream (three realisations, six cartel groups each), with every number regenerating from run artifacts through one metric code path.

**Architecture:** Two tracks share one table code path (`eval.ablation.tables`). Real-label track: tier-1 rules, XGBoost and PyGOD on the cutoff snapshot, CurvGAD in a sealed environment on a capped subgraph, all evaluated with `pipeline.evaluate_baseline` against the S4.3 `full_0` run. Injection track: per realisation, plant six disjoint cartel groups after the cutoff (`eval.inject`), append them to the DyGLib dataset, re-score the stream with seed 0's TGN on the C5b GPU stack, run the `full`, `no_curvature` and `full_learned` cells on it with the retraction labels unchanged, and evaluate every method per group against natural unlabelled test citations. No new training of the TGN; XGBoost is the only fitted baseline and learns from retraction labels of the training split only.

**Tech Stack:** Python 3.12 (Colab runtime 2026.07, CPU High-RAM), pandas, numpy, xgboost (Colab image); GPU steps on the stack that made seed 0's stored scores (python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, NVIDIA L4); PyGOD 1.1.0 with torch_geometric 2.6.1 (`pygod_tier.py` docstring); CurvGAD at commit 81a9d94 in its own environment (`curvgad_notes.md` section 2).

**Spec:** `IMPLEMENTATION_PLAN.md` S4.4, S4.5, S4.6; module docstrings of `src/citecurv/eval/inject.py` (design notes 1 to 5), `src/citecurv/eval/baselines/pygod_tier.py`, `src/citecurv/eval/baselines/tier1_stats.py`, `src/citecurv/eval/baselines/tier2_xgb.py`; `src/citecurv/eval/baselines/curvgad_notes.md` sections 4 to 7; `docs/score_components.md`; ledger rows G3, G7, G9 to G16 and the new G17 to G20 in `PROGRESS.md`; the S4.3 plan `docs/superpowers/plans/2026-11-25-s43-ablation-matrix.md` (C5 is the precedent for re-scoring a changed stream).

## Global Constraints

- **G17 (Maor, 2026-11-29, "All as recommended"):** three injection realisations, injection seeds 0, 1, 2. Each realisation is one stream holding six groups, `{plain, age_matched} x {blatant, moderate, subtle}`, 10 cartels per group, `inject.OBVIOUSNESS` presets unchanged, `t_min = CUTOFF + 1` (every planted event in the test period). Groups are planted in the fixed order `plain/blatant, plain/moderate, plain/subtle, age_matched/blatant, age_matched/moderate, age_matched/subtle`, each call excluding all earlier members.
- **G18:** every injected stream is re-scored with seed 0's TGN checkpoint only (`tgn/runs/TGN_full_seed0`), never `static_cosine`; the model cells on it use seed 0's TGN outputs.
- **G19:** on the injection track the static detectors (PyGOD, CurvGAD) see the snapshot of all events with `t <= T_END` (the last test day of the injected stream); on the real-label track they see the cutoff snapshot (book 3.3). Every table row names its snapshot.
- **G20:** a detector that does not fit the full graph runs on one shared capped subgraph per track and realisation (seeded; `baselines.cap.max_nodes`, default 10,000, PROVISIONAL), reported in its own table on that subset with every other method scored on the same rows. DOMINANT always takes the capped route (dense N x N adjacency, `score_pygod` docstring); CoLA and GADNR are measured at full size first (D1). CurvGAD is reported "as released" (curvgad_notes R4: no Ricci-flow weights).
- Labels: the planted truth never reaches a scorer, a calibration or a sign rule. Model cells, controls and XGBoost read the retraction labels (`event_labels.parquet`) exactly as in S4.3; control signs come from validation rows (S4.3 design note); XGBoost fits on train rows.
- Members: papers that are nodes of the DyGLib dataset (`idmap` `work_id`), not `is_retracted_oa`, and not an endpoint of any positive event of `event_labels.parquet` (passed as `exclude_ids`). The real works table has no authorships, so author-disjointness is off (`authorships=None`); stated in the table banner.
- Screen, ORC and cold-start settings as in S4.3 (G15, k = 3); option A cells (`full`, `full_learned` use curvature mode "closed", variant "orc_dir").
- Every run's `TAGS`: as S4.3 (commit, TGN folder, best epoch, host fingerprint, context hash, coupling hash) plus `injection_seed`, the injected stream's `data_hash`, and for GPU steps python, torch, CUDA and GPU name.
- Colab runs and paid compute only on Maor's word in chat; pushes to this repo need no word (2026-11-29). Every Colab job has a `MAX_HOURS` watchdog, `drive.flush_and_unmount()`, then releases the runtime.
- Public repository: the partner appears only as "Natboa"; `git grep -i` for the real name finds nothing before each commit.
- Laptop test runs read DeskFlow's outbox first. Known laptop failures: the 24 of 2026-11-23 (missing scipy, sklearn, xgboost); any other failure is new.

## Review Focus

1. **A planted event reaching training or calibration.** Expected: every planted `t > CUTOFF`; the model cell's weights, thresholds and normalisers on an injected stream equal those of the base run up to the TGN drift. Pinned by `test_plant_groups_puts_every_event_after_the_cutoff` (Task 1) and `test_injected_run_calibrates_like_the_base_run` (Task 6).
2. **A planted paper with the wrong node features in the DyGLib dataset.** Expected: node file byte-identical; each planted row uses the node index its works already have; an unknown work raises. Pinned by `test_injected_dataset_keeps_node_indices` (Task 2).
3. **TGN drift from another GPU stack.** Expected: pre-cutoff `p_link` of the injected scoring equals the original within `drift_tol`, else the run stops. Pinned by `test_injected_outputs_refuse_drift_above_tol` (Task 3).
4. **One group's planted citations counted as another group's negatives.** Expected: member sets disjoint across groups; each group's evaluation drops the other groups' planted rows. Pinned by `test_groups_are_disjoint` (Task 1) and `test_group_view_drops_other_groups` (Task 5).
5. **Capped-subset numbers read as full-test numbers.** Expected: subset tables carry the subset size and base rate in their title, and every method in them is scored on identical rows. Pinned by `test_capped_rows_are_shared_by_every_method` (Task 7).

## Design notes

- Pre-cutoff rows of an injected stream are identical to the original, so the injected scoring's own pre-cutoff outputs are used after the drift gate (C5c measured drift 0.0 on the same stack); no merge, so only one embedding set is held.
- Planted rows carry the edge feature `to_jodie` writes for every event (`direction` = 1.0).
- Positives of the injection track are a group's planted events; negatives are the natural test events with label 0. Retraction-labelled test events are dropped from the injection views (they are neither planted nor clean).
- Cold start: planted events whose cited paper has fewer than k earlier citations are reported as counts per group and scored on the `total_cold` line (G11), never mixed into the main ranking.
- Cartel-clustered bootstrap for the curvature delta (`full` minus `no_curvature`) on the injection track: resampling unit = cartel, pooled over the three realisations; per-realisation values also listed.
- The spec's crude comparison variant (`inject.inject_clique`, the PyGOD clique analogue) is not planted: G17 names six groups. It stays available for a later run and is listed as open in `PROGRESS.md`.
- Under option A, `s_geom` is a per-cell z-score of the coupling share, so the coupling-share control and the curvature component move together by construction; the table banner says so.

---

## Part 1: code (laptop, test-first)

Run tests with `.venv/Scripts/python.exe -m pytest <files> -q` from the repo root, after the DeskFlow outbox check.

### Task 0: Ledger and records

**Files:** Modify `PROGRESS.md` (ledger rows G17 to G20 with Maor's words and date; S4.4 and S4.5 rows: the age-matched variant exists since 2026-10-31; this plan named).

- [ ] **Step 1:** write the rows. **Step 2:** commit `docs: S4.4/S4.5 decisions G17-G20 and plan`.

### Task 1: Six planted groups in one stream

**Files:**
- Create: `src/citecurv/eval/inject_run.py`
- Test: `tests/test_inject_run.py`

**Interfaces:**
- Consumes: `inject.inject_cartel`, `inject.OBVIOUSNESS`.
- Produces:
  - `GROUPS: tuple[tuple[str, str], ...]` in the order of G17.
  - `plant_groups(events, works, cutoff: int, seed: int, *, node_ids, exclude_ids, n_cartels: int = 10, groups=GROUPS) -> PlantedStream`.
  - `@dataclass PlantedStream`: `events` (natural plus planted, sorted `(t, event_id)`), `truth` (DataFrame `event_id, group, cartel_id`, `group` like `"age_matched/subtle"`, `cartel_id` unique across groups), `cartels` (inject's cartel table plus `group`), `meta` (`injection_seed`, `cutoff`, `n_planted` per group, `t_end`).
  - Group k uses `inject_cartel(..., seed=seed * 100 + k, t_min=cutoff + 1, age_matched=(kind == "age_matched"), recipient_pool=works, exclude_ids=exclude_ids | members of groups < k, **OBVIOUSNESS[level])`, `works` restricted to `node_ids`, and the natural stream (never the partly injected one) for the age distribution.

- [ ] **Step 1: Write the failing tests** on the synthetic stream of `citecurv.data.synthetic` with a cutoff at its 70 % time quantile:
  - `test_plant_groups_puts_every_event_after_the_cutoff` (all `truth` events have `t > cutoff`; natural rows unchanged byte for byte).
  - `test_groups_are_disjoint` (no work is a member of two groups; no planted pair duplicates a natural pair).
  - `test_members_avoid_labelled_papers_and_non_nodes`.
  - `test_plant_groups_is_reproducible` (same seed, same frames; seed 1 differs).
  - `test_age_matched_groups_draw_ages_from_the_natural_stream` (calling with a stream that already holds the plain groups changes nothing in the age-matched groups).
- [ ] **Step 2: Run and see them fail.** **Step 3: Implement.** **Step 4: Run** `tests/test_inject_run.py tests/test_inject.py`: PASS.
- [ ] **Step 5: Commit** `feat(eval): plant six cartel groups after the cutoff in one stream`.

### Task 2: Injected DyGLib dataset

**Files:** Modify `src/citecurv/tgn/convert.py` (add `inject_dyglib_dataset` after `shuffle_dyglib_dataset`); Test `tests/test_tgn_inject.py`.

**Interfaces:**
- Produces: `inject_dyglib_dataset(data_dir, name, planted: pd.DataFrame, out_dir, out_name) -> dict`. `planted`: `event_id, src_id, dst_id, t`, ids absent from the dataset. Writes `ml_<out_name>.*`: node feature file copied byte for byte; idmap `work_id` unchanged; planted rows get the node indices the dataset already uses for their works, `label` 0, edge feature row equal to `to_jodie`'s; all rows sorted `(t, event_id)`, `idx` 1..M; idmap `event_id` in the new order; meta `n_events`, `n_planted`, `source_name`, `t_min`, `t_max`. `ValueError` when a planted work has no node index or an id collides.

- [ ] **Step 1: Write the failing tests** on `to_jodie(events10, (ids, vecs), tmp_path, "toy")` with distinct node vectors:
  - `test_injected_dataset_keeps_node_indices` (node file identical; every natural row keeps `u`, `i`; each planted row's `u`, `i` equal the indices of its works in natural rows; a `to_jodie` rerun on the union stream gives a different node file, so the test can fail).
  - `test_injected_rows_sort_by_time_and_carry_the_edge_feature`.
  - `test_rejects_unknown_works_and_id_collisions`.
- [ ] **Step 2: Fail.** **Step 3: Implement** (pandas, numpy). **Step 4: Run** with `tests/test_tgn_shuffle.py tests/test_convert.py`: PASS.
- [ ] **Step 5: Commit** `feat(tgn): append planted events to a DyGLib dataset`.

### Task 3: Injected TGN outputs with a drift gate

**Files:** Modify `src/citecurv/tgn/infer.py` (add `injected_tgn_outputs`); Test `tests/test_tgn_inject.py`.

**Interfaces:**
- Produces: `injected_tgn_outputs(orig_scores, inj_scores, inj_emb, events_injected, cutoff, *, drift_tol: float) -> tuple[pd.DataFrame, dict, dict]`: scores and embeddings of the injected scoring in the canonical order of `events_injected`; report `n_pre`, `n_test`, `n_planted`, `pre_max_abs_diff_p_link`, `pre_max_abs_diff_neg_p_link`. Raises `ValueError` when the drift exceeds `drift_tol`, when `inj_scores` misses an event of `events_injected`, or when the pre-cutoff id sets differ from `orig_scores`.

- [ ] **Step 1: Tests** `test_injected_outputs_refuse_drift_above_tol`, `test_injected_outputs_follow_the_injected_order`, `test_injected_outputs_need_every_event`. **Step 2: Fail. Step 3: Implement. Step 4: Run.** **Step 5: Commit** `feat(tgn): injected-stream outputs with a pre-cutoff drift gate`.

### Task 4: Counting controls as a function

**Files:** Create `src/citecurv/eval/controls.py`; Modify `notebooks/50_eval.ipynb` cell 22 to call it; Test `tests/test_controls.py`.

**Interfaces:**
- Produces: `counting_controls(events, context, overlap) -> dict[str, pd.DataFrame]`, keys `coupling_share`, `cited_ref_count`, `citing_ref_count`, `dst_age`, `ref_known`, each `event_id, score` (higher = more suspicious before the validation sign rule), formulas exactly those of cell 22 at 47b8ec8; `overlap` is the `reference_overlap` frame.

- [ ] **Step 1: Test** `test_controls_equal_the_c6_formulas` (fixture events and context; each frame equals the cell-22 expression computed inline in the test) and `test_eval_notebook` still passes. **Step 2: Fail. Step 3: Implement. Step 4: Run.** **Step 5: Commit** `refactor(eval): counting controls as a function (C6 formulas unchanged)`.

### Task 5: Injection evaluator and its records

**Files:** Create `src/citecurv/eval/report_s45.py`; Modify `src/citecurv/eval/ablation.py` (`KINDS` gains `"injection"`; `tables` gains `injection_main`, `injection_delta`, `injection_capped`); Test `tests/test_report_s45.py`.

**Interfaces:**
- Consumes: `metrics.ranking_metrics`, `pipeline.label_vector`, Task 1's `truth`.
- Produces:
  - `group_view(scores: pd.DataFrame, truth, event_labels, group: str, *, part_rows) -> pd.DataFrame` (`event_id, score, y`): rows = `part_rows` (scored test rows of the run) minus retraction-labelled rows minus other groups' planted rows; `y` = 1 on the group's planted rows.
  - `injection_record(method: str, kind_of_method: str, scores, truth, event_labels, run: RunResult, *, injection_seed, snapshot: str | None, ks=(100, 1000)) -> dict` with, per group: `ranking_metrics` (AUROC, AP, P@k, found@k), `recall_at_n` (k = the group's planted count), `n_pos`, `n_pos_cold`, `cartels_hit_at_1000`; kind `"injection"`.
  - `cartel_delta(full_scores, ref_scores, truth, event_labels, runs, *, n_draws=1000, seed=0) -> dict`: per group, AUROC and AP of `full` minus `no_curvature`, cartel-clustered bootstrap interval pooled over realisations.
- [ ] **Step 1: Tests:** `test_group_view_drops_other_groups`, `test_group_view_drops_retraction_labelled_rows`, `test_recall_at_n_on_a_toy_ranking` (known answer), `test_cold_planted_rows_are_counted_not_ranked`, `test_cartel_delta_resamples_whole_cartels`, `test_tables_render_injection_records`. **Step 2: Fail. Step 3: Implement. Step 4: Run** with `tests/test_ablation.py tests/test_report_s43.py`. **Step 5: Commit** `feat(eval): per-group planted-cartel evaluation and tables`.

### Task 6: Model cells on an injected stream

**Files:** Modify `src/citecurv/eval/inject_run.py` (add `run_injected_cells`); Test `tests/test_inject_run.py`.

**Interfaces:**
- Produces: `run_injected_cells(planted: PlantedStream, data: dict, tgn: dict, out_dir, *, cells=("full", "no_curvature", "full_learned"), cfg, tags, coupling) -> list[RunResult]`: `run_matrix(cells, [0], ...)` on `planted.events` with the retraction `event_labels` and the TGN outputs of Task 3, into `out_dir/inj<seed>/`; tags as Global Constraints.
- [ ] **Step 1: Tests** on the synthetic fixture with a fake TGN output (`static_cosine` stand-in allowed only in the test): `test_injected_run_calibrates_like_the_base_run` (weights, thresholds and normalisers of `full` equal those of the run on the natural stream; the planted truth is never an argument of `run_pipeline`), `test_injected_run_scores_every_planted_event`. **Step 2: Fail. Step 3: Implement. Step 4: Run.** **Step 5: Commit** `feat(eval): model cells on an injected stream`.

### Task 7: Baseline driver, snapshots and the capped subgraph

**Files:** Create `src/citecurv/eval/baselines/run_s44.py`; Modify `configs/default.yaml` (`baselines.cap: {max_nodes: 10000, pos_cap: 2000, seed: 0}`, PROVISIONAL); Test `tests/test_run_s44.py`.

**Interfaces:**
- Consumes: `tier1_stats.compute_features`, `tier1_stats.rank_average`, `tier2_xgb.build_features`, `tier2_xgb.fit_predict`, `pygod_tier.snapshot_graph`, `pygod_tier.score_pygod`.
- Produces:
  - `tier_scores(events, works, embeddings, split, event_labels, *, seed=0) -> dict[str, pd.DataFrame]`: `tier1_rank_avg` (train rows as the ECDF reference), one `tier1_<feature>` rule per feature, `xgboost` (fit on train rows, retraction labels).
  - `snapshot_time(track: str, cutoff: int, events) -> int`: `cutoff` for `"real"`, the max `t` for `"injection"` (G19).
  - `capped_subset(events, positives: set, split, *, max_nodes, pos_cap, seed) -> CappedSubset` (`node_ids`, `event_ids`): all positive test events up to `pos_cap`, then random test negatives, their endpoints and their snapshot neighbours, stopping before `max_nodes`; base rate in `meta`.
  - `pygod_scores(detector, events, embeddings, t_snap, *, node_ids=None, seed=0, **kw) -> pd.DataFrame`.
- [ ] **Step 1: Tests:** `test_snapshot_time_follows_the_track`, `test_capped_subset_respects_the_caps_and_keeps_positives`, `test_capped_rows_are_shared_by_every_method` (the evaluation helper refuses a method frame missing a subset row), `test_tier_scores_use_train_rows_only` (changing a test label changes no score), and `importorskip` tests for XGBoost and PyGOD on a toy graph. **Step 2: Fail. Step 3: Implement. Step 4: Run.** **Step 5: Commit** `feat(baselines): S4.4 driver, snapshot rule and capped subgraph`.

### Task 8: CurvGAD input and masks

**Files:** Create `src/citecurv/eval/baselines/curvgad_io.py`; Create `notebooks/55_curvgad.ipynb` (the sealed environment of `curvgad_notes.md` section 2, driver of section 5); Test `tests/test_curvgad_io.py`.

**Interfaces:**
- Produces: `curvgad_input(subset: CappedSubset, events, embeddings, t_snap, paper_labels: set, split, path) -> dict` writing the npz of notes section 4.1 with masks by notes section 4.3 (train = snapshot nodes that are not an endpoint of any val or test event; val = endpoints of val events not in train; test = the rest); raises when a mask lacks a class. On the injection track `paper_labels` are the retraction-labelled papers, never planted members.
- [ ] **Step 1: Tests** `test_masks_follow_section_4_3`, `test_masks_need_both_classes`, `test_injection_track_never_labels_planted_members`. **Step 2: Fail. Step 3: Implement. Step 4: Run.** **Step 5: Commit** `feat(baselines): CurvGAD input with leak-free masks`.

### Task 9: Notebook cells, runbook, guard test

**Files:** Modify `notebooks/50_eval.ipynb` (cells: S44 real-track baselines; injection build; GPU re-score; injected cells, controls and tiers; capped PyGOD; S45 report and tables), `docs/colab_runbook.md`, `tests/test_eval_notebook.py` (new cells write only under `full/eval/s44/` and `full/eval/s45/`; no cell names `real_orcdir` for writing).
- [ ] **Step 1:** guard test first; **Step 2:** cells; **Step 3:** run the notebook tests; **Step 4: Commit** `feat(notebook): S4.4/S4.5 cells and runbook`.

---

## Part 2: Colab runs (each step on Maor's word, after the previous step's report)

Rates: CPU High-RAM about 0.26 units an hour, L4 about 1.94 (measured 2026-11-19, 11-24). C5b (one stream re-scored) took about 22 minutes; C5c (two full cells) about 33 minutes.

- [ ] **D0. Suite on Colab** (CPU): 0 failed apart from the known one; the new XGBoost and PyGOD tests among the PASSED.
- [ ] **D1. Real-label baselines** (CPU, then L4): `tier_scores` on the full run; CoLA and GADNR at full size on the cutoff snapshot with time and peak memory recorded (stop at the first out-of-memory and take the capped route); DOMINANT and any detector that did not fit on the capped subgraph; records against `full_0` of `real_orcdir` via `evaluate_baseline`.
- [ ] **D2. CurvGAD** (L4, `55_curvgad`, sealed): the real-track capped subgraph; `pip freeze`, commit, wall-clock per epoch, peak memory recorded.
- [ ] **D3. Injection, realisation r = 0, then 1, then 2** (one step each): CPU `plant_groups` and `inject_dyglib_dataset` into `tgn/data_inj<r>/`; L4 `infer_tgn(TGN_full_seed0, ..., "full_inj<r>", device="cuda", seed=0)` on the C5b stack with `drift_tol` 1e-12 (another stack: re-score the original first and set the tolerance as in C5); CPU `injected_tgn_outputs`, `run_injected_cells`, `counting_controls`, `tier_scores` on the injected stream; L4 the PyGOD detectors that fit and the capped route on the end-of-test snapshot; CurvGAD on the injection subset. Report after r = 0 before r = 1 starts.
- [ ] **D4. Report and tables** (CPU): `report_s45` records, `cartel_delta`, then `python -m citecurv.eval.ablation --tables` over `full/eval/s44` and `full/eval/s45` with the banner (G3, G11, G17 to G20, option A coupling note); copy to `results/s44_s45_2026-11/`; numbers into `PROGRESS.md`.

## Afterwards (not in this plan)

S4.6 label-sensitivity run, S4.7 top-50 review packet, S4.8 checkpoint, S4.9 results pack.
