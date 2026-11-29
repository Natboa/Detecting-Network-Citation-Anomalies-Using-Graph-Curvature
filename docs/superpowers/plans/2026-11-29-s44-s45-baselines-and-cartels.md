# S4.4 Baselines and S4.5 Planted Cartels (full run) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Revision 2 (2026-11-29), after review round 1** (three reviewers: REVISE, REVISE, conditional PASS; reports outside the repo, session notes folder `plan-review/s44s45/`). Maor's decisions G21 to G23 added; every other change is a ruling recorded under "Design notes".

**Goal:** Score the comparison methods of S4.4 on the full run's test events, and run the planted-cartel test of S4.5 on the real stream (three realisations, six cartel groups each), with every number regenerating from run artifacts through one metric code path.

**Architecture:** Two tracks share one table code path (`eval.ablation.tables`). Real-label track: signed tier-1 rules, XGBoost and PyGOD on the cutoff snapshot, CurvGAD in a sealed environment on a label-blind capped subgraph, all evaluated with `pipeline.evaluate_baseline` against the S4.3 `full_0` run loaded from its folder. Injection track: per realisation, plant six disjoint cartel groups after the cutoff (`eval.inject`), check them on the CPU (dry run with stop rules), append them to the DyGLib dataset next to their citing paper's natural rows, re-score the stream with seed 0's TGN on the C5b GPU stack behind a drift gate, run the `full`, `no_curvature` and `full_learned` cells on it with the retraction labels and the S4.3 context unchanged, and evaluate every method per group against natural unlabelled test citations. No new TGN training; XGBoost is the only fitted baseline and learns from retraction labels of the training split only.

**Tech Stack:** Python 3.12 (Colab runtime 2026.07, CPU High-RAM about 51 GB); pandas, numpy, xgboost (Colab image); GPU re-scoring on the stack that made seed 0's stored scores (python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, NVIDIA L4); PyGOD 1.1.0 with torch_geometric 2.6.1 on runtime 2026.07 (torch 2.11.0+cu128, where smoke Block D passed on 2026-11-11), never in a TGN session; CurvGAD at commit 81a9d94 in its own environment (`curvgad_notes.md` section 2).

**Spec:** `IMPLEMENTATION_PLAN.md` S4.4, S4.5, S4.6; module docstrings of `src/citecurv/eval/inject.py` (design notes 1 to 5), `src/citecurv/eval/baselines/pygod_tier.py`, `tier1_stats.py`, `tier2_xgb.py`; `src/citecurv/eval/baselines/curvgad_notes.md` sections 4 to 7; `docs/score_components.md`; ledger rows G3, G7, G9 to G23 in `PROGRESS.md`; the S4.3 plan `docs/superpowers/plans/2026-11-25-s43-ablation-matrix.md` (C5 is the precedent for re-scoring a changed stream).

## Global Constraints

- **G17 (Maor, 2026-11-29, "All as recommended"):** three injection realisations r = 0, 1, 2. Each is one stream holding six groups, `{plain, age_matched} x {blatant, moderate, subtle}`, 10 cartels per group, all planted events with `t > CUTOFF`. Groups are planted in the order `plain/blatant, plain/moderate, plain/subtle, age_matched/blatant, age_matched/moderate, age_matched/subtle`; each group excludes all earlier members.
- **G18:** every injected stream is re-scored with seed 0's TGN checkpoint only (`tgn/runs/TGN_full_seed0`); the model cells on it use those outputs.
- **G19:** injection track: static detectors see the snapshot of events with `t <= T_END` (the last test day); real-label track: the cutoff snapshot (book 3.3). Snapshots hold event rows only, not the cited works' context rows; every table row names its snapshot.
- **G20:** a detector that does not fit the full graph runs on one shared capped subgraph per track and realisation (`baselines.cap`, `max_nodes` 10,000, PROVISIONAL), reported in its own table on that subset with every other method scored on the same rows. DOMINANT always takes the capped route; CoLA is probed at full size first, GADNR is checked against its memory bound first (D1). CurvGAD is reported "as released" (curvgad_notes R4).
- **G21 (Maor, 2026-11-29, "Yes all"):** cartel windows scaled to the test period in the presets' 1 : 2 : 4 ratio: `window_days = round(f x L)` with f = 0.25 (blatant), 0.5 (moderate), 1.0 (subtle) and L = last publication day of `works` minus `CUTOFF + 1` (about 276 days, so about 69, 138 and 276). Size, density and reciprocity of `inject.OBVIOUSNESS` unchanged.
- **G22:** age matching uses the publication dates of every cited work (slice works plus `cited_joint`), from citations made in the 365 days before each cartel's window; recipients remain slice works (the only works with a field). The injection track's primary view compares planted citations with natural test citations whose cited work is a slice work (in-slice negatives); the view against all natural negatives is reported next to it. An age-matched group whose `dst_age` control AUROC on the primary view lies outside [0.40, 0.60] stops the run for Maor.
- **G23:** the capped subgraph is drawn label-blind (Task 7): P positives and 4P negatives drawn from the reference run's scored, non-cold test rows, shuffled together; every endpoint gets the same neighbour quota q from the snapshot at its `t_snap`; a reserve of R labelled training-period papers (not endpoints of val or test events) and R unlabelled ones, with the same quota, for CurvGAD's semi-supervised loss. P, q and R are fixed before drawing so the subgraph fits `max_nodes`; the builder raises instead of truncating. Fewer than 20 labelled reserve papers: CurvGAD is recorded as "not run" and the case goes to Maor.
- Labels: the planted truth never reaches a scorer, calibration, sign rule or fitted baseline. Model cells, controls and XGBoost read the retraction labels (`event_labels.parquet`) exactly as in S4.3; control and tier-1 signs come from validation rows (`report_s43._directed`); XGBoost fits on train rows.
- Members: DyGLib nodes (idmap `work_id`), not `is_retracted_oa`, not an endpoint of any positive event of `event_labels.parquet`. The real works table has no authorships, so author-disjointness and the self-citation rule are off (stated in the banner).
- Screen, ORC and cold-start settings as in S4.3 (G15, k = 3); option A cells (`full`, `full_learned`: curvature mode "closed", variant "orc_dir"); the context rows of S4.3 (`build_context` over `cited_joint.parquet`) with the same `context_hash`.
- Every run's `TAGS`: as S4.3 plus `injection_seed`, the injected stream's `data_hash`, the injected coupling hash, and for GPU steps python, torch, CUDA and GPU name. Injected model runs carry `group: "injection"`, `level: "inj<r>"`.
- Colab runs and paid compute only on Maor's word in chat; pushes need no word (2026-11-29). Every Colab step has a `MAX_HOURS` watchdog, `drive.flush_and_unmount()`, then releases the runtime; heavy or memory-risky work runs in a child process the kernel watches.
- Public repository: the partner appears only as "Natboa"; `git grep -i` for the real name finds nothing before each commit.
- Laptop test runs read DeskFlow's outbox first. Known laptop failures: the 24 of 2026-11-23 (missing scipy, sklearn, xgboost); any other failure is new.

## Review Focus

1. **A planted event reaching training or calibration.** Expected: every planted `t > CUTOFF`; ZStats, thresholds, weights, the learned head and the cold-start fitted parts of an injected `full` run equal those of `real_orcdir/runs/full_0`; the per-cell reference statistics of test rows do include planted rows, by design. Pinned by `test_plant_groups_puts_every_event_after_the_cutoff` (Task 1), `test_injected_run_calibrates_like_the_base_run` (Task 6) and the real-data gate `injected_calibration` (D3).
2. **Planted ids or rows that break the real inputs.** Expected: planted ids above every natural and context id, unique across groups and realisations; the injected stream screens with the S4.3 context; node file byte-identical; each planted row uses its works' node indices and sits next to its citing paper's natural rows. Pinned by `test_planted_ids_avoid_context_rows` and `test_injected_stream_screens_with_context` (Task 1), `test_injected_dataset_keeps_node_indices` and `test_planted_rows_share_their_source_chunk` (Task 2).
3. **TGN drift from another GPU stack.** Expected: pre-cutoff `p_link`, `z_src`, `z_dst` of the injected scoring equal the original within `drift_tol`, else the run stops; `neg_p_link` drift is reported, not gated. Pinned by `test_injected_outputs_gate_embeddings_not_negatives` (Task 3).
4. **Groups or realisations contaminating each other's views or intervals.** Expected: disjoint members; each group's view drops other groups' planted rows; bootstrap clusters are (realisation, cartel) with negatives at weight 1. Pinned by `test_groups_are_disjoint` (Task 1), `test_group_view_drops_other_groups` and `test_cartel_delta_never_drops_all_negatives` (Task 5).
5. **A capped subgraph whose shape encodes the label.** Expected: in-subgraph degree ranks positives no better than full-snapshot degree on the same rows; subset tables carry size and base rate; every method is scored on identical rows. Pinned by `test_capped_subset_is_label_blind` and `test_capped_rows_are_shared_by_every_method` (Task 7).

## Design notes (adjudications of round 1)

- **Ids.** `inject._append` and `build_context` both start at max natural id + 1, so planted rows are renumbered in `plant_groups` from `base = max(natural ids, context ids) + 1 + r * 10**7`; `cartel_id = r * 1000 + k * 100 + c` (k group index, c cartel index). Each `inject_cartel` call receives the natural stream (for ages and pair checks) and only its planted rows are kept.
- **Row order in the DyGLib file.** A planted row is written right after the last natural row of its citing paper on that day (a donor's natural references share its publication day), so it falls in the same inference chunk; a citing paper with no natural row that day gets a seeded position in the day. The pipeline keeps its canonical `(t, event_id)` order; injection views break score ties by a seeded hash of `event_id`.
- **Drift gate.** The negative pool of `infer_tgn` is `np.unique(dst)` of the input, which planted recipients enlarge, so `neg_p_link` changes on every row and no scorer reads it: gated columns are `p_link`, `z_src`, `z_dst` on pre-cutoff rows; the gate runs in its own step before the cells (two embedding sets at its peak), then the original set is freed.
- **Calibration equality** holds because every fitted object reads pre-cutoff rows only and the pre-cutoff stream, coupling and TGN outputs are unchanged; the expanding per-cell reference statistics of test rows are not fitted objects and do include planted rows; `injection_record` stores, per group, the largest share of other groups' planted rows in the reference cells its rows used.
- **Coupling and controls on the injected stream** are recomputed (`reference_overlap` with the S4.3 context); `counting_controls` checks its overlap frame against the events, as `_checked_coupling` does.
- **Signs.** Tier-1 single rules and each ECDF of the rank average are signed on validation rows like the controls; `direction` is recorded. NaN control or rule values rank last (min finite minus 1), counted per view.
- **Cold start.** Planted rows that are cold at k = 3 are counted per group and scored on the `total_cold` line (G11), never in the main ranking; `recall_at_n` uses k = the scored planted rows of the view.
- **Bootstrap.** Clusters are (injection_seed, cartel_id); negatives keep weight 1 in every draw; the delta is computed per realisation on its own rows and averaged with weights from the resampled cartels. Cartels without a scored planted row are counted and left out; a group with fewer than 5 such cartels gets no interval.
- **Confound readings.** Under option A, `s_geom` is a per-cell z-score of the coupling share, so curvature and the coupling control move together, and a curvature gain on planted cartels could just mark topically random pairs. D4 therefore adds, per group: the curvature delta within deciles of the endpoints' SPECTER2 cosine, and a null-pair reading (for each planted (u, v), a pair (u, v') with v' drawn by the same pool and age rule outside every cartel; its coupling share computed on the injected stream without adding the pair; AUROC of planted vs natural next to null vs natural).
- **Node-level detectors** score an event by `max(score(u), score(v))`, so members' natural events inherit their scores: the injection tables add a per-paper reading (members vs non-member papers with a natural test event, paper score = max of its event scores) and an event view without natural events touching any member.
- **PyGOD scale.** GADNR's (N, 64, 64) tensor is about 30 GB at 1.83 million nodes and DOMINANT is dense N x N, so neither runs at full size without the bound check; CoLA gets a 2-epoch probe whose projection above 3 hours goes to Maor. Node features: the TGN's PCA-172 node file `ml_full_node.npy` (aligned to node indices; `baselines.pygod.features: pca_172`), so PyGOD sees the same node vectors as the TGN.
- **Not planted:** the spec's crude clique variant (`inject.inject_clique`): G17 names six groups; listed as open in `PROGRESS.md`.

---

## Part 1: code (laptop, test-first)

Run tests with `.venv/Scripts/python.exe -m pytest <files> -q` from the repo root, after the DeskFlow outbox check.

### Task 0: Ledger and records (done in the plan commits)

`PROGRESS.md`: ledger rows G17 to G23 with Maor's words and date; S4.4 and S4.5 rows name this plan.

### Task 1: Six planted groups in one stream

**Files:** Create `src/citecurv/eval/inject_run.py`; Modify `src/citecurv/eval/inject.py` (`inject_cartel(..., age_ref_days=None)`); Test `tests/test_inject_run.py`.

**Interfaces:**
- Consumes: `inject.inject_cartel`, `inject.OBVIOUSNESS`.
- Produces:
  - `GROUPS` (G17 order); `WINDOW_FRACTIONS = {"blatant": 0.25, "moderate": 0.5, "subtle": 1.0}` (G21).
  - `inject_cartel(..., age_ref_days: int | None = None)`: with a value, natural ages come from events with `w0 - age_ref_days <= t < w0` (None keeps today's behaviour, so existing tests stay green).
  - `plant_groups(events, works, cutoff: int, r: int, *, node_ids, exclude_ids, context_max_id: int, cited_dates: pd.DataFrame, n_cartels: int = 10) -> PlantedStream`. Group k calls `inject_cartel(natural events, works restricted to node_ids, n_cartels, seed=r * 100 + k, t_min=cutoff + 1, window_days=round(WINDOW_FRACTIONS[level] * L), age_matched=..., recipient_pool=works ∪ cited_dates (concepts None, is_retracted_oa False), age_ref_days=365, exclude_ids=exclude_ids | earlier members, **other OBVIOUSNESS keys)`; planted rows renumbered as in Design notes.
  - `@dataclass PlantedStream`: `events` (natural plus planted, `(t, event_id)` order), `truth` (`event_id, group, cartel_id`), `cartels` (inject's table plus `group`, `effective_window_days`, `n_member_days`, `n_events`), `meta` (`r`, `cutoff`, `L`, `window_days` per level, `n_planted` per group, `t_end`, `id_base`).
  - `planted_checks(planted, works, event_labels, *, k=3) -> dict` per group: n planted, n scored at k, cartels with 0 events, KS distance of planted vs natural cited ages, `dst_age` AUROC on the primary and the all-negatives view, `dst_in_slice` AUROC on the all-negatives view; and `stop_reasons(checks) -> list[str]` (fewer than 30 scored planted events in a group, a cartel with 0 events, G22's age rule).

- [ ] **Step 1: Write the failing tests** on the synthetic stream of `citecurv.data.synthetic`, cutoff at its 70 % time quantile, a context built by `build_context` on the natural stream, and a `works` frame missing the cited-only works:
  - `test_plant_groups_puts_every_event_after_the_cutoff` (natural rows unchanged byte for byte).
  - `test_groups_are_disjoint` and `test_members_avoid_labelled_papers_and_non_nodes`.
  - `test_planted_ids_avoid_context_rows` and `test_planted_ids_differ_across_realisations`.
  - `test_injected_stream_screens_with_context` (`forman_screen` and `reference_overlap` on `planted.events` with the context do not raise; fails without the renumbering).
  - `test_windows_follow_the_test_period` (window_days per level = round(f x L); `effective_window_days` recorded).
  - `test_age_reference_window_limits_the_natural_ages` and `test_age_matching_dates_cited_only_works`.
  - `test_plant_groups_is_reproducible`; `test_stop_reasons_fire` (each rule on a crafted check dict).
- [ ] **Step 2: Run and see them fail.** **Step 3: Implement.** **Step 4: Run** `tests/test_inject_run.py tests/test_inject.py`: PASS.
- [ ] **Step 5: Commit** `feat(eval): plant six cartel groups after the cutoff in one stream`.

### Task 2: Injected DyGLib dataset

**Files:** Modify `src/citecurv/tgn/convert.py` (add `inject_dyglib_dataset`); Test `tests/test_tgn_inject.py`.

**Interfaces:**
- Produces: `inject_dyglib_dataset(data_dir, name, planted: pd.DataFrame, out_dir, out_name, *, seed=0) -> dict`. `planted`: `event_id, src_id, dst_id, t`. Writes `ml_<out_name>.*`: node file copied byte for byte; idmap `work_id` unchanged; planted rows get their works' existing node indices, `label` 0, edge feature `direction` = 1.0; row order as in Design notes; `idx` 1..M; idmap `event_id` in file order; meta `n_events`, `n_planted`, `source_name`, `t_min`, `t_max`. `ValueError` when a planted work has no node index or an id collides.

- [ ] **Step 1: Tests** on `to_jodie(events10, (ids, vecs), tmp_path, "toy")` with distinct node vectors: `test_injected_dataset_keeps_node_indices` (a `to_jodie` rerun on the union stream gives a different node file, so the test can fail), `test_planted_rows_share_their_source_chunk` (a toy day larger than `max_batch_size`, chunks by `infer.batch_boundaries`: each planted row in its citing paper's chunk), `test_rejects_unknown_works_and_id_collisions`.
- [ ] **Step 2: Fail. Step 3: Implement. Step 4: Run** with `tests/test_tgn_shuffle.py tests/test_convert.py`. **Step 5: Commit** `feat(tgn): append planted events to a DyGLib dataset`.

### Task 3: Injected TGN outputs with a drift gate

**Files:** Modify `src/citecurv/tgn/infer.py` (add `injected_tgn_outputs`); Test `tests/test_tgn_inject.py`.

**Interfaces:**
- Produces: `injected_tgn_outputs(orig_scores, orig_emb, inj_scores, inj_emb, events_injected, cutoff, *, drift_tol: float) -> tuple[pd.DataFrame, dict, dict]`: the injected scoring's scores and embeddings in the canonical order of `events_injected` (checked in place when already in that order, else reordered); report `n_pre`, `n_test`, `n_planted`, `pre_max_abs_diff_{p_link, z_src, z_dst, neg_p_link}`. Raises when a gated column exceeds `drift_tol`, when an event is missing, or when the pre-cutoff id sets differ.

- [ ] **Step 1: Tests** `test_injected_outputs_gate_embeddings_not_negatives` (pre-cutoff `neg_p_link` off by 0.5: no raise; `z_src` off by 1e-9 with tol 1e-12: raise), `test_injected_outputs_follow_the_canonical_order`, `test_injected_outputs_need_every_event`. **Step 2-4.** **Step 5: Commit** `feat(tgn): injected-stream outputs with a pre-cutoff drift gate`.

### Task 4: Counting controls, the embedding cosine, run loading

**Files:** Create `src/citecurv/eval/controls.py`; Modify `src/citecurv/eval/baselines/tier2_xgb.py` (`embedding_cosine`), `src/citecurv/pipeline.py` (`load_run_result`), `notebooks/50_eval.ipynb` cell 22 (calls `counting_controls`); Test `tests/test_controls.py`, `tests/test_tier2_xgb.py`, `tests/test_pipeline_load.py`.

**Interfaces:**
- Produces:
  - `counting_controls(events, context, overlap) -> dict[str, pd.DataFrame]`: keys `coupling_share`, `cited_ref_count`, `citing_ref_count`, `dst_age`, `ref_known` (formulas of cell 22 at 47b8ec8); raises when `overlap`'s `(event_id, src_id, dst_id, t)` do not match `events`.
  - `embedding_cosine(events, embeddings, *, chunk_events=500_000)`: vectors kept float32, L2 norms once, dot products per chunk (float64 inside a chunk only).
  - `load_run_result(run_dir) -> RunResult`: scores (with split and cold_start), metrics, resolved config from a run folder; components and curvature None; accepted by `evaluate_baseline`, `baseline_views`, `baseline_record`.
- [ ] **Step 1: Tests** `test_controls_equal_the_c6_formulas`, `test_controls_refuse_a_stale_overlap`, `test_embedding_cosine_chunked_equals_unchunked` (rtol 1e-6), `test_embedding_cosine_peak_memory` (tracemalloc bound on a 200,000 x 64 toy), `test_loaded_run_evaluates_like_the_in_memory_run` (synthetic matrix run); `tests/test_eval_notebook.py` still passes. **Step 2-4.** **Step 5: Commit** `feat(eval): controls as a function, chunked embedding cosine, run loader`.

### Task 5: Injection evaluator and tables

**Files:** Create `src/citecurv/eval/report_s45.py`; Modify `src/citecurv/eval/ablation.py` (`KINDS` gains `"injection"`; `tables` keeps kind "injection" and group "injection" out of main, ablation, curvature_delta, obviousness, components and learned_vs_fixed, and adds `injection_main`, `injection_delta`, `injection_papers`, `injection_capped`, `injection_confounds`; `main(--tables SRC [SRC ...])`); Test `tests/test_report_s45.py`.

**Interfaces:**
- Consumes: `metrics.ranking_metrics`, `metrics._paper_metrics`, `report_s43._directed`, Task 1's `truth`, Task 4's `load_run_result`.
- Produces:
  - `group_view(scores, truth, event_labels, group, *, part_rows, in_slice: pd.Series | None) -> pd.DataFrame` (`event_id, score, y`): part rows minus retraction-labelled rows minus other groups' planted rows; with `in_slice`, negatives only where the cited work is a slice work (primary view, G22).
  - `injection_record(method, method_kind, scores, truth, event_labels, run_dir, *, injection_seed, snapshot, ks=(100, 1000)) -> dict`, kind "injection", per group and view: `ranking_metrics`, `recall_at_n`, `n_pos`, `n_pos_cold`, `n_nan`, `cartels_hit_at_1000`, the cross-group reference share; controls and rules signed on validation rows, NaN last; model cells read `total`, the cold line `total_cold`. Written with `write_run` under `s45/runs/<method>_inj<r>/`.
  - `cartel_delta(runs_by_r: dict[int, tuple[str, str]], truth_by_r, event_labels, *, n_draws=1000, seed=0) -> dict` (run folders of `full` and `no_curvature` per realisation), per group and view.
  - `confound_readings(run_dirs, truth_by_r, events_by_r, embeddings, context, *, seed=0) -> dict`: cosine-decile deltas and the null-pair reading (Design notes).
- [ ] **Step 1: Tests:** `test_group_view_drops_other_groups`, `test_group_view_drops_retraction_labelled_rows`, `test_primary_view_keeps_in_slice_negatives_only`, `test_recall_at_n_on_a_toy_ranking`, `test_cold_planted_rows_are_counted_not_ranked`, `test_nan_control_ranks_last_and_is_counted`, `test_cartel_delta_never_drops_all_negatives`, `test_same_cartel_id_in_two_realisations_are_two_clusters`, `test_null_pairs_avoid_every_cartel`, `test_tables_with_three_injected_realisations` (S4.3-style runs plus three realisations' injected runs and records: main, ablation and curvature_delta tables unchanged; no raise). **Step 2-4** (with `tests/test_ablation.py tests/test_report_s43.py`). **Step 5: Commit** `feat(eval): per-group planted-cartel evaluation and tables`.

### Task 6: Model cells on an injected stream

**Files:** Modify `src/citecurv/eval/inject_run.py` (add `run_injected_cells`, `injected_calibration`); Test `tests/test_inject_run.py`.

**Interfaces:**
- Produces:
  - `run_injected_cells(planted, data, tgn, out_dir, *, context, coupling, cells=("full", "no_curvature", "full_learned"), cfg, tags) -> list[str]` (run folders): `run_matrix(cells, [0], ..., context=context, coupling=coupling)` on `planted.events` with the retraction labels and Task 3's outputs into `out_dir/inj<r>/runs/`; raises when `coupling` does not match `reference_overlap(_canonical_events(planted.events), context=context)` in rows and ids; tags as Global Constraints.
  - `injected_calibration(inj_run_dir, base_run_dir) -> dict` (a `gate`): weights, ZStats, thresholds and cold-start fitted parts equal.
- [ ] **Step 1: Tests** on the synthetic fixture with context and a fake TGN output (`static_cosine` stand-in only in the test): `test_injected_run_calibrates_like_the_base_run` (`injected_calibration` passes; the planted truth is never an argument of `run_pipeline`), `test_injected_cells_refuse_a_natural_coupling`, `test_injected_run_scores_every_planted_event`. **Step 2-4.** **Step 5: Commit** `feat(eval): model cells on an injected stream`.

### Task 7: Baseline driver, snapshots, the capped subgraph, PyGOD runner

**Files:** Create `src/citecurv/eval/baselines/run_s44.py`; Modify `configs/default.yaml` (`baselines.cap: {max_nodes: 10000, pos_cap: 200, neg_ratio: 4, nbr_quota: 3, reserve: 250, seed: 0}` (worst case 2 x (200 + 800) endpoints x (1 + 3) = 8,000 nodes plus 2 x 250 x (1 + 3) = 2,000 reserve nodes = 10,000; the builder checks this bound before drawing) and `baselines.pygod.features: pca_172`, PROVISIONAL), `src/citecurv/eval/orc_job.py` (generalise its child runner: `run_child(target, args, *, heartbeat, rlimit_as_frac=0.8)`); Test `tests/test_run_s44.py`.

**Interfaces:**
- Consumes: `tier1_stats.compute_features`, `tier1_stats.rule_scores`, `tier1_stats.rank_average`, `tier2_xgb.build_features`, `tier2_xgb.fit_predict`, `pygod_tier.snapshot_graph`, `pygod_tier.score_pygod`, `report_s43._directed`.
- Produces:
  - `tier_scores(events, works, embeddings, split, event_labels, *, seed=0) -> tuple[dict[str, pd.DataFrame], dict]`: `tier1_rank_avg` (train rows as ECDF reference, each part signed on val), signed `tier1_<feature>` rules, `xgboost` (train rows, retraction labels); features whose reference values are all NaN (self_citation without authorships) dropped and listed in the returned info.
  - `snapshot_time(track, cutoff, events) -> int` (G19).
  - `capped_subset(events, positives: set, scored_rows, split, *, t_snap, max_nodes, pos_cap, neg_ratio, nbr_quota, reserve, labelled_train: set, seed) -> CappedSubset` (`node_ids`, `event_ids`, `reserve_ids`, `meta` with class counts, base rate, nodes by role); G23's rule; on the injection track `pos_cap` is split evenly over the groups.
  - `pygod_memory_bound(detector, n_nodes, dim, hid=64) -> float` (bytes) and `pygod_scores(detector, events, node_features, t_snap, *, node_ids=None, seed=0, **kw) -> pd.DataFrame` (nodes without a feature row get zeros, counted).
  - `evaluate_on_rows(frames: dict[str, pd.DataFrame], event_ids) -> None`: raises when a method frame misses a subset row.
- [ ] **Step 1: Tests:** `test_snapshot_time_follows_the_track`, `test_capped_subset_is_label_blind` (with a hub positive: in-subgraph degree AUROC within 0.02 of full-snapshot degree AUROC on the same rows, and 0.5 ± 0.02 over 20 label permutations), `test_capped_subset_uses_t_snap`, `test_capped_subset_raises_instead_of_truncating`, `test_capped_rows_are_shared_by_every_method`, `test_tier_scores_use_train_rows_only` (changing a test label changes no score), `test_tier_rules_are_signed_on_validation`, `test_all_nan_feature_is_dropped`, `test_child_runner_survives_a_child_out_of_memory` (a child that allocates past its limit: the parent gets a record, not a crash), `importorskip` tests for XGBoost and PyGOD on a toy graph. **Step 2-4.** **Step 5: Commit** `feat(baselines): S4.4 driver, label-blind capped subgraph, PyGOD child runner`.

### Task 8: CurvGAD input and masks

**Files:** Create `src/citecurv/eval/baselines/curvgad_io.py`; Create `notebooks/55_curvgad.ipynb` (sealed environment of `curvgad_notes.md` section 2, cached on Drive after the first build; CUDA DGL check first, the CPU recipe on High-RAM when it fails; driver of section 5; a second run with test-mask labels permuted, whose node scores must be identical); Test `tests/test_curvgad_io.py`.

**Interfaces:**
- Produces: `curvgad_input(subset, events, node_features, t_snap, paper_labels: set, split, path) -> dict` writing the npz of notes 4.1 with masks by notes 4.3; returns class counts per mask; returns `{"status": "not run", "reason": ...}` instead of writing when the train mask has fewer than 20 positives (G23). On the injection track `paper_labels` are retraction-labelled papers only.
- [ ] **Step 1: Tests** `test_masks_follow_section_4_3`, `test_too_few_train_positives_is_a_record_not_a_crash`, `test_injection_track_never_labels_planted_members`. **Step 2-4.** **Step 5: Commit** `feat(baselines): CurvGAD input with leak-free masks`.

### Task 9: Notebook cells, runbook, guard test

**Files:** Modify `notebooks/50_eval.ipynb` (cell 2: `CITECURV_PYGOD=1` installs `pygod==1.1.0 torch_geometric==2.6.1`, then `--no-deps torch_scatter==2.1.2 torch_sparse==0.6.18 -f https://data.pyg.org/whl/torch-<major.minor>.0+<cuda>.html`, asserts versions, stops when the wheel page is missing; cells for D1 to D4), `docs/colab_runbook.md`, `tests/test_eval_notebook.py`.
- Allowed write roots of the new cells: `eval/s44/`, `eval/s45/`, `tgn/data_inj<r>/`, `tgn/infer/TGN_full_seed0_inj<r>/`; no new cell writes under `eval/matrix/`. The plant cell writes `eval/s45/inj<r>/{truth,cartels,planted_events}.parquet` and `meta.json` with sha256 values; later cells verify them. Every method frame of D3 goes to `eval/s45/inj<r>/scores/<method>.parquet`.
- [ ] **Step 1:** guard test first; **Step 2:** cells; **Step 3:** notebook tests; **Step 4: Commit** `feat(notebook): S4.4/S4.5 cells and runbook`.

---

## Part 2: Colab runs (each step on Maor's word, after the previous step's report)

Rates: CPU High-RAM about 0.26 units an hour, L4 about 1.94 (measured 2026-11-19, 11-24). Measured references: C3 about 12 minutes per cell at peak VmRSS about 36 GB; C5b (one stream re-scored) about 22 minutes; C5c (two cells) 33 minutes; C6 4.65 hours. Projections below are rough, from those rates. First, Drive free space: about 40 GB needed for three realisations (embeddings and DyGLib files).

| Step | Runtime | Projected | Units (rough) |
|---|---|---|---|
| D0 | CPU 2026.07 | 0.5 h | 0.15 |
| D1 | CPU 2026.07, then PyGOD probes | 1.5 to 2.5 h | 0.6 plus probes |
| D2 | L4 or CPU, sealed | 1 to 2 h | up to 4 |
| D3.0 | CPU | 1 h | 0.3 |
| D3 | L4 one session, then CPU per r | 1.3 h L4, 2 h CPU per r | 2.5 plus 1.6 |
| D4 | CPU | 5 to 6 h | 1.6 |

- [ ] **D0. Suite on Colab** (CPU, `CITECURV_PYGOD=1`), MAX_HOURS 1. Verify: 0 failed apart from the known one; XGBoost and PyGOD tests among the PASSED.
- [ ] **D1. Real-label baselines**, MAX_HOURS 4. CPU: `tier_scores` (tier-1 features written to `eval/s44/tier1_features.parquet` before XGBoost); records against `load_run_result(real_orcdir/runs/full_0)`. PyGOD (same runtime, child processes): bounds printed; GADNR skipped at full size when its bound exceeds half the RAM ("does not fit (bound)"); CoLA 2-epoch probe, projection above 3 h to Maor; the capped subgraph (cutoff snapshot) for DOMINANT and any detector that did not fit. Verify: one record per method, every one on the same scored test rows; capped table with its base rate.
- [ ] **D2. CurvGAD** (`55_curvgad`), MAX_HOURS 3: train-mask class counts first (G23 stop); `pip freeze`, commit, wall-clock per epoch, peak memory; the permuted-label check. Verify: scores for every subset row, or the "not run" record.
- [ ] **D3.0. Plant and check, CPU**, MAX_HOURS 2: `plant_groups` for r = 0, 1, 2; `planted_checks` and `stop_reasons`; truth files written. Verify: report per group to Maor; any stop reason stops here.
- [ ] **D3. Injection, per realisation.** L4 (one session for r = 0, 1, 2), MAX_HOURS 2: `inject_dyglib_dataset` into `tgn/data_inj<r>/`, `infer_tgn(TGN_full_seed0, ..., "full_inj<r>", out_dir=tgn/infer/TGN_full_seed0_inj<r>, device="cuda", seed=0)` on the C5b stack (`drift_tol` 1e-12; another stack: re-score the original first and set the tolerance as in C5). CPU per r, MAX_HOURS 4: `injected_tgn_outputs` gate; injected coupling; `run_injected_cells`; `injected_calibration`; `counting_controls`, `tier_scores`; then PyGOD and the capped route on the end-of-test snapshot; CurvGAD on the injection subset. Verify per r: drift and calibration gates PASS; every method frame saved. Report after r = 0 before r = 1's CPU step.
- [ ] **D4. Report and tables** (CPU), MAX_HOURS 8: `report_s45` records, `cartel_delta`, `confound_readings`; `python -m citecurv.eval.ablation --tables eval/matrix/real_orcdir eval/s44 eval/s45 --banner "<G3, G11, G17 to G23, windows scaled to the test period, option A coupling note, self-citation off>"`; copy to `results/s44_s45_2026-11/`; numbers into `PROGRESS.md`. Verify: the S4.3 main and ablation tables unchanged; every injection group has both views.

## Afterwards (not in this plan)

The clique variant; S4.6 label-sensitivity run; S4.7 top-50 review packet; S4.8 checkpoint; S4.9 results pack.
