# S4.4 Baselines and S4.5 Planted Cartels (full run) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Revision 3 (2026-11-29), after review rounds 1 and 2** (round 1: REVISE, REVISE, conditional PASS; round 2: REVISE x 3; reports outside the repo, session notes folder `plan-review/s44s45/`). Maor's decisions G17 to G26; every other change is a ruling under "Design notes".

**Goal:** Score the comparison methods of S4.4 on the full run's test events, and run the planted-cartel test of S4.5 on the real stream (three realisations, six cartel groups each), with every number regenerating from run artifacts through one metric code path and every comparison carrying a paired interval.

**Architecture:** Two tracks share one table code path (`eval.ablation.tables`). Real-label track: signed tier-1 rules, XGBoost and PyGOD on the cutoff snapshot, CurvGAD in a sealed environment on a label-blind star-sampled subgraph, evaluated with `pipeline.evaluate_baseline` against S4.3's `full` runs loaded from their folders, with the S4.3 masked views and paired intervals. Injection track: plant six disjoint groups per realisation after the cutoff and check them on the CPU (dry run with stop rules and top-ups), write the DyGLib files and the capped subsets on the CPU, re-score the three streams with seed 0's TGN in one L4 session behind a drift gate, then per realisation on the CPU: merge pre-cutoff TGN outputs from the original, run the model cells with the S4.3 labels and context, gate calibration against base cells from the same host, and score controls and baselines; evaluate every method per group. No new TGN training; XGBoost and CurvGAD's classifier term are the only label-fitted baselines (training-split retraction labels); PyGOD fits unsupervised.

**Tech Stack:** Python 3.12 (Colab runtime 2026.07, CPU High-RAM about 51 GB); pandas, numpy, xgboost (Colab image); GPU re-scoring on the stack that made seed 0's stored scores (python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, NVIDIA L4); PyGOD 1.1.0 with torch_geometric 2.6.1 on runtime 2026.07 (torch 2.11.0+cu128, where smoke Block D passed on 2026-11-11), never in a TGN session; CurvGAD at commit 81a9d94 in its own environment (`curvgad_notes.md` section 2).

**Spec:** `IMPLEMENTATION_PLAN.md` S4.4, S4.5, S4.6, S4.8; module docstrings of `src/citecurv/eval/inject.py` (design notes 1 to 5), `src/citecurv/eval/baselines/pygod_tier.py`, `tier1_stats.py`, `tier2_xgb.py`; `src/citecurv/eval/baselines/curvgad_notes.md` sections 4 to 7; `docs/score_components.md`; ledger rows G3, G7, G9 to G26 in `PROGRESS.md`; the S4.3 plan `docs/superpowers/plans/2026-11-25-s43-ablation-matrix.md` (C5 and C5c are the precedent for re-scoring a changed stream and for same-session base runs).

## Global Constraints

- **G17 (Maor, 2026-11-29, "All as recommended"):** three injection realisations r = 0, 1, 2; each one stream with six groups `{plain, age_matched} x {blatant, moderate, subtle}`, 10 cartels per group (more only under G25), all planted events with `t > CUTOFF`; groups planted in the order `plain/blatant, plain/moderate, plain/subtle, age_matched/blatant, age_matched/moderate, age_matched/subtle`; each group excludes the members of earlier groups and of earlier realisations.
- **G18:** every injected stream is re-scored with seed 0's TGN checkpoint only; the model cells on it use those outputs.
- **G19:** injection track: static detectors see events with `t <= T_END` (last test day); real-label track: the cutoff snapshot (book 3.3). Snapshots hold event rows only, never context rows; every table row names its snapshot.
- **G20:** a detector that does not fit the full graph runs on one shared capped subgraph per track and realisation (`max_nodes` 10,000, PROVISIONAL), reported in its own table (group "capped") with every other method scored on the same rows. DOMINANT always capped; CoLA probed at full size; GADNR checked against its memory bound first. CurvGAD "as released" (curvgad_notes R4).
- **G21 (Maor, "Yes all"):** `window_days = round(f x L)`, f = 0.25 / 0.5 / 1.0 for blatant / moderate / subtle, L = last publication day of `works` minus `CUTOFF + 1` (about 276 days); size, density and reciprocity of `inject.OBVIOUSNESS` unchanged.
- **G22 as amended by G24 (Maor, 2026-11-29, "Yes"):** natural cited ages for age-matched groups come from natural citations made in the 365 days before each cartel's window whose cited work is a slice work with a publication date (the primary view's own population); recipients are slice works that are DyGLib nodes. Primary view: planted citations against natural test citations whose cited work is a slice work; the all-negatives view beside it, with the all-cited-works age distribution reported as a diagnostic (`share_of_draws_above_cap`). An age-matched group whose `dst_age` control AUROC on the primary view lies outside [0.40, 0.60] stops the run for Maor.
- **G23 as extended by G26 (Maor, "Yes all" and "Yes"):** the capped subgraph is drawn label-blind (Task 8): P positives and 4P negatives from the scored, non-cold test rows (cold flags come from the events alone, k = 3), shuffled together; every endpoint gets the same neighbour quota q of snapshot edges; the edge set is a star sample (Design notes). A reserve of R labelled training-period papers (not endpoints of val or test events) and R unlabelled ones, same quota, split 80 / 20 (seeded) into CurvGAD's train and val masks; on the injection track labelled reserve papers also enter the test mask, for CurvGAD's internal metric only (they are not scored rows). When any mask lacks a class (train positives under 20, val or test single-class), CurvGAD is recorded as "not run" and the case goes to Maor.
- **G25 (Maor, 2026-11-29, "Yes"):** a group with fewer than 40 scored planted citations gets 10 more cartels (seeds `r * 100 + k + 10 * j`, j = 1, 2, ...) until it has at least 40, capped at 50 cartels per group (still short: reported with a "too few scored rows" mark). In every realisation, the cold planted citations are scored on a second cold line by two extra cells, `full_cold2` (`scoring.cold_start_components: [s_embed, s_geom]`) and `no_curvature_cold2` (`[s_embed]`), so a curvature delta exists on cold rows (injection track only; the S4.3 default `[s_geom]` is unchanged elsewhere).
- Labels: planted truth never reaches a scorer, calibration, sign rule or fitted baseline. Model cells, controls and XGBoost read the retraction labels exactly as in S4.3; signs of controls and tier-1 rules come from validation rows (`report_s43._directed`); XGBoost fits on train rows.
- Members: DyGLib nodes (idmap `work_id`), not `is_retracted_oa`, not an endpoint of any positive event of `event_labels.parquet`; the real works table has no authorships, so author-disjointness and the self-citation rule are off (banner).
- Seeds: XGBoost 0; PyGOD detectors 0; CurvGAD 0 to 4 on the GPU (seed 0 only on the CPU fallback, recorded).
- Screen, ORC and cold-start settings as in S4.3 (G15, k = 3); option A cells; the S4.3 context rows with the same `context_hash`.
- `TAGS`: as S4.3 plus `injection_seed`, the injected stream's `data_hash`, the injected coupling hash, `planted_sha256`, and for GPU steps python, torch, CUDA and GPU name. Injected model runs: `group: "injection"`, `level: "inj<r>"`; capped records: `group: "capped"`, `track: "real" | "inj<r>"`.
- Colab runs and paid compute only on Maor's word in chat; pushes need no word (2026-11-29). Every Colab step has a `MAX_HOURS` watchdog, `drive.flush_and_unmount()`, then releases the runtime; memory-risky work runs in a child process watched by the kernel (Task 2).
- Public repository: the partner appears only as "Natboa"; `git grep -i` for the real name finds nothing before each commit.
- Laptop test runs read DeskFlow's outbox first. Known laptop failures: the 24 of 2026-11-23 (missing scipy, sklearn, xgboost). POSIX-only and sklearn tests are `skipif` on the laptop and listed by name as must-PASS in D0.

## Review Focus

1. **A planted event reaching training or calibration.** Expected: every planted `t > CUTOFF`; pre-cutoff TGN outputs taken from the original; ZStats, thresholds, weights, the learned head, the ridge and the cold-start fitted parts of every injected cell equal those of its base cell run on the same host; per-cell reference statistics of test rows include planted rows by design. Pinned by `test_plant_groups_puts_every_event_after_the_cutoff` (Task 3), `test_injected_run_calibrates_like_the_base_run` (Task 6), the real-data gate `injected_calibration` (D3).
2. **Planted rows that break the real inputs.** Expected: planted ids above every natural and context id, unique across groups and realisations; every planted endpoint a DyGLib node; the injected stream screens with the S4.3 context; node file byte-identical; pre-cutoff file rows unchanged; each citing paper's rows of a test day form one block. Pinned by `test_planted_ids_avoid_context_rows`, `test_planted_endpoints_are_nodes` (Task 3), `test_injected_dataset_keeps_node_indices`, `test_planted_blocks_do_not_cross_chunk_boundaries` (Task 4).
3. **TGN drift, and kernel memory during the gate.** Expected: pre-cutoff `p_link` (and `z_src`, `z_dst` on the same stack) within `drift_tol`, compared in chunks; peak two embedding sets plus one chunk; `neg_p_link` reported only. Pinned by `test_injected_outputs_gate_embeddings_not_negatives`, `test_injected_outputs_gate_peak_memory` (Task 5).
4. **Groups, realisations or members contaminating views and intervals.** Expected: disjoint members across groups and realisations; each group's view drops other groups' planted rows; bootstrap clusters are (realisation, cartel) holding the cartel's planted rows and the natural events touching its members; other negatives at weight 1. Pinned by `test_groups_are_disjoint` (Task 3), `test_group_view_drops_other_groups`, `test_cartel_delta_never_drops_all_negatives` (Task 7).
5. **A capped subgraph whose shape encodes the label.** Expected: star-sampled edges only; in-subgraph degree and clustering rank positives no better than the full snapshot does on the same rows; real-data gate `capped_label_blind`; every method on identical rows; AUROC headline, AP and P@k re-weighted to the natural base rate. Pinned by `test_capped_subset_is_label_blind_on_a_planted_cartel`, `test_capped_rows_are_shared_by_every_method` (Task 8).

## Design notes (adjudications of rounds 1 and 2)

- **Ids.** Planted rows renumbered in `plant_groups` from `base = max(natural ids, context ids) + 1 + r * 10**7`; `cartel_id = r * 10000 + k * 100 + c`. Each `inject_cartel` call receives the natural stream (ages, pair checks); only its planted rows are kept.
- **Row placement in the DyGLib file.** Pre-cutoff days are copied unchanged (asserted). Per test day, each citing paper's natural and planted rows form one contiguous block; a block that would cross a chunk boundary of the final file (`infer.batch_boundaries`, `max_batch_size`) starts at that boundary; blocks longer than a chunk are counted in the meta. Natural test-day rows may move within their day. The pipeline keeps its canonical `(t, event_id)` order; components look TGN outputs up by `event_id`, so no reorder is done; injection views break score ties by a seeded hash of `event_id`.
- **TGN outputs.** Pre-cutoff rows (scores and embeddings) come from the original seed-0 outputs and post-cutoff rows from the injected scoring, as in `merge_shuffled_tgn`, copied in place by chunk (pre-cutoff file rows are a common prefix). Gated on pre-cutoff rows: `p_link` always; `z_src`, `z_dst` on the same stack (another stack: the original is re-scored with `save_embeddings=True` and each gated column's tolerance is 10 x its measured cross-stack maximum). `neg_p_link` changes because `infer_tgn` draws negatives from `np.unique(dst)` of its input, which planted recipients enlarge; it is reported, not gated (no scorer reads it).
- **Calibration across hosts.** The fitted objects compare exactly only on one host (`gate_shuffle_tgn` docstring, the C5c precedent). Each D3 CPU session compares `host_fingerprint()` with `full_0`'s tags; on a different host it reruns the base cells (`full`, `no_curvature`, `full_learned` seed 0 on the natural stream, about 36 minutes) and `injected_calibration` compares each injected cell with its same-session base cell; on the same host with S4.3's folders.
- **Coupling and controls** on the injected stream are recomputed (`reference_overlap` with the S4.3 context). `counting_controls` accepts an overlap frame keyed by `event_id` and checks `n_refs_dst` against the screen's `out_deg_dst`, as `_checked_coupling` does, so C6's `overlap_cache.parquet` (no src/dst/t columns) still works. `planted_checks` calls `counting_controls`, so the D3.0 stop reads the same `dst_age` that D4 reports.
- **NaN and signs, per method family.** Controls: validation sign, NaN last (the S4.3 rule). Tier-1 rules and rank-average parts: validation sign, the neutral mid-rank fill of `tier1_stats`. Every record carries `n_nan` per view and a finite-rows reading; the banner says `burst_z` is NaN on young cited papers (every plain planted row).
- **Cold start.** Cold planted rows are counted per group, scored on the `total_cold` line and on the G25 cold2 line, never in the main ranking; `recall_at_n` uses k = the view's scored planted rows and is skipped (n_pos 0 recorded) when k = 0.
- **Bootstrap.** Clusters (injection_seed, cartel_id) hold the cartel's planted rows and the natural events touching its members; other negatives keep weight 1 in every draw; the delta is computed per realisation and averaged with the resampled cartel weights; cartels without a scored planted row are counted and left out; fewer than 5 such cartels: no interval. The same function gives `full` minus `no_curvature`, `dst_age`, `coupling_share` and `xgboost`.
- **Real-track comparisons.** `masked_view_records` is generalised to any `(event_id, score)` frame, so every baseline and control gets S4.3's masks (without the top batches, unseen cited works, without record-less ids, citing works uncited at t); `paired_paper_bootstrap_both` (src, dst, batch keys) pairs each `full` seed with `best control`, `xgboost` and `tier1_rank_avg`; on the capped subset `full` with CurvGAD and DOMINANT. S4.8 reads these intervals.
- **Confound readings.** Under option A, `s_geom` is a per-cell z-score of the coupling share, so curvature and the coupling control move together, and a curvature gain on planted cartels could mark topically random pairs. D4 adds per group: the curvature delta within bins of the endpoints' SPECTER2 cosine (bin edges from the planted rows' quantiles, at least 20 planted rows per bin), and a null-pair reading (for each planted (u, v), a pair (u, v') drawn by the same pool and age rule outside every cartel; its coupling share from `overlap_of_pairs`, which queries pairs without adding them; AUROC of planted vs natural next to null vs natural).
- **Per-paper reading.** Event-level methods: paper score = mean of its event scores (the G10 aggregate, `metrics._paper_metrics(agg="mean")`); node-level detectors: the paper's own node score; members against non-member papers in the same bin of natural test-event count (1, 2-3, 4-7, 8-15, 16+), retraction-labelled papers excluded; each record carries a null AUROC from 200 permutations of event scores within the view; max is a secondary column marked "count-biased".
- **Capped subgraph edges.** `snapshot_graph` induces every snapshot edge between selected nodes, which on the injection track would hand the planted edges among truth-selected members to the detector. The subgraph is therefore a star sample: the edge of every sampled event (both classes) plus each endpoint's and reserve paper's q quota edges; `pygod_scores` and `curvgad_input` take this explicit edge list. Capped tables: AUROC is the headline; AP and P@k raw and re-weighted to the natural base rate (weights n_scored / n_sampled per class); cartel- or paper-clustered interval.
- **PyGOD scale.** GADNR's (N, 64, 64) tensor is about 30 GB at 1.83 million nodes and DOMINANT is dense N x N; CoLA gets a 2-epoch probe. Node features: the TGN's PCA-172 node file `ml_full_node.npy` (`baselines.pygod.features: pca_172`), zero rows for nodes without a vector, counted.
- **Not planted:** the spec's clique variant (`inject.inject_clique`); open in `PROGRESS.md`.

---

## Part 1: code (laptop, test-first)

Run tests with `.venv/Scripts/python.exe -m pytest <files> -q` from the repo root, after the DeskFlow outbox check.

### Task 0: Ledger and records (done in the plan commits)

`PROGRESS.md`: ledger rows G17 to G26 with Maor's words; S4.4 and S4.5 rows name this plan.

### Task 1: Controls, embedding cosine, run loader, paper metrics

**Files:** Create `src/citecurv/eval/controls.py`; Modify `src/citecurv/eval/baselines/tier2_xgb.py` (`embedding_cosine`), `src/citecurv/pipeline.py` (`load_run_result`), `src/citecurv/eval/metrics.py` (`_paper_metrics(..., agg="mean")`), `src/citecurv/curvature/overlap.py` (`overlap_of_pairs`), `notebooks/50_eval.ipynb` cell 22 (calls `counting_controls` on `overlap_cache.parquet`); Tests `tests/test_controls.py`, `tests/test_tier2_xgb.py`, `tests/test_pipeline_load.py`, `tests/test_overlap.py`.

**Interfaces:**
- Produces:
  - `counting_controls(events, context, overlap, screen=None) -> dict[str, pd.DataFrame]`: `coupling_share`, `cited_ref_count`, `citing_ref_count`, `dst_age`, `ref_known` (cell-22 formulas at 47b8ec8); `overlap` keyed by `event_id`; raises when its ids differ from `events` or its `n_refs_dst` differs from the screen's `out_deg_dst`.
  - `embedding_cosine(events, embeddings, *, chunk_events=500_000)`: float32 vectors, norms once, float64 per chunk only.
  - `load_run_result(run_dir) -> RunResult` (scores with split and cold_start, metrics, resolved config; components and curvature None), accepted by `evaluate_baseline`, `baseline_views`, `baseline_record`.
  - `_paper_metrics(s, positive, paper_ids, ks, agg="mean")` (`"max"` allowed).
  - `overlap_of_pairs(events, pairs, *, context) -> pd.DataFrame` (`n_refs_dst, n_shared, overlap` per pair at its t, without adding the pairs).
- [ ] **Step 1: Tests** `test_controls_equal_the_c6_formulas`, `test_controls_accept_the_overlap_cache_layout`, `test_controls_refuse_a_stale_overlap`, `test_embedding_cosine_chunked_equals_unchunked` (rtol 1e-6), `test_embedding_cosine_peak_memory` (tracemalloc, 200,000 x 64 toy), `test_loaded_run_evaluates_like_the_in_memory_run`, `test_paper_metrics_default_is_mean`, `test_overlap_of_pairs_equals_reference_overlap_on_removed_rows` (rows removed from a stream and queried as pairs equal `reference_overlap` on the full stream; scored rows' overlap byte-identical with and without queries); `tests/test_eval_notebook.py` still passes. **Step 2: Fail. Step 3: Implement. Step 4: Run.** **Step 5: Commit** `feat(eval): controls as a function, chunked cosine, run loader, pair overlap`.

### Task 2: Child runner for memory-risky work

**Files:** Create `src/citecurv/eval/child.py` (move `run_orc_job` out of `50_eval` cell 3 and generalise it); Modify cell 3 (imports it; the strings `tests/test_eval_notebook.py` pins stay); Test `tests/test_child.py`.

**Interfaces:**
- Produces: `run_child(module: str, job_path, *, heartbeat, poll_s=5, stale_s=300, wall_s=None, mem_budget=None) -> dict`: starts `python -m <module> <job.json>` with `start_new_session=True`; polls the process group's summed VmRSS every `poll_s`; kills the group (`killpg`) when it exceeds `mem_budget` (default MemAvailable at start minus 4 GB), when the heartbeat is older than `stale_s`, or past `wall_s`; returns `{"status": "ok" | "killed_memory" | "killed_stale" | "killed_wall" | "failed", ...}`; never sets `RLIMIT_AS`. `heartbeat_thread(path, state)` for children (phase, epoch counter, time).
- [ ] **Step 1: Tests** (`skipif` off POSIX): `test_child_runner_survives_a_child_over_budget`, `test_child_runner_kills_a_stale_child`, `test_child_runner_returns_the_child_result`. **Step 2-4. Step 5: Commit** `feat(eval): child runner with memory, heartbeat and wall limits`.

### Task 3: Planted groups

**Files:** Create `src/citecurv/eval/inject_run.py`; Modify `src/citecurv/eval/inject.py` (`inject_cartel(..., age_ref_days=None, age_dst_ids=None)`); Test `tests/test_inject_run.py`.

**Interfaces:**
- Consumes: `inject.inject_cartel`, `inject.OBVIOUSNESS`, Task 1's `counting_controls`.
- Produces:
  - `GROUPS`; `WINDOW_FRACTIONS = {"blatant": 0.25, "moderate": 0.5, "subtle": 1.0}`.
  - `inject_cartel(..., age_ref_days=None, age_dst_ids=None)`: natural ages from events with `w0 - age_ref_days <= t < w0` and, when `age_dst_ids` is given, cited work in that set (None keeps today's behaviour).
  - `plant_groups(events, works, cutoff, r, *, node_ids, exclude_ids, context_max_id, min_scored=40, max_cartels=50) -> PlantedStream`: group k calls `inject_cartel` with the natural stream, `works` restricted to `node_ids` (members and recipients alike), `t_min=cutoff + 1`, `window_days=round(WINDOW_FRACTIONS[level] * L)`, `age_matched`, `age_ref_days=365`, `age_dst_ids` = slice work ids, `exclude_ids` = given plus earlier groups' members, the other OBVIOUSNESS keys; G25 top-ups; renumbering per Design notes; asserts every planted endpoint is in `node_ids`.
  - `@dataclass PlantedStream`: `events`, `truth` (`event_id, group, cartel_id`), `cartels` (plus `group`, `effective_window_days`, `n_member_days`, `n_events`), `members` (set), `meta` (`r`, `cutoff`, `L`, `window_days`, `n_cartels`, `n_planted`, `n_scored`, `t_end`, `id_base`).
  - `planted_checks(planted, works, event_labels, *, context, coupling, cited_dates, k=3) -> dict` per group: n planted, n scored, cartels with 0 events, AUROC of every control (`counting_controls`, validation signs, NaN last) on both views, KS distance of planted vs natural cited ages, `share_of_draws_above_cap`, `share_recipients_dated_jan1`; `stop_reasons(checks) -> list[str]` (a group still under 40 scored after its top-ups is marked, not stopped; a cartel with 0 events; G24's age rule).
- [ ] **Step 1: Tests** on `citecurv.data.synthetic` (cutoff at the 70 % time quantile; context from `build_context`; a `works` frame missing cited-only works and holding a dated same-field slice work that is not a node):
  - `test_plant_groups_puts_every_event_after_the_cutoff` (natural rows unchanged byte for byte).
  - `test_groups_are_disjoint`; `test_realisations_share_no_member`.
  - `test_planted_endpoints_are_nodes` (the non-node work is never picked).
  - `test_planted_ids_avoid_context_rows`; `test_planted_ids_differ_across_realisations`.
  - `test_injected_stream_screens_with_context` (fails without renumbering).
  - `test_windows_follow_the_test_period`.
  - `test_age_source_is_in_slice_citations` and `test_age_reference_window_limits_the_natural_ages`.
  - `test_top_up_adds_cartels_until_min_scored` and `test_top_up_stops_at_max_cartels`.
  - `test_plant_groups_is_reproducible`; `test_stop_reasons_fire`.
- [ ] **Step 2-4** (`tests/test_inject_run.py tests/test_inject.py`). **Step 5: Commit** `feat(eval): planted cartel groups with checks and top-ups`.

### Task 4: Injected DyGLib dataset

**Files:** Modify `src/citecurv/tgn/convert.py` (`inject_dyglib_dataset`); Test `tests/test_tgn_inject.py`.

**Interfaces:**
- Produces: `inject_dyglib_dataset(data_dir, name, planted: pd.DataFrame, out_dir, out_name, *, cutoff, max_batch_size=2000, planted_sha256) -> dict`: node file byte-identical; idmap `work_id` unchanged; planted rows with their works' node indices, `label` 0, edge feature `direction` = 1.0; placement per Design notes; `idx` 1..M; idmap `event_id` in file order; meta `n_events`, `n_planted`, `n_long_blocks`, `planted_sha256`, `source_name`, `t_min`, `t_max`. `ValueError` on a planted work without a node index or an id collision.
- [ ] **Step 1: Tests** on `to_jodie(events10, (ids, vecs), tmp_path, "toy")` with distinct node vectors: `test_injected_dataset_keeps_node_indices` (a `to_jodie` rerun on the union stream gives a different node file), `test_pre_cutoff_rows_are_a_common_prefix`, `test_planted_blocks_do_not_cross_chunk_boundaries` (toy day larger than `max_batch_size`; chunks by `infer.batch_boundaries` on the written file), `test_rejects_unknown_works_and_id_collisions`. **Step 2-4** (with `tests/test_tgn_shuffle.py tests/test_convert.py`). **Step 5: Commit** `feat(tgn): append planted events to a DyGLib dataset`.

### Task 5: Injected TGN outputs

**Files:** Modify `src/citecurv/tgn/infer.py` (`injected_tgn_outputs`); Test `tests/test_tgn_inject.py`.

**Interfaces:**
- Produces: `injected_tgn_outputs(orig_scores, orig_emb, inj_scores, inj_emb, cutoff, *, drift_tol: dict, chunk_rows=250_000) -> tuple[pd.DataFrame, dict, dict]`: asserts the first `n_pre` event ids of both match; gates per Design notes in chunks (float32, running max); copies the original pre-cutoff rows into the injected arrays in place; returns the injected outputs in file order with `event_id`, and the report (`n_pre`, `n_test`, `n_planted`, `pre_max_abs_diff_{p_link, z_src, z_dst, neg_p_link}`, gated columns). Raises on a gated excess or a missing event.
- [ ] **Step 1: Tests** `test_injected_outputs_gate_embeddings_not_negatives`, `test_injected_outputs_take_pre_cutoff_rows_from_the_original`, `test_injected_outputs_gate_peak_memory` (tracemalloc bound: two sets plus one chunk, 200,000 x 64 toy), `test_injected_outputs_need_every_event`. **Step 2-4. Step 5: Commit** `feat(tgn): injected-stream outputs with a chunked drift gate`.

### Task 6: Model cells on an injected stream

**Files:** Modify `src/citecurv/eval/inject_run.py` (`run_injected_cells`, `injected_calibration`); Modify `src/citecurv/eval/ablation.py` (`EXTRA_CELLS` gains `full_cold2`, `no_curvature_cold2`); Test `tests/test_inject_run.py`.

**Interfaces:**
- Produces:
  - `run_injected_cells(planted, data, tgn, out_dir, *, context, coupling, cells=("full", "no_curvature", "full_learned", "full_cold2", "no_curvature_cold2"), cfg, tags) -> list[str]`: `run_matrix(cells, [0], ..., context=context, coupling=coupling)` on `planted.events` with the retraction labels into `out_dir/inj<r>/runs/`; raises when `coupling` does not match `reference_overlap(_canonical_events(planted.events), context=context)` in rows and ids.
  - `injected_calibration(inj_run_dir, base_run_dir) -> dict` (a `gate`): weights, ZStats, thresholds, learned head, ridge and cold-start fitted parts equal.
- [ ] **Step 1: Tests** on the synthetic fixture with context and a fake TGN output: `test_injected_run_calibrates_like_the_base_run` (every cell against its natural-stream run; the planted truth is never an argument of `run_pipeline`), `test_cold2_cells_give_a_cold_curvature_delta` (`no_curvature_cold2`'s `total_cold` finite where `full_cold2`'s is), `test_injected_cells_refuse_a_natural_coupling`, `test_injected_run_scores_every_planted_event`. **Step 2-4. Step 5: Commit** `feat(eval): model cells on an injected stream`.

### Task 7: Injection evaluator, real-track comparisons, tables

**Files:** Create `src/citecurv/eval/report_s45.py`; Modify `src/citecurv/eval/report_s43.py` (`masked_view_records` for any `(event_id, score)` frame), `src/citecurv/eval/ablation.py` (`KINDS` gains `"injection"`; `tables` keeps groups "injection" and "capped" and kind "injection" out of main, label_views, ablation, curvature_delta, obviousness, components, learned_vs_fixed; adds `injection_main`, `injection_delta`, `injection_papers`, `injection_confounds`, `capped`, `baseline_intervals`; `BUNDLE_KEYS` gains the new fields; `main(--tables SRC [SRC ...] --out OUT)`); Test `tests/test_report_s45.py`.

**Interfaces:**
- Consumes: `metrics.ranking_metrics`, `metrics._paper_metrics`, `report_s43._directed`, `report_s43.paired_paper_bootstrap_both`, `report_s43._Ranked`, Task 1's `load_run_result` and `overlap_of_pairs`, Task 3's `truth`.
- Produces:
  - `group_view(scores, truth, event_labels, group, *, part_rows, in_slice=None) -> pd.DataFrame` (`event_id, score, y`).
  - `injection_record(method, method_kind, scores, truth, event_labels, run_dir, *, injection_seed, snapshot, ks=(100, 1000)) -> dict` (kind "injection"; per group and view: `ranking_metrics`, `recall_at_n`, `n_pos`, `n_pos_cold`, `n_nan`, finite-rows reading, `cartels_hit_at_1000`, cross-group reference share; per-family NaN and sign rules; model cells read `total`, cold lines `total_cold` of the plain and cold2 cells); written with `write_run` under `s45/runs/<method>_inj<r>/`.
  - `cartel_delta(pairs_by_r, truth_by_r, members_by_r, event_labels, *, n_draws=1000, seed=0) -> dict` per group and view.
  - `paper_records(...)` and `confound_readings(...)` (Design notes).
  - `real_track_records(full_dirs, frames: dict, labels, masks, batches) -> list[dict]` (masked views and paired intervals).
- [ ] **Step 1: Tests:** `test_group_view_drops_other_groups`, `test_group_view_drops_retraction_labelled_rows`, `test_primary_view_keeps_in_slice_negatives_only`, `test_recall_at_n_on_a_toy_ranking`, `test_recall_skips_a_view_without_scored_positives`, `test_cold_planted_rows_are_counted_not_ranked`, `test_nan_rules_follow_the_method_family`, `test_cartel_delta_never_drops_all_negatives`, `test_cartel_clusters_hold_members_natural_events`, `test_same_cartel_id_in_two_realisations_are_two_clusters`, `test_paper_reading_bins_by_event_count`, `test_null_pairs_avoid_every_cartel`, `test_masked_views_for_a_baseline_frame`, `test_tables_with_three_injected_realisations` (S4.3-style runs plus three realisations' runs and records plus one real-track capped record: S4.3 rows of main and ablation unchanged, baseline rows added, no raise; the bundle round-trips). **Step 2-4** (with `tests/test_ablation.py tests/test_report_s43.py`). **Step 5: Commit** `feat(eval): planted-cartel evaluation, baseline intervals and tables`.

### Task 8: Baseline driver, star-sampled capped subgraph, PyGOD

**Files:** Create `src/citecurv/eval/baselines/run_s44.py` (also the child entry point `python -m citecurv.eval.baselines.run_s44 <job.json>`); Modify `configs/default.yaml` (`baselines.cap: {max_nodes: 10000, pos_cap: 200, neg_ratio: 4, nbr_quota: 3, reserve: 250, seed: 0}`, worst case 2 x (200 + 800) endpoints x (1 + 3) = 8,000 plus 2 x 250 x (1 + 3) = 2,000 = 10,000, checked before drawing; `baselines.pygod.features: pca_172`; PROVISIONAL); Test `tests/test_run_s44.py`.

**Interfaces:**
- Consumes: `tier1_stats.compute_features`, `rule_scores`, `rank_average`, `tier2_xgb.build_features`, `fit_predict`, `pygod_tier.score_pygod`, `pygod_tier.edge_scores_from_nodes`, `report_s43._directed`, Task 2's `run_child`.
- Produces:
  - `tier_scores(events, works, embeddings, split, event_labels, *, seed=0) -> tuple[dict[str, pd.DataFrame], dict]` (signed rules and rank average, `xgboost`; all-NaN features dropped and listed).
  - `snapshot_time(track, cutoff, events) -> int`.
  - `capped_subset(events, positives_by_group: dict, scored_rows, split, *, t_snap, max_nodes, pos_cap, neg_ratio, nbr_quota, reserve, labelled_train: set, seed) -> CappedSubset` (`node_ids`, `edge_index` (star sample), `event_ids`, `reserve_ids`, `masks` (train / val / test reserve split, G26), `meta`: class counts, base rate, nodes by role, quota per group = min(floor(pos_cap / n_groups), n_scored), shortfall).
  - `capped_label_blind(subset, events, t_snap, labels) -> dict` (a `gate`: in-subgraph degree and local clustering AUROC on the subset rows <= their full-snapshot AUROC + 0.02 + 2 SE).
  - `pygod_memory_bound(detector, n_nodes, dim, hid=64) -> float`; `pygod_scores(detector, node_features, edge_index, node_ids, events_to_score, *, seed=0, **kw) -> pd.DataFrame` (zero rows for missing vectors, counted).
  - `evaluate_on_rows(frames: dict, event_ids) -> None` (raises on a missing subset row); `reweighted_metrics(scores, y, w)` for capped AP and P@k.
- [ ] **Step 1: Tests:** `test_snapshot_time_follows_the_track`, `test_capped_subset_is_label_blind_on_a_planted_cartel` (synthetic stream with one plain cartel, T_END snapshot: degree and clustering AUROC on subset rows <= full-snapshot values + 0.02; the test fails on an induced construction), `test_capped_subset_hub_positive_is_not_favoured` (in-subgraph AUROC <= full + 0.02; permutation mean within 3 analytic SD of 0.5), `test_capped_subset_uses_t_snap`, `test_capped_subset_raises_instead_of_truncating`, `test_reserve_split_gives_every_mask_both_classes`, `test_capped_rows_are_shared_by_every_method`, `test_reweighted_ap_recovers_the_natural_base_rate`, `test_tier_scores_use_train_rows_only`, `test_tier_rules_are_signed_on_validation`, `test_all_nan_feature_is_dropped`, `importorskip` tests for XGBoost and PyGOD on a toy graph. **Step 2-4. Step 5: Commit** `feat(baselines): S4.4 driver, star-sampled capped subgraph, PyGOD`.

### Task 9: CurvGAD input, masks, sealed notebook

**Files:** Create `src/citecurv/eval/baselines/curvgad_io.py`; Create `notebooks/55_curvgad.ipynb` (sealed environment of notes section 2; cached on Drive as a tar of the environment plus uv's managed python, or rebuilt; CUDA DGL check, CPU recipe on High-RAM when it fails; driver of notes section 5 over every npz in `eval/s44/curvgad/` and `eval/s45/inj<r>/curvgad/`; per subset: a repeat run with unpermuted labels, then a run with test-mask labels permuted, passing when its maximum node-score difference is within the repeat's spread); Test `tests/test_curvgad_io.py`.

**Interfaces:**
- Produces: `curvgad_input(subset, node_features, paper_labels: set, path) -> dict` (npz of notes 4.1 with the subset's `edge_index` and G26 masks; class counts per mask; `{"status": "not run", "reason", "counts"}` without writing when a mask lacks a class); `curvgad_records(node_scores_path, subset, events, run_dir, ...) -> list[dict]` (maps node scores to events by the max rule, run in the citecurv environment).
- [ ] **Step 1: Tests** `test_masks_follow_g26`, `test_every_mask_has_both_classes_or_not_run`, `test_injection_track_never_labels_planted_members`, `test_curvgad_records_map_nodes_to_events`. **Step 2-4. Step 5: Commit** `feat(baselines): CurvGAD input with leak-free masks`.

### Task 10: Notebook cells, runbook, guard test

**Files:** Modify `notebooks/50_eval.ipynb` (cell 2: `CITECURV_PYGOD=1` installs `pygod==1.1.0 torch_geometric==2.6.1`, then `--no-deps torch_scatter==2.1.2 torch_sparse==0.6.18 -f https://data.pyg.org/whl/torch-<major.minor>.0+<cuda>.html`, asserts versions, stops when the wheel page is missing; cells for D1 to D4), `docs/colab_runbook.md`, `tests/test_eval_notebook.py`.
- Write roots of the new cells: `eval/s44/`, `eval/s45/`, `tgn/data_inj<r>/`, `tgn/infer/TGN_full_seed0_inj<r>/`; none under `eval/matrix/`. D3.0 writes `eval/s45/inj<r>/{truth,cartels,planted_events,members}.parquet`, `meta.json` and `checks.json` with sha256 values, the DyGLib files, and the capped subsets with their CurvGAD npz; later cells verify every sha. Each L4 re-score writes `done.json` (sha256 of scores and embeddings, `planted_sha256`); a rerun skips a realisation whose `done.json` matches. Every D3 method frame goes to `eval/s45/inj<r>/scores/<method>.parquet`; D1 writes `eval/s44/runs/<method>_0/metrics.json` and `eval/s44/scores/<method>.parquet`.
- [ ] **Step 1:** guard test first; **Step 2:** cells; **Step 3:** notebook tests; **Step 4: Commit** `feat(notebook): S4.4/S4.5 cells and runbook`.

---

## Part 2: Colab runs (each step on Maor's word, after the previous step's report)

Rates: CPU High-RAM about 0.26 units an hour, L4 about 1.94. Measured references: C3 about 12 minutes per cell at peak VmRSS about 36 GB; seed 0 scoring of 7,956,456 events on an L4 1,162 s; C5b about 22 minutes; C5c 33 minutes; C6 4.65 hours. Projections are rough, from those rates; unknowns (CoLA at full size, CurvGAD per epoch) are measured in D1 and D2 and the later rows are recomputed then. Drive free space checked first: 50 GB.

| Step | Runtime | Projected | Units (rough) |
|---|---|---|---|
| D0 | CPU 2026.07 | 0.5 h | 0.15 |
| D1 | CPU 2026.07 (PyGOD in child processes) | 2.5 to 3.5 h | 0.9 |
| D1b | CPU, only if CoLA's probe does not fit D1 | up to 4 h | up to 1 |
| D3.0 | CPU | 1.5 to 2 h | 0.5 |
| D2 | L4, sealed (CPU fallback: seed 0 only) | 1 to 3 h | up to 6 |
| D3 L4 | L4, one session, three re-scores | 1.2 h | 2.4 |
| D3 CPU | CPU, one session per r | 3 to 4.5 h each | 1 each |
| D4 | CPU | 6 to 8 h | 2 |

- [ ] **D0. Suite on Colab** (CPU, `CITECURV_PYGOD=1`), MAX_HOURS 1. Verify: failures only the 11 pyalex ones of C0 (named), plus none; `test_child_runner_*`, the XGBoost, PyGOD and sklearn tests among the PASSED.
- [ ] **D1. Real-label baselines**, MAX_HOURS 4. CPU: `tier_scores` (tier-1 features to `eval/s44/tier1_features.parquet` before XGBoost); records and masked views against `load_run_result` of `real_orcdir/runs/full_<s>`; paired intervals. PyGOD (child processes): bounds printed; GADNR skipped at full size when its bound exceeds half the RAM ("does not fit (bound)"); CoLA 2-epoch probe: full-size fit here only when its projection is at most MAX_HOURS minus elapsed minus 0.75 h, else D1b, and above 3 h to Maor; the real-track capped subset (cutoff snapshot), `capped_label_blind`, DOMINANT and any detector that did not fit; the real-track CurvGAD npz. Verify: one record per method on the same scored test rows; capped table with base rate and gate.
- [ ] **D3.0. Plant, check, write, CPU**, MAX_HOURS 2.5: `plant_groups` for r = 0, 1, 2 (with G25 top-ups); `planted_checks`, `stop_reasons`; truth files; `inject_dyglib_dataset` into `tgn/data_inj<r>/`; the injection-track capped subsets (end-of-test snapshot) with `capped_label_blind` and their CurvGAD npz. Verify: report per group to Maor (counts, top-ups, effective windows, control AUROCs on both views, age diagnostics, gates); any stop reason stops here.
- [ ] **D2. CurvGAD**, one sealed L4 session for the real-track subset and the three injection subsets, MAX_HOURS 3: class counts per mask first (G26 "not run" records); `pip freeze`, commit, wall-clock per epoch, peak memory; the repeat and permuted-label checks. Verify: node scores for every subset, or a "not run" record.
- [ ] **D3 L4.** One session, MAX_HOURS 2: for r = 0, 1, 2 (skipping a matching `done.json`) `infer_tgn(TGN_full_seed0, tgn/data_inj<r>, "full_inj<r>", out_dir=tgn/infer/TGN_full_seed0_inj<r>, device="cuda", seed=0)` on the C5b stack; after r = 0 a pre-cutoff `p_link` check against the stored seed-0 scores before r = 1 starts. Another stack: re-score the original first with `save_embeddings=True` and set the per-column tolerances (Design notes).
- [ ] **D3 CPU, per realisation** (one session each), MAX_HOURS = 1.5 x (D1's measured CoLA fit + 3 h): verify shas; `injected_tgn_outputs` (original set freed before `load_inputs`); host check and, on another host, the base cells; injected coupling; `run_injected_cells`; `injected_calibration`; `counting_controls`, `tier_scores`; PyGOD at full size where D1 showed it fits, and the capped route; CurvGAD records from D2's node scores. Verify: drift, calibration and capped gates PASS; every method frame saved. Report after r = 0 before r = 1.
- [ ] **D4. Report and tables** (CPU), MAX_HOURS 8: `report_s45` records, `cartel_delta` (vs `no_curvature`, `dst_age`, `coupling_share`, `xgboost`), `paper_records`, `confound_readings`, `real_track_records`; `python -m citecurv.eval.ablation --tables eval/matrix/real_orcdir eval/s44 eval/s45 --out eval/s45/tables --banner "<G3, G11, G17 to G26, windows scaled to the test period, option A coupling note, self-citation off>"`; copy to `results/s44_s45_2026-11/`; numbers into `PROGRESS.md`. Verify: S4.3 rows of main and ablation unchanged, baseline rows added; every injection group has both views or a "too few scored rows" mark.

## Afterwards (not in this plan)

The clique variant; S4.6 label-sensitivity run; S4.7 top-50 review packet; S4.8 checkpoint; S4.9 results pack.
