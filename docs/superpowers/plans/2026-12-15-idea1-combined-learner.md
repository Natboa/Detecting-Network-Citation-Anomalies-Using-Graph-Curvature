# Combined learner (idea 1) implementation plan

> **STATE 2026-12-15 17:48: APPROVED by Maor ("מאשר את התוכנית").** How the text got here: The scoped re-check of the first fold returned REVISE (1 Critical, 5 Important, 4 Minor; `plan-review\plan-review-r1-recheck-of-fold.md`). This text is the re-fold: sections 7 to 15 and Tasks 3 to 8 were rewritten as one text (ledger in section 15). A re-check of the re-fold returned PASS (2 Important, 7 Minor), and its findings were folded on 2026-12-15 at 17:20. A last short re-check, of that fold and of claim 3, returned PASS (1 Important, 7 Minor) and was folded at 17:46. Before the build starts: xgboost in the laptop venv (his vet steps and a second yes at the install), and this file copied into the repo at the first build commit. Before K3f: stage T's addendum, a plan of its own with its own gate. Every Colab run still waits for his word.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: APPROVED by Maor on 2026-12-15 at 17:48. Written 2026-12-15 12:42 by "[Final project] Idea 1 detailed plan" (local_85ec6931-da18-4bd8-bb7a-25a7ece4e0ce, Fable 5.2, xhigh). Maor answered the six choices of section 12 on 2026-12-15 between 14:27 and 14:37, each as recommended; they are folded in (decision table in section 12, stages S and T in section 12b). Nothing here is built or run. The plan gate ran one round on 2026-12-15 (three Opus reviewers at xhigh, three PASS, 30 findings); a scoped re-check of the fold by a fourth reviewer returned REVISE, and the text was re-folded the same day; every ruling is written into the section or task it names and listed in section 15. Stage 2 of `plan-idea1-next-steps.md` (approved 2026-12-14 23:37) also asks for the three-reviewer plan gate on the final text.

**Goal:** One gradient-boosted learner over our six score features (the four scores and the two curvature inputs behind them) and eleven cheap features, trained on retraction cases and on rings planted in the validation period, scored once on the frozen test period, with curvature's measured share reported.

**Architecture:** Three new "learning streams" (the natural stream plus rings planted between the training end and the cutoff) are scored by the unchanged seed-0 TGN and the unchanged `full` pipeline cell. One feature-table builder serves learning streams, the three frozen test streams and the natural stream. The learner is fitted on validation-period rows only, with one ring level held out per fold, and its test scores go through the existing S4.5 record and interval code. Decision code (features, fits, the success rule, the reading rules of the later stages) is hash-pinned by a freeze before the test period is opened; report code is not pinned and changes only under a recorded amendment.

**Tech stack:** Python 3.12, pandas, numpy, xgboost (already a baseline; installed in the laptop venv before Task 1, Maor 2026-12-15 15:12), the vendored DyGLib TGN (inference only), `citecurv.eval.report_s45`, Colab CPU High-RAM and one L4 session.

**Spec:** `C:\Users\maor4\.claude\final-project\plan-idea1-next-steps.md` (approved), `research-improvements.md` (C0, Rank 1, honest answer), `results/c0_idea1_2026-12/README.md` (commit 69c64b7).

## Global constraints

- The test period, its labels, the three planted test realisations (inj0, inj1, inj2) and every stored score of them stay byte for byte as they are. New files go only under a new Drive root `eval/learner/` (stages T and U under `eval/learner/t/` and `eval/learner/u/`) and under new TGN folders of the new streams and seeds. `eval/s44/`, `eval/s45/`, `eval/c0_idea1/`, `eval/matrix/` and the stored TGN outputs are opened read-only by every cell of this plan.
- No TGN training. The first result uses seed 0's checkpoint (ledger G18); stage S (section 12b) repeats it with the stored checkpoints of seeds 1 and 2 (Maor, 2026-12-15, choice 6).
- Every feature of a citation reads only rows with ts <= t, the scored row excluded (the timestamp policy of the module docstrings, for example `tier1_stats`; the repo has no CONTRACTS.md file). Train-fitted objects (z-statistics, screen thresholds, the s_curvdyn ridge and its PCA) are the stated exception: they are fitted once on training rows.
- No learner input reads a label or a planted truth of the test period before the freeze (section 7.4 says exactly what is and is not read). Feature tables of test streams are built only after the freeze (K3b and the later stages).
- Code is written test-first on the laptop by Opus 5.5; a fresh Fable 5.2 reviewer does the final review (Maor, 2026-12-14).
- Colab runs, one at a time, each on Maor's word in chat. No mail, no paid call.
- Public repo: the partner is "Natboa" only; the name check runs before every commit.
- The plan file is copied into the repo (`docs/superpowers/plans/2026-12-15-idea1-combined-learner.md`) at the first build commit, after approval, and that copy is the one the builder updates.

## 1. What the C0 results change

| C0 finding (results/c0_idea1_2026-12) | What it changes here |
|---|---|
| full - no_temporal excludes 0 in all six age-matched rows (+0.05 to +0.10 AUROC) | The TGN score stays an input. A row "learner without the TGN score" is added, so the TGN's share is measured the same way as curvature's. No reason to retrain the TGN. |
| full - tier1_venue_gini spans 0 in all six rows; full - tier1_rank_avg excludes 0 only on blatant, primary view | "First" is not secured today. Success is defined with paired intervals against these two (section 7.3), never by comparing two table numbers. |
| Text cosine alone scores 0.73 to 0.76 on the age-matched rings; full - text_cosine excludes 0 in five of six rows (blatant primary spans 0) | (a) The text cosine is a feature of the learner. (b) `text_cosine` with its fixed sign is a named baseline the learner must beat. (c) The real bar is "the same learner on the cheap features only", because that row also has the text cosine and has also seen rings. (d) The rings are partly found because random pairs have unrelated texts, so a ring type without that giveaway is the extra test (choice 2, stage T). |
| On retraction labels the validation rows pick the opposite direction for the text cosine | The two targets pull one feature opposite ways, as research risk (1) said. The plan keeps trees, and reports a rings-only and a real-only learner beside the main one, so the cost of one score for both targets is measured. |
| Plain blatant rings: text cosine 0.724, full 0.499 | The fixed weights vote "normal" on dense rings through the overlap direction. A tree can split on context; the plain groups are reported as a cross-kind test (section 6). |
| C0-d: 96.1% of OpenCitations' references are in our lists | No new pull. The gap is stated as a limit: about 4% missing citations blur the overlap and degree features on both sides equally. |
| C0-d: 148 of 150 labelled DOIs carry a publisher's retraction notice | Labels are reliable as "retracted". The reason field cannot be checked; stated as a limit. |
| C0-d: 1,353 unlabelled slice works are flagged retracted by OpenAlex (426 in RWDB under another reason, 927 not in the 2026-07-06 snapshot) | Their citations are noisy negatives for the retraction target. Decided (choice 3): drop rows touching them from the learning rows, keep the main real-case test as it is, and add a second real-case view without them. The injector already never uses them as ring members (`is_retracted_oa`). |
| The C0 rerun reproduced the 2026-12-05 tables exactly (24 rows, 12 intervals) | The stored test-stream files can be reused as they are; the final run repeats that anchor check first. |
| Zeev was not asked what counts as "first" (the question left the update document) | The definition is fixed here before any test score is computed (section 7.3, choice 1). |

## 2. Design in short

1. **Learning period** = the validation period, B < t <= C with B = 19254 (2022-09-19, last training day) and C = 19446 (2023-03-30, the cutoff): 192 days, 974,045 events, 2,284 retraction-positive events (PROGRESS, 2026-11-23). Reason: the TGN weights, the z-statistics, the screen thresholds and the s_curvdyn ridge were all fitted on training rows, so validation rows are out of sample for them, like test rows (one stated exception: the TGN checkpoint was picked on validation link prediction, section 7.5 and risk 11). Training-period rows are not used: their TGN scores are in sample, and mixing them in would let the learner use "looks in-sample" as a stand-in for "no ring here".
2. **Learning streams** r = 10, 11, 12: the natural stream plus age-matched rings planted in (B, C] by the existing injector, other seeds, members disjoint from every test realisation. Each stream is scored like the test streams were: TGN inference with seed 0's checkpoint, then the `full` cell.
3. **Rows** = scored rows (not cold at k = 3) of the learning period of the three learning streams. Cold rows stay outside the learner, as they are outside `full`.
4. **Target** = 1 for a planted row or a retraction-positive row, 0 otherwise; weights give the negatives, the planted rows and the retraction rows 50% / 25% / 25% of the total weight.
5. **Learner** = XGBoost with the tier-2 baseline's fixed settings. No tuning.
6. **Held-out design** = leave one ring level out: the model that scores the test rings of level L never saw a ring of level L.
7. **Test** = the frozen scored test rows of inj0, inj1, inj2 (rings) and of the natural stream (real cases), through `report_s45`.
8. **One opening of the test period**, after the freeze (section 7.4).

## 3. Data splits and streams

| Name | Stream | Rows used | Role |
|---|---|---|---|
| learn10, learn11, learn12 | natural + age-matched rings planted in (B, C] | split == "val", not cold | fitting, rehearsal |
| inj0, inj1, inj2 (frozen) | natural + six ring groups planted after C | split == "test", not cold (about 835,000 natural scored rows; on average 486 / 134 / 44 scored age-matched planted rows per realisation, 549 / 51 / 10 plain) | ring test |
| natural, TGN seed 0 (frozen) | natural | split == "test", not cold (2,255 positives) | real-case test |

- Names: "learn10" is realisation r = 10 planted in the learning period; on Drive its folder is `eval/learner/inj10/`, because `run_injected_cells` names every stream folder `inj<r>`. The same holds for the later stages: "txt20" is `eval/learner/t/inj20/`, and the fresh realisation inj3 of stage U is `eval/learner/u/inj3/`. The frozen inj0, inj1, inj2 stay in `eval/s45/`.
- The natural stream's rows for the real-case test come from the S4.3 run `eval/matrix/real_orcdir/runs/full_0`, the folder D4's real-track records read.
- B and C are read from the split column of that run's `scores.parquet` and asserted equal to 19254 and 19446.
- Planting on the learning side: `plant_groups(..., period=(B + 1, C), groups=age-matched x 3 levels, min_scored=200, max_cartels=50)`. Windows keep G21's fractions 0.25 / 0.5 / 1.0 of the period length (191 days: 48 / 96 / 191). Ages are drawn as in G24 (natural citations of the 365 days before each window whose cited work is a slice work).
- `exclude_ids` = labelled papers, the OpenAlex-flagged works, the members of inj0, inj1, inj2, and the members of earlier learning realisations.
- Ids: planted rows of realisation r start at max(natural ids, context ids) + 1 + r x 10^7, so r = 10, 11, 12 collide with nothing.
- Gate after planting: over the three realisations each level holds at least 300 scored planted rows; otherwise realisation 13 (then 14, 15) is planted. Age gate as G24 and G28, with the control's fixed direction (no label read).
- TGN: `inject_dyglib_dataset(..., cutoff=B)` and `injected_tgn_outputs(..., cutoff=B)`. Their `cutoff` argument is the boundary of the unchanged prefix; rows with t <= B must reproduce the stored seed-0 outputs inside the drift tolerance.
- Real-case test uses TGN seed 0 only (the learner is fitted on seed-0 scores). The 5-seed spread of `full` on real cases was 0.002.

## 4. Features (17)

One builder (`build_table`) makes the same columns for every stream. Raw values, no z-scores (a tree does not need them). Not features: event id, t, year, any label, any truth.

| Block | Feature | Definition | Source |
|---|---|---|---|
| ours: TGN | s_embed | TGN link surprise, -ln p_link | stream's `full_0/scores.parquet` |
| ours: curvature | s_geom | -z(orc_dir) in the causal reference cell | same |
| ours: mixed (curvature x TGN) | s_curvdyn | ridge residual of orc_dir; the ridge reads PCA-reduced TGN endpoint representations (fitted on training rows) | same |
| ours: curvature | overlap_share | share of the cited work's references the citing work also cites; orc_dir = -(1 - alpha)(1 - share), so this is the closed-form directed Ollivier-Ricci value itself | `reference_overlap` |
| ours: curvature | forman_f | Forman screen value, 2 - in-degree of the citing work - reference count of the cited work, NaN where unknown (G13) | `forman_screen` |
| ours: rate | s_temp | citation-rate jump of the cited work | `full_0/scores.parquet` |
| cheap | cited_age_days | t minus the cited work's first reference day | `counting_controls` (dst_age, sign flipped back) |
| cheap | in_deg_src, out_deg_src, in_deg_dst, out_deg_dst | event degrees at t | `tier2_xgb.degree_features` |
| cheap | venue_gini, burst_z, ref_overlap | tier-1 rules | `tier1_stats.compute_features` |
| cheap | emb_cosine | SPECTER2 cosine of the two works | `tier2_xgb.embedding_cosine` |
| cheap | cited_ref_count, citing_ref_count | the two counting controls | `counting_controls` |

Notes that decide how "curvature's share" may be read:
- Under option A (2026-11-26) the project's curvature is the closed-form directed ORC, an affine function of `overlap_share`. A "no curvature" learner that kept `overlap_share` would keep the curvature. So the curvature block is {s_geom, overlap_share, forman_f}.
- `s_curvdyn` is a mixed feature (gate round 1, ruling R3): it is (ridge prediction - orc_dir) / rmse, and the ridge reads PCA-reduced TGN endpoint representations (`scoring/components.py`). It carries the TGN and the curvature at once, and with `overlap_share` beside it a tree can rebuild the TGN's projection. It is therefore its own block, "curvdyn", and neither share can be read from one row (re-check ruling R18). Each share is reported as a bracket between two rows. For curvature: learner_full minus learner_no_curv (s_curvdyn dropped too) is an upper bound, because that gap also holds the TGN projection inside s_curvdyn; learner_full minus learner_no_curv_core (s_curvdyn kept) is a lower bound, because the kept feature still carries orc_dir. The TGN's share is bracketed the same way by learner_no_tgn and learner_no_tgn_core. Section 7.3 fixes the wording for each case.
- `cited_age_days` is made causal here (ruling R5): `counting_controls` takes a work's first day over the whole stream, so a citation made before the cited work's own reference rows gets a negative age read from later rows. The table gives NaN where the first day is after t. The stored `dst_age` comparator keeps its own definition; `same_as_stored` compares the non-negative rows only, and the count of NaN-ed rows is reported.
- The per-citation split between the curvature block and the cheap block is not identifiable (forman_f = 2 - in_deg_src - cited_ref_count exactly; overlap_share and s_geom are near duplicates). The contributions of `block_contributions` are descriptive, and the report says so.
- `forman_f` is a sum of two counts, one of them `cited_ref_count`. A tree given the counts can rebuild most of it, so no "Forman beyond counts" share can be isolated; the report says so.
- `self_citation` is NaN on this slice (no authorships) and is left out. Venue retraction rates and "references already retracted" (research rank 3) are not added: they are another idea.

Leak argument per source is the source function's own docstring. The builder adds none and is tested for causality as a whole (Task 3).

## 5. Learner rows

Same rows, same weights, same settings; only the feature set or the positives change.

| Row | Features | Positives | Answers |
|---|---|---|---|
| learner_full | 17 | rings + retraction | the method |
| learner_cheap | 11 cheap | rings + retraction | what our six score features add: learner_full - learner_cheap |
| learner_no_curv | 13 (no curvature block, no s_curvdyn) | rings + retraction | curvature's share, upper bound: learner_full - learner_no_curv |
| learner_no_curv_core | 14 (no curvature block, s_curvdyn kept) | rings + retraction | curvature's share, lower bound |
| learner_no_tgn | 15 (no s_embed, no s_curvdyn) | rings + retraction | the TGN's share, upper bound |
| learner_no_tgn_core | 16 (no s_embed, s_curvdyn kept) | rings + retraction | the TGN's share, lower bound |
| learner_tier2 | the 8 usable tier-2 features of the stored xgboost row | rings + retraction | separates "what it learned from" from "which features": against the stored xgboost (same features, training-period retraction labels only) and against learner_cheap (three more features) (ruling R4) |
| learner_rings_only | 17 | rings (retraction rows dropped) | cost of one score for two targets, ring side |
| learner_real_only | 17 | retraction (planted rows dropped) | the same, real side |

Nine learner rows. Carried from the stored tables for comparison: the 15 stored methods of comparison A (section 7.2).

Settings: `tier2_xgb.DEFAULT_PARAMS` (max_depth 4, eta 0.1, hist, subsample 1, colsample 1, min_child_weight 1, lambda 1), 300 rounds, seed 0, nthread 1. The yaml carries the rule "nthread = 8 for every fit when the probe fit of K3a took more than 15 minutes"; the probe is one fit at final size (learner_full, fold "all", the three learning streams, nthread 1), and its booster is thrown away. K3f applies the rule before any final fit and records the value in freeze.json (ruling R2). Natural rows of all three learning streams stay in the fit (each copy carries its own stream's ring context); the 50 / 25 / 25 shares are unchanged by the copies. Weights: w_neg = 1, w_ring = 0.5 N_neg / N_ring, w_real = 0.5 N_neg / N_real (1.0 N_neg / N for a single-target row), `scale_pos_weight` = 1.

## 6. Held-out design

| Fold | Rings in the fit (learning side, age-matched) | Scores these test groups | Reported as |
|---|---|---|---|
| lolo_blatant | moderate, subtle | age_matched/blatant | the main ring result |
| lolo_moderate | blatant, subtle | age_matched/moderate | the main ring result |
| lolo_subtle | blatant, moderate | age_matched/subtle | the main ring result |
| all | all three levels | plain/* (a kind never planted on the learning side) | cross-kind test, secondary |
| all | all three levels | the natural stream's real cases | real-case result |
| all | all three levels | age_matched/* | "same generator" upper bound, marked circular, never the headline |

Planted learning rows of a held-out level are dropped from that fold's rows; they are never labelled 0. Natural rows whose citing or cited work belongs to a cartel of the held-out level are dropped from that fold as well (ruling R15: they carry the held-out level's signature and would be labelled 0).

Stated limits:
- The three levels come from one generator and differ in size, density and window. Leave-one-level-out shows transfer across obviousness, not across generators. The cross-kind row and stage T are the answers to that.
- Learning rings are compressed in time against test rings (windows of 48 / 96 / 191 days against about 69 / 138 / 276 in the test period, G21), and the learning streams hold no plain groups while the test streams hold six groups. A diagnostic (`planted_feature_shift`, section 7.5) compares the planted rows' burst_z and s_temp distributions, learning against test, per level.
- The comparators of claim 1 were never trained on rings; the learner was. Every table prints learner_cheap and learner_rings_only beside them and labels the stored methods "not trained on rings".

## 7. What is measured, and what counts as success

### 7.1 Measures
- AUROC on scored test rows, primary view (negatives = natural test citations of slice works), per group, mean over the three realisations: the main measure. All-negatives view, AP, P@100 and recall@n beside it, as in `injection_main.csv`.
- Paired cartel-clustered intervals (`cartel_delta`, 1000 draws, seed 0, the realisations pooled), the same code as every interval in the tables. One call returns the AUROC interval and the AP interval from the same draws, so the AP reading of section 7.3 costs no further run time.
- Real cases: AUROC, AP, P@100 and R@1000 on the 835,072 scored natural test rows, with the citing-side, cited-side and per-paper views (G10), paired paper-cluster intervals for comparison D.
- Real cases, "unseen identities" view (rulings R4 and R23). One row set, the same for every row of comparison D: a test positive is dropped when its citing or cited work is an endpoint of any retraction-positive event of the natural stream with t <= C. That covers both periods a fitted row could have learned identities from: the training period (the stored xgboost) and the validation period (every learner row). Negatives are kept. Reason: a retracted work is cited in both periods, and a tree with per-paper fingerprints (reference count, venue concentration, in-degree) can recognise the same works again, which `full` and `dst_age` cannot do. The kept counts are printed (positive events, labelled citing papers, labelled cited papers; the main view holds 2,255 events, 84 citing and 198 cited papers, `label_views.csv`). This view is the headline real-case reading when it passes its floor: at least 40 scored positive events (the repo's own floor for an evaluated group, `min_scored` of `plant_groups` and `injection_record`) whose positives span at least 5 clusters under each of the three clusterings of the real-case bootstrap (citing paper, cited paper, retraction batch; 5 is the ring side's own floor, `min_cartels` of `cartel_delta`). The real-case bootstrap has no cluster floor of its own, so without this a result could rest on two or three papers (ruling R32). The counts per clustering are printed. Below the floor no real-case view leads: both views are printed as description, with the sentence that the main view can reward recognising works seen in an earlier period.
- What every interval covers (ruling R15): `cartel_delta` resamples test cartels only; it is conditional on one learner fit and one draw of learning rings. For learner_full the report adds, per group, the range of its AUROC over three refits that each leave one learning stream out (twelve boosters, fitted and pinned in K3f); every point difference of comparison A moves by the same range. The range is not computed for comparisons B and C, whose other side is a fitted learner as well; the report says so.

### 7.2 Comparisons
- A: learner_full against each stored per-citation method on the age-matched groups, 15 methods: full, no_curvature, no_temporal, full_learned, xgboost, cola, tier1_venue_gini, tier1_rank_avg, tier1_burst_z, tier1_ref_overlap, dst_age, coupling_share, cited_ref_count, citing_ref_count, text_cosine. (no_curvature is the book's "temporal detector without curvature" and the top stored row on the blatant and moderate levels in the primary view, 0.789 and 0.808 against full's 0.780 and 0.804; no_temporal is the book's "geometry only, time ignored", scored on inj0, inj1, inj2 by C0. Left out on purpose: ref_known, a 0/1 flag at about 0.50, and the `_cold2` variants, which score a different row set.)
- A-capped: learner_full added to the stored capped-subgraph table (`capped.csv`: every method on the same capped rows, the only table that holds curvgad, dominant and gadnr), by restricting its test scores to the stored capped subsets. This is the book's comparison with CurvGAD (4.1.2). Reading rule: descriptive only, point values per group beside curvgad, dominant and gadnr, no bar and no claim, because a capped group holds about 33 positives.
- B: learner_full against learner_cheap.
- C: learner_full against learner_no_curv, learner_no_curv_core, learner_no_tgn and learner_no_tgn_core (the two brackets of section 4).
- D: real cases, learner_full against xgboost, dst_age, full, full_learned, no_curvature, learner_cheap, learner_tier2, learner_real_only, and learner_tier2 against xgboost (the pair risk 10 reads); each on the main view and on the unseen-identities view.
- E: plain groups (cross-kind), learner_full against tier1_venue_gini, text_cosine, full, dst_age (the top stored method on plain rings).
- Count for the time table: 20 comparisons on the age-matched groups (15 of A, 1 of B, 4 of C) and 4 on the plain groups.

### 7.3 Success, fixed before the test period is opened (decided by Maor, 2026-12-15 14:27, choice 1; second reading 15:12)
- "Better than X" means: the paired interval of learner_full - X on AUROC, primary view, has its lower bound above 0 on at least two of the three age-matched groups, and the point difference is positive on all three.
- Claim 1, "the combined method is first on the planted rings": better than every method of comparison A, under leave-one-level-out. "Better than all" is an intersection rule, so no multiplicity correction is needed for the claim itself; any sentence about one comparator, and comparison C, quotes an unadjusted interval and says so.
- Claim 2, "our scores add to the cheap features": better than learner_cheap.
- Claim 3, secondary, "the combined method is better than the existing methods on real retraction cases" (added by Maor, 2026-12-15 17:31; the book defines success on these labels, section 14): learner_full against the five stored methods of comparison D (xgboost, dst_age, full, full_learned, no_curvature). "Better than X" here means: the paired paper-cluster interval of learner_full - X on AUROC has its lower bound above 0 under each of the three clusterings the existing code reports (citing paper, cited paper, retraction batch). The batch clustering needs the batch map the stored real track used; without it that clustering silently equals the citing-paper one, so the code refuses to run without the map (Task 6). The claim is read on the first test only: stages T and U have no real-case track. It is judged on the unseen-identities view only, because on the main view a fitted method can score by recognising works it saw in an earlier period; when that view is below the floor of section 7.1 (40 positive events, and 5 positive clusters under each clustering) the claim is reported as "not testable at this size", and both views' intervals are printed as description. The planted rings stay the headline (the advisors' meeting of 2026-12-10, Maor's decision of 2026-12-14). Its reading carries two stated limits: the learner saw fresher labels than the stored xgboost (risk 10; the pair learner_tier2 against xgboost shows how much that alone gives), and the learning period holds few real positives (risk 4), so "not enough evidence" is a likely outcome.
- Each claim has three outcomes, fixed now (ruling R6; a comparison rests on 30, 29 and 41 test cartels, so intervals are about +-0.03 to +-0.07 wide): ESTABLISHED (the rule holds for every comparator of the claim); CONTRADICTED (for some X the interval of learner_full - X lies wholly below 0 on at least two levels; for claim 3, under each of the three clusterings); NOT ESTABLISHED (everything else; the report lists the comparators whose rule failed and says "not enough evidence", never "worse").
- Second reading on a top-of-list measure (Maor, 2026-12-15 15:12): the same rule, the same three outcomes and the same comparators are also computed on AP, primary view, from the same bootstrap draws. The verdict of each claim is its AUROC outcome. The AP outcome is printed beside it under its own name ("AP reading") in the same summary line, whatever it is; when the two differ the line says so and picks neither.
- Curvature's share is a bracket (section 4): U = learner_full - learner_no_curv (upper bound), L = learner_full - learner_no_curv_core (lower bound), both reported with their intervals on every level. The wording is fixed now, on AUROC, first matching case:
  1. L passes the "better than" rule: "the curvature features add measurable signal to the combined learner on the planted rings".
  2. U's interval holds 0 on all three levels: "curvature adds no measurable signal to the combined learner on the planted rings; by the book's own test (4.1.2 iii) the architectural choice is not supported by this result".
  3. U's interval lies wholly below 0 on at least two levels: "the learner does better without the curvature features".
  4. Otherwise: "a share of the curvature features is not established: with s_curvdyn removed as well the gap is U, with s_curvdyn kept it is L, and the part between the two cannot be told apart from the TGN's projection inside s_curvdyn".
- The TGN's share is the bracket of learner_no_tgn (upper) and learner_no_tgn_core (lower), read by the same four cases with "the TGN score" in place of "the curvature features" and without the book sentence.
- Real cases beyond claim 3: every pair of comparison D is reported with its intervals on both views, second to the rings; the pairs outside claim 3 have no bar.
- Readings agreed in advance: claim 1 established without claim 2 means "seeing rings and the cheap features are enough; our scores add nothing measurable". Either is reported as it is, and the book's claim is softened on any result (approved plan, stage 5).

### 7.4 The freeze, and one opening of the test period for the learner

What "one opening" means here, stated exactly (ruling R7): the learner's scores on the test period are computed once, after the freeze. The test realisations inj0, inj1, inj2 and the real test labels are reused, not fresh: D4 and C0 read them for the stored methods, and those readings informed three choices of this plan (the text cosine as a feature and as a comparator, the comparison list, AUROC as the main measure). K1 reads the members of inj0, inj1, inj2 only as an exclusion id list. The pipeline cells of K3a write their own test metrics inside `run_pipeline`; no learner input reads them. The streams of stage U are the only age-matched ring test nobody has read; the streams of stage T are new as well.

**What the freeze pins (re-check ruling R16).** Decision code and report code live in different modules.

| Pinned by sha256 in `freeze.json` | Not pinned (amendment rule, step 6a) |
|---|---|
| `configs/learner.yaml` | `src/citecurv/eval/learner/report.py` and the three records modules beside it (`records_ring.py`, `records_real.py`, `records_capped.py`) |
| `src/citecurv/eval/learner/features.py`, `train.py`, `decide.py` | the notebook cells |
| the modules `build_table` takes its features from: `eval/baselines/tier1_stats.py`, `eval/baselines/tier2_xgb.py`, `eval/controls.py`, `curvature/overlap.py`, `curvature/screen.py`, and `pipeline.py` (`controls.py` imports a helper from it) | `inject.py`, `inject_run.py`, `report_s43.py`, `report_s45.py`, `run_s44.py` |
| every booster file (36 and 12, below) | everything else in the repo |
| the val-only learning tables the boosters were fitted on, and `mask_work_ids.parquet` | |
| when `stage_t.status` is "frozen": the stage T generator module and `manifest_T0.json` (section 12b) | |

The four pipeline components (s_embed, s_geom, s_curvdyn, s_temp) are made by `pipeline.py` (pinned) through `scoring/components.py` and deeper modules, which are not in the pin. Those are guarded differently: every step that runs a pipeline cell after the freeze (S2f, S2, X2) first repeats K3a's cross-host component check on this host's seed-0 natural base cell (Task 7), so a change of that code shows as a component difference before any injected cell runs.

**Every feature table carries the code that built it (ruling R26).** The cell that saves a table writes beside it a record with the sha256 of `features.py` and of the six feature-source modules (`features.code_record`). `fit_inputs` raises when a learning table's record differs from the files installed now, and every final phase, of every stage, raises when a table's record differs from the active freeze file. `rehearsal.json` records the sha256 of every pinned code file it ran with, and of the yaml with its `stage_t` block left out (that block is set after K3a, once T0 has run, and the rehearsal reads none of it; ruling R33); K3f refuses when they differ from the files it is about to freeze. The way forward is cell K3r, a re-entry that runs no pipeline cell: it rebuilds from the stored run folders any learning table whose code record no longer matches, and runs the rehearsal again. Only a change to `pipeline.py` itself needs K3a's pipeline cells again (the stored run folders are bound to their commit and are moved aside; about 1.7 h by section 13). So a fault fixed between K3a and K3f cannot leave old tables or an unrehearsed fit behind the freeze.

**Phases of `run_learner`.**

| Phase | Cell | Fits | Reads | Writes |
|---|---|---|---|---|
| rehearsal | K3a | rehearsal and control fits, thrown away | the allow-list below | `rehearsal.json`, `control.json`, `probes.json`, `alarm.json` |
| freeze | K3f | every final booster: 9 rows x 4 folds = 36, plus learner_full with one learning stream left out, 4 folds per stream (12 with three streams; a stream added by the count gate of section 3 adds 4) | the allow-list | boosters, `freeze.json` |
| final | K3b (stage "first"); X3 (stages "T" and "U") | never | frozen boosters, test-stream tables | `opened.json`, records, tables |
| fit_seed | S2f, per seed k | the 36 boosters of seed k | the allow-list, seed-k tables | seed-k boosters, `freeze_seed_<k>.json` |
| final with seed k | S2 | never | seed-k boosters, seed-k test tables | `seed_points.csv` |

Allow-list of the phases that fit (rehearsal, freeze, fit_seed), replacing the earlier ban by path name (ruling R25): the val-only learning tables with their code records, the truth and cartel files of the learning streams, `event_labels.parquet`, `mask_work_ids.parquet` (made once by K3a and pinned; the label list itself is not an input of any fit), the yaml, the output folder and `tgn_seed`. Any other key in the spec raises. K3a saves every learning table cut to its rows with split == "val", so the files these phases read hold no row of the test period; `fit_inputs` raises on a row with another split and hands on only the labels of event ids present in those tables.

1. **Rehearsal (K3a), on the learning streams only, out of sample (ruling R1).** Natural rows are split by a hash of the citing work (`src_id`) into halves A and B. Rows fitted: learner_full and learner_cheap only. Per leave-one-level-out fold: fit on the half-A natural rows and the rings of the two kept levels of every learning stream but the last (learn10 and learn11 with three streams); read the last stream's rings of the held-out level against its half-B natural rows whose cited work is a slice work (the primary view), with the retraction-positive rows taken out. No event id is both a fitted row and a read row (tested). It measures fit time and catches faults. Alarms: (a) learner_cheap's AUROC above 0.995 on any level; (b) learner_full's AUROC below 0.55 on any level.
2. **Shuffled-truth control (K3a).** 20 shuffles. Per shuffle, n_flag natural scored validation event ids are flagged at random (n_flag = the number of scored age-matched planted rows of learn10; the same ids in every stream, because the streams share their natural rows). One fit per shuffle: learner_full's feature set on the half-A natural rows of every learning stream but the last with the flag as the target (planted and retraction-positive rows dropped, the positives weighted to the negatives' total). Read: the AUROC of the flag on the last stream's half-B natural rows. Alarm (c): the mean of the 20 values lies outside 0.5 +- 3 standard errors, the standard error being the standard deviation of the 20 values over the square root of 20 (measured, not picked). This control checks the row handling under a null. It cannot see a leak that travels with the planted rows.
3. **What the controls do and do not cover.** The unit test `test_positive_control_trips_the_alarm` shows one thing only: a near-perfect leak inside learner_cheap's features trips alarm (a). A weaker leak trips no alarm; that class is guarded by construction instead (`test_ids_do_not_matter`, `test_table_is_causal`, the feature-name equality of `fit`).
4. **Alarms.** Any alarm writes `alarm.json` and stops for Maor. The only way past an alarm is `alarm_ack.json`: one dated entry per alarm with Maor's words and the reason (for example "the subtle level is weak, not broken"). It changes no code, and its content is copied into `freeze.json` and printed in the report. Maor reads the rehearsal output before the freeze in any case.
5. **Freeze (K3f, a CPU cell of its own, after Maor's word).** Refuses when: `alarm.json` holds an alarm without an entry in `alarm_ack.json`; `rehearsal.json` was made with other pinned code, or another yaml outside its `stage_t` block, than the ones installed now; `opened.json` exists; the installed tree is not clean; `stage_t.status` in the yaml is not one of "frozen", "deferred", "withdrawn". Then: applies the nthread rule from `probes.json`; runs the fits (48 with three learning streams); writes `eval/learner/freeze.json` = the sha256 of every pinned file of the table above, the nthread used, the library versions (xgboost, numpy, pandas), the acknowledged alarms, the stage T status and, when it is "frozen", the sha256 of the generator module and of `manifest_T0.json`. The library versions are a record, not a gate: a final run under another xgboost version prints a warning line in its report. The same file is committed to the repo and pushed before K3b.
6. **Changes after the freeze.**
   - (a) Unpinned code: allowed with a dated entry in `freeze_amendments.json` (commit, what changed, why, Maor's word). `check_freeze` still passes, every final run records its commit id, and the report lists the amendments. This is the path for a fault in `report.py` or in a cell found after the opening. Every record stores the sha256 of the code on its own path, per kind of record (Task 6), so after such a fix the records of that kind are made again and not reused, and the other kinds are kept (rulings R27, R35).
   - (b) A pinned file, before `opened.json` exists: an ordinary new freeze. The learning tables are rebuilt when a feature module changed; the old file is kept as `freeze_superseded_<n>.json`.
   - (c) A pinned file, after `opened.json` exists: only through a flagged second freeze. `posthoc_ack.json` (dated, Maor's words, the reason) must exist; K3f then runs with `post_hoc: true` and writes `freeze_posthoc_<n>.json`; `check_freeze` accepts that file only with its acknowledgement; every record made under it carries `post_hoc: true` and the sha256 of that freeze file and is written to its own folder `eval/learner/posthoc_<n>/`, so the first freeze's records stay where they are and the report prints both wherever both exist. Without the acknowledgement `check_freeze` refuses and nothing runs. Nothing is labelled post hoc by itself.
7. **The opening (K3b).** Before the opening, K3b builds the feature tables of the test streams and `same_as_stored`, the anchor check and the NaN-share gate must pass. None of these reads a learner score; the anchor check reads the planted truth only to recompute numbers of the stored methods that D4 and C0 already printed. So a feature fault found there still falls under step 6b. `run_learner` calls `check_freeze` at its start (every pinned hash recomputed; any mismatch refuses) and writes `opened.json` immediately before the first frozen booster is applied to a test-stream table.
8. **Further TGN seeds (phase fit_seed, cell S2f; ruling R17).** Allowed after `opened.json` and not post hoc, because the recipe is pinned: it runs only after `check_freeze` passes, reads only the allow-listed seed-k learning tables, uses the frozen yaml and nthread, and writes `freeze_seed_<k>.json` (booster hashes and input-table hashes). Before fitting it checks that the seed-k tables differ from the pinned seed-0 tables only where the TGN enters (ruling R28): the thirteen columns that no pipeline component feeds (the eleven cheap features, overlap_share, forman_f) agree within `same_as_stored`'s tolerance, and s_geom and s_temp within the cross-host tolerance of Task 7; only s_embed and s_curvdyn may move. The final phase with seed k makes the same check on the test tables against K3b's, and loads only boosters listed in that file. The leave-one-stream-out refits are not repeated per seed (stage S computes no interval).
9. **Stages T and U.** They fit nothing and load the frozen seed-0 boosters. Their reading rules are functions of `decide.py` and text of the yaml, so they are pinned; their cells and record code are unpinned and fall under step 6a.

### 7.5 Diagnostics (reported, no gate)
- Period drift (`period_drift`): per feature, the KS distance between natural validation rows (learn10) and natural test rows (inj0), and the AUROC of a classifier told to separate the two periods. Read after the freeze; it changes nothing. It is read for `s_embed` in particular: the TGN checkpoint was picked on validation link prediction, so validation rows are not exactly "out of sample like test rows" for it (ruling R15). numpy only (its own KS distance and `ranking_metrics` for the AUROC), no scipy and no sklearn.
- Planted-row shift (`planted_feature_shift`, ruling R15): per level, the KS distance of burst_z and of s_temp between the scored planted rows of the learning streams and those of the test streams (learning windows are 48 / 96 / 191 days against about 69 / 138 / 276).
- Gain importance of learner_full, as a secondary reading next to comparison C.
- The leave-one-stream-out range of section 7.1.
- Counts: rows dropped by the mask of choice 3, positives per kind and level, NaN share per feature, rows whose `cited_age_days` was set to NaN, the kept counts of the unseen-identities view.
- Gate, not a diagnostic: the NaN share of every feature agrees between the learning tables and the test tables within 5 percentage points, else K3b stops before any booster is applied (a silently empty feature on one side).

## 8. Files

| File | Pinned | Responsibility |
|---|---|---|
| `src/citecurv/eval/inject_run.py` (modify) | no | `plant_groups(period=...)`, `learning_checks`, `injected_calibration(boundary_t=...)` |
| `src/citecurv/eval/learner/__init__.py`, `features.py` (create) | yes | feature blocks, feature sets and `build_table` |
| `src/citecurv/eval/learner/train.py` (create) | yes | rows, weights, fit, score, block contributions |
| `src/citecurv/eval/learner/decide.py` (create) | yes | folds, rows, fit inputs, rehearsal, control, alarms, every fit, the freeze and its checks, the success rule, the share wording, the reading rules of stages S and U, the comparator lists |
| `src/citecurv/eval/learner/records_ring.py`, `records_real.py`, `records_capped.py` (create) | no | one module per kind of record: ring records, contribution files and the leave-one-stream-out range; real-case intervals and the unseen-identities mask; capped records |
| `src/citecurv/eval/learner/report.py` (create) | no | `run_learner`, the file list of each record kind, diagnostics, tables |
| `configs/learner.yaml` (create) | yes | every constant sections 5 to 7 and 12b fix |
| `notebooks/50_eval.ipynb` (modify) | no | cells K0, K1, K2, K3a, K3r, K3f, K3b, S1, S2f, S2, U0, X1, X2, X3; write guard |
| `docs/colab_runbook.md`, `PROGRESS.md` (modify) | no | section 14; rows per step |
| `tests/test_inject_period.py`, `test_learner_features.py`, `test_learner_train.py`, `test_learner_decide.py`, `test_learner_report.py`, `test_learner_cells_dry_run.py` (create); `test_inject_run.py`, `test_tgn_inject.py`, `test_eval_notebook.py` (extend) | no | below |

Stage T adds its generator module, its tests and cell T0 through its own addendum (section 12b).

## Review focus

1. A row outside the learning period, or any row of a test stream, reaches a fit. Expected: `fit_inputs` and `training_frame` raise. (Tasks 4, 5)
2. Planted learning rows of a held-out level stay in the fold as negatives. Expected: dropped. (Task 4)
3. The two sides get features from different code or with different signs (stored control frames carry a minus sign). Expected: one builder, pinned feature-source modules, and a known-answer check against inj0's stored `coupling.parquet` and `cosine.parquet`. (Tasks 3, 5, 7)
4. An id or a date becomes a feature (planted rows carry the largest ids). Expected: the model's feature names equal the chosen set exactly, and renumbering event ids leaves every prediction unchanged. (Task 4)
5. Rows with many NaN features (cited work without a reference list, fewer than 3 venue citers, no earlier citation). Expected: a finite score for every scored row and no NaN in an evaluated frame. (Tasks 3, 4)

---

## 9. Build tasks (laptop, test-first)

Every task: write the test, see it fail, write the code, see it pass, show the test can fail by breaking the code once on a scratch copy, commit. Verify line for all: `.venv\Scripts\python.exe -m pytest tests\<file> -q`.

xgboost on the laptop (decided by Maor, 2026-12-15 15:12): it is installed in the laptop venv before Task 1, so the xgboost tests of Tasks 4 to 7 go red and green on the laptop. It is an install, so his vet-before-install rule applies in full: the source is read and the owner checked against the registry's own API, the first install and run happen in a sandbox outside OneDrive with the behaviour reported (what the install pulls in besides xgboost is part of that report), and the real install waits for his second yes at that moment. The install is done by the session that holds his word then, not by a build task. If the vet ends in REJECT or he says no at the second yes: the xgboost tests use `pytest.importorskip("xgboost")` and go red and green only in K0 on Colab, and the cells' dry run uses a deterministic stand-in with the interfaces of `train.fit`, `score` and `block_contributions`.

### Task 0: the laptop's known failures, measured once

- [x] After the install: run the whole suite and record the failing test ids in the repo copy of this plan (before the install the suite has 24 known failures: scipy 19, sklearn 2, xgboost 3 missing). Every later task compares the whole-suite result with that recorded list, not with a number written here.

  **Recorded 2026-12-21 18:17 to 18:21 (build session, at 69c64b7, laptop `.venv` with numpy 2.5.1, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1):** 995 passed, 49 skipped, 0 failed in 225 s. Known failing test ids: none. Every later whole-suite run must show 0 failed.

### Task 1: planting inside a period

**Files:** modify `src/citecurv/eval/inject_run.py`; test `tests/test_inject_period.py`.

**Interfaces.** Produces:
`plant_groups(events, works, cutoff, r, *, node_ids, exclude_ids, context_max_id, n_cartels=10, min_scored=40, max_cartels=50, k=3, groups=GROUPS, period=None) -> PlantedStream`. `period=None` keeps today's behaviour exactly. `period=(t_lo, t_hi)`: every paper that makes a planted citation is published in [t_lo, t_hi]; the windows are WINDOW_FRACTIONS x (t_hi - t_lo); `meta` gains "period". Done by handing `inject_cartel` a works frame cut at t_hi as the member pool (the recipient pool is cut the same way); `inject.py` itself is not changed. [Amended 2026-12-22, see "Amendment after K1's stop" below the build record: `inject.py` changed once, to skip an age-matched field whose recipient pool is too small.]
`learning_checks(planted, works, *, context, coupling, t_lo, t_hi, k=3, age_band=(0.40, 0.60), age_backstop=(0.30, 0.70)) -> dict`: per group n_planted, n_scored, n_cartels, cartels_with_0_events, the AUROC of minus cited age (fixed direction) of scored planted rows against natural scored rows of the period whose cited work is a slice work, and its cartel-clustered SE. Reads no label. `split_reasons` is reused on its output, so the output uses exactly the keys that function reads (`inject_run.py`, `split_reasons` and `stop_reasons`): per group `dst_age_auroc_primary`, `dst_age_se_primary`, `cartels_with_0_events`, and at the top level `age_band` and `age_backstop` (ruling R14: with any other key name the age gate passes without checking anything).

- [x] Tests (mini fixture `tests/fixtures/mini_stream` and a synthetic stream from `citecurv.data.synthetic`):
  - `test_default_period_is_unchanged`: `plant_groups(...)` with and without `period=None` gives equal planted rows, truth and cartels, and equals a golden sha256 of the planted rows taken from the code before the change.
  - `test_period_bounds_every_planted_row`: with `period=(t_lo, t_hi)` every planted t lies in [t_lo, t_hi], and every row with t < t_lo equals the natural stream's.
  - `test_period_members_respect_excludes`: no member is in `exclude_ids`; ids start at base + r x 10^7.
  - `test_age_matched_recipients_are_older`: every recipient is published before each donor that cites it.
  - `test_period_without_donors_raises`: a period holding fewer eligible papers than one cartel raises ValueError.
  - `test_learning_checks_reads_no_label`: `inspect.signature(learning_checks)` has no parameter named `event_labels` or `labels`, and the direction of the age reading is the constant -1 x age (no sign fitted).
  - `test_learning_checks_feed_split_reasons` (must fail when the keys are wrong): a planting whose recipients are forced young makes `split_reasons(learning_checks(...))` return a stop reason; the healthy planting returns none.
- [x] Code, pass, break once, commit `feat(inject): plant_groups in a period, learning_checks`.

### Task 2: gates with a boundary

**Files:** modify `src/citecurv/eval/inject_run.py`; extend `tests/test_inject_run.py`, `tests/test_tgn_inject.py`.

**Interfaces.** Produces `injected_calibration(inj_run_dir, base_run_dir, *, boundary_t=None) -> dict`. `None`: as today. With a value below the run's cutoff: compares zstats.json, thresholds.json, the cold-start fitted parts and the component columns on rows with t <= boundary_t; does not compare weights.json or the learned head (they read validation labels on rows the planting changes) and lists them under "not_compared".
No change to `inject_dyglib_dataset` and `injected_tgn_outputs`: the tests pin that they accept a boundary inside the pre-cutoff span.

- [x] Tests:
  - `test_calibration_boundary_ignores_validation_changes`: two runs equal up to boundary_t and different after it PASS with `boundary_t`, FAIL without it.
  - `test_calibration_boundary_catches_prefix_change`: one changed component value at t <= boundary_t FAILS.
  - `test_inject_dataset_with_inner_boundary` (toy dataset of `test_tgn_inject.py`): planted rows at days inside the pre-cutoff span with `cutoff=boundary`; rows with t <= boundary are a common prefix with unchanged node indices; a planted t <= boundary raises.
  - `test_injected_outputs_with_inner_boundary`: `injected_tgn_outputs(..., cutoff=boundary)` copies exactly the rows with t <= boundary and raises on a drift above the tolerance.
- [x] Code, pass, break once, commit `feat(inject): calibration and TGN merge at a boundary before the cutoff`.

### Task 3: the feature table

**Files:** create `src/citecurv/eval/learner/__init__.py`, `features.py`; test `tests/test_learner_features.py`.

**Interfaces.** Produces:
```python
OURS_TGN = ("s_embed",)
OURS_CURV = ("s_geom", "overlap_share", "forman_f")
OURS_CURVDYN = ("s_curvdyn",)                       # mixed: curvature x TGN (rulings R3, R18)
OURS_RATE = ("s_temp",)
CHEAP = ("cited_age_days", "in_deg_src", "out_deg_src", "in_deg_dst", "out_deg_dst", "venue_gini", "burst_z",
         "ref_overlap", "emb_cosine", "cited_ref_count", "citing_ref_count")
TIER2 = ("in_deg_src", "out_deg_src", "in_deg_dst", "out_deg_dst", "venue_gini", "burst_z", "ref_overlap",
         "emb_cosine")                              # the stored xgboost row's usable features
FEATURES = (*OURS_TGN, *OURS_CURV, *OURS_CURVDYN, *OURS_RATE, *CHEAP)       # 17
FEATURE_SETS = {"full": FEATURES, "cheap": CHEAP, "tier2": TIER2,
                "no_curv": tuple(f for f in FEATURES if f not in (*OURS_CURV, *OURS_CURVDYN)),   # 13
                "no_curv_core": tuple(f for f in FEATURES if f not in OURS_CURV),                # 14
                "no_tgn": tuple(f for f in FEATURES if f not in (*OURS_TGN, *OURS_CURVDYN)),    # 15
                "no_tgn_core": tuple(f for f in FEATURES if f not in OURS_TGN)}                 # 16
FEATURE_SOURCES = {...}   # feature -> frozenset of {"tgn", "curvature", "rate", "counts", "text", "venue"}
KEYS = ("event_id", "src_id", "dst_id", "t", "split", "cold_start")

def build_table(events, works, run_scores, *, context, coupling, embeddings=None, cosine=None,
                tier_cfg=None) -> pd.DataFrame
def val_rows(table) -> pd.DataFrame            # the rows with split == "val", the only rows a fit may read
def code_record(repo_root) -> dict             # sha256 of features.py and of the six feature-source modules
def same_as_stored(table, *, coupling=None, cosine=None, controls=None, tol=1e-12) -> dict
```
`build_table`: `run_scores` is the stream's `full_0/scores.parquet` frame; `coupling` is `reference_overlap`'s frame for the same events and context; `cosine` (event_id, cosine) replaces the embedding pass when given. Returns KEYS + FEATURES in canonical (t, event_id) order, one row per event; raises ValueError when `run_scores` or `coupling` does not hold exactly the events' ids, when both `embeddings` and `cosine` are None, and when `works` has no `venue_id` column (each would give a silently empty feature). `cited_age_days` is NaN where the cited work's first day is after t (section 4). `same_as_stored` returns a `pipeline.gate` dict comparing `overlap_share` with a stored coupling frame, `emb_cosine` with a stored cosine frame, and `cited_age_days`, `cited_ref_count`, `citing_ref_count` with stored control frames (signs undone).

- [x] Tests (mini fixture; one `run_pipeline(variant="full")` in static mode gives `run_scores`):
  - `test_columns_and_order`: columns are exactly KEYS + FEATURES; row order canonical; `len(FEATURES) == 17`; the sets full, cheap, tier2, no_curv, no_curv_core, no_tgn, no_tgn_core have 17, 11, 8, 13, 14, 15, 16 names.
  - `test_ablation_sets_by_source`: by FEATURE_SOURCES, no feature of "no_tgn" has "tgn" among its sources and no feature of "no_curv" has "curvature"; `s_curvdyn` has both; "no_curv_core" is "no_curv" plus `s_curvdyn`; "no_tgn_core" is "no_tgn" plus `s_curvdyn`.
  - `test_each_feature_equals_its_source`: column by column against `counting_controls`, `degree_features`, `compute_features`, `embedding_cosine`, `forman_screen`, with the signs of section 4 (`cited_age_days == -dst_age score` on rows where that is not negative, `overlap_share == -coupling_share score`).
  - `test_age_before_first_day_is_nan`: a fixture row cited before the cited work's first reference day gets NaN, not a negative age.
  - `test_table_is_causal`: for a day T after the cutoff (so every train-fitted object, the s_curvdyn ridge and its PCA included, sees the same rows), the rows with t <= T of `build_table` on the whole stream equal `build_table` on the stream cut after T (components recomputed by a second pipeline run on the cut stream, same cutoff). The fixture holds the row of the test above.
  - `test_missing_text_or_venue_raises`.
  - `test_mismatched_inputs_raise`: a coupling frame of another stream, or run scores missing one event, raises.
  - `test_same_as_stored_can_fail`: PASS on its own outputs; FAIL when one stored value moves by 1e-6.
  - `test_nan_features_stay_nan`: a cited work without a reference list gives NaN in overlap_share and forman_f, and the row is kept.
  - `test_val_rows_holds_no_other_split`; `test_code_record_names_seven_files` (and changes when one of them changes).
- [x] Code, pass, break once, commit `feat(learner): one feature table for every stream`.

### Task 4: rows, weights, fit, score

**Files:** create `src/citecurv/eval/learner/train.py`; test `tests/test_learner_train.py`.

**Interfaces.** Produces:
```python
LEVELS = ("blatant", "moderate", "subtle")
def training_frame(tables: dict, truth: dict, event_labels, *, levels, targets=("ring", "real"),
                   kind="age_matched", mask_work_ids=frozenset(), shares=None) -> pd.DataFrame
def fit(frame, features, *, seed=0, nthread=1, params=None, num_boost_round=300)   # -> xgboost.Booster
def score(booster, table, features, *, part="test") -> pd.DataFrame               # event_id, score
```
`training_frame`: `tables` = {r: build_table frame of learning stream r}, `truth` = {r: that stream's truth}. Keeps rows with split == "val" and not cold. Row kinds: "ring" = planted row of `kind` and a level in `levels`; "real" = retraction-positive natural row; "neg" = every other natural row. Dropped: planted rows of other levels or kinds; natural rows whose citing or cited work belongs to a cartel of a level not in `levels` (the `cartel_clusters` membership of that stream's truth); rows whose citing or cited work is in `mask_work_ids`; "real" rows when "real" is not a target; "ring" rows when "ring" is not a target. Columns: event_id, r, kind, y, w, FEATURES. Weights as section 5 (`shares` default {"ring": 0.5, "real": 0.5}, or 1.0 for a single target). Raises ValueError when a table holds no "val" row, when a table has a planted row with split != "val" (a test stream was passed), when a planted row is retraction-positive, or when a kind in `targets` has no row.
`fit` uses `tier2_xgb.DEFAULT_PARAMS`, DMatrix weights, `scale_pos_weight` 1, feature names = `features`. `score` returns the predicted probability for rows of `part` that are not cold.
Per-citation breakdown (choice 5):
```python
BLOCKS = {"tgn": OURS_TGN, "curvature": OURS_CURV, "curvdyn": OURS_CURVDYN, "rate": OURS_RATE, "cheap": CHEAP}
def block_contributions(booster, table, features, *, part="test") -> pd.DataFrame
# event_id, margin, bias, c_tgn, c_curvature, c_curvdyn, c_rate, c_cheap
```
`block_contributions` sums `booster.predict(DMatrix, pred_contribs=True)` inside each block of BLOCKS (a block with no feature in `features` gives 0.0); `margin` is the raw log-odds; rows as `score`.

- [x] Tests:
  - `test_rows_are_validation_scored_only`.
  - `test_passing_a_test_stream_raises`: a table whose planted rows have split "test" raises.
  - `test_held_out_level_is_dropped_not_negative`: with `levels=("moderate", "subtle")` no blatant planted id is in the frame.
  - `test_held_out_level_context_is_dropped`: a natural row citing a member of a held-out-level cartel is not in the frame.
  - `test_mask_drops_both_sides`: a work in `mask_work_ids` removes rows where it cites and where it is cited.
  - `test_weight_shares`: sum of w over neg, ring, real is N, N/2, N/2 (N = number of negatives); a single-target frame gives N and N.
  - `test_single_target_frames`: rings-only has no "real" row, real-only has no "ring" row.
  - `test_fit_is_deterministic_and_named` (xgboost): two fits give equal predictions; `booster.feature_names == list(features)`.
  - `test_ids_do_not_matter` (xgboost): renumbering event_id in the table, with the row order kept, leaves the scores equal row for row within 1e-9.
  - `test_all_nan_row_scores_finite` (xgboost).
  - `test_learns_a_planted_signal` (xgboost): on a synthetic table where one feature separates the ring rows, held-out AUROC is above 0.9; with that feature shuffled it is inside 0.5 +- 0.1.
  - `test_block_contributions_sum_to_margin` (xgboost): on every row, bias + the five blocks equal `booster.predict(output_margin=True)` within 1e-4; a model fitted on the "cheap" set gives c_tgn = c_curvature = c_curvdyn = c_rate = 0.0; a model fitted on "no_curv_core" gives c_curvature = 0.0 and a c_curvdyn column that is not all zero.
  - `test_block_contributions_follow_the_signal` (xgboost): on the synthetic table above with `s_geom` as the separating feature, the mean c_curvature of ring rows is above that of negatives and every other block's mean absolute contribution is smaller than curvature's.
- [x] Code, pass, break once, commit `feat(learner): training rows, weights, fit and score`.

### Task 5: decisions (the pinned module) and the frozen config

**Files:** create `src/citecurv/eval/learner/decide.py`, `configs/learner.yaml`; test `tests/test_learner_decide.py`.

**Interfaces.** Consumes Tasks 3 and 4. Produces:
```python
FOLDS = {"lolo_blatant": ("moderate", "subtle"), "lolo_moderate": ("blatant", "subtle"),
         "lolo_subtle": ("blatant", "moderate"), "all": LEVELS}
ROWS = {"learner_full": ("full", ("ring", "real")), "learner_cheap": ("cheap", ("ring", "real")),
        "learner_tier2": ("tier2", ("ring", "real")),
        "learner_no_curv": ("no_curv", ("ring", "real")), "learner_no_curv_core": ("no_curv_core", ("ring", "real")),
        "learner_no_tgn": ("no_tgn", ("ring", "real")), "learner_no_tgn_core": ("no_tgn_core", ("ring", "real")),
        "learner_rings_only": ("full", ("ring",)), "learner_real_only": ("full", ("real",))}          # 9
LOSO_ROW = "learner_full"                # refitted with each learning stream left out, per fold
COMPARISON_A = ("full", "no_curvature", "no_temporal", "full_learned", "xgboost", "cola", "tier1_venue_gini",
                "tier1_rank_avg", "tier1_burst_z", "tier1_ref_overlap", "dst_age", "coupling_share",
                "cited_ref_count", "citing_ref_count", "text_cosine")                                 # 15
COMPARISON_T = tuple(m for m in COMPARISON_A if m not in ("no_temporal", "full_learned", "cola"))    # 12
COMPARISON_REAL = ("xgboost", "dst_age", "full", "full_learned", "no_curvature")               # claim 3
REAL_CLUSTERINGS = ("src", "dst", "batch")
CLAIMS = {"claim_1": COMPARISON_A, "claim_2": ("learner_cheap",), "claim_3": COMPARISON_REAL}
PINNED_FILES = ("configs/learner.yaml", "src/citecurv/eval/learner/features.py",
                "src/citecurv/eval/learner/train.py", "src/citecurv/eval/learner/decide.py",
                "src/citecurv/eval/baselines/tier1_stats.py", "src/citecurv/eval/baselines/tier2_xgb.py",
                "src/citecurv/eval/controls.py", "src/citecurv/curvature/overlap.py",
                "src/citecurv/curvature/screen.py", "src/citecurv/pipeline.py")
FIT_INPUT_KEYS = ("phase", "tables", "truth", "cartels", "event_labels", "mask_work_ids", "config", "out_dir",
                  "tgn_seed")

def fold_for_group(group: str) -> str        # "age_matched/blatant" -> "lolo_blatant"; "plain/..." -> "all"; else raises
def half_of(src_ids) -> np.ndarray           # "A" / "B" by a fixed hash of the citing work id
def make_mask(works, labels, *, expected=None) -> np.ndarray     # the work ids of choice 3; K3a only
def fit_inputs(spec: dict) -> dict           # loads the allow-listed inputs; see below
def rehearsal(inputs, cfg) -> dict           # {row: {level: auroc}}, rows learner_full and learner_cheap
def shuffled_truth_control(inputs, cfg, *, n_shuffles=20, seed=0) -> dict   # values, mean, se, n_flag
def alarms(rehearsal_out, control_out, cfg) -> list[dict]
def fit_all(inputs, cfg, out_dir, *, nthread) -> dict        # 36 boosters + 4 per learning stream: name -> {path, sha256}
def write_freeze(out_dir, repo_root, boosters, *, nthread, tables_sha, alarm_ack=None, post_hoc=False) -> dict
def check_freeze(out_dir, repo_root) -> dict                 # raises on any pinned mismatch
def mark_opened(out_dir, *, stage, commit) -> None
def fit_seed(inputs, cfg, out_dir, repo_root, *, k) -> dict  # the 36 boosters of TGN seed k
def seed_tables_differ_only_by_tgn(seed0_table, seedk_table, *, tol, component_tol) -> dict   # a gate dict
def check_seed_freeze(out_dir, k) -> dict
def check_stage_t(out_dir, repo_root, cfg) -> dict          # the generator and manifest_T0 against their pin
def write_stage_t_freeze(out_dir, repo_root, cfg) -> dict   # status "deferred" only: eval/learner/t/freeze_t.json
def load_booster(out_dir, row, fold, *, left_out=None, tgn_seed=0)   # refuses a file whose sha256 is not frozen
def better_than(intervals: dict, *, levels_needed=2) -> str   # "established" / "not established" / "contradicted"
def claim_outcome(by_comparator: dict | None, *, levels_needed=2) -> dict   # {"outcome", "failed": [...], "contradicted_by": [...]}
def share_reading(upper: dict, lower: dict) -> str           # "adds" / "null" / "better_without" / "not_established"
def seed_stability(first: dict, points_by_seed: dict) -> dict
def stage_u_reading(first: dict, fresh: dict, pooled: dict) -> dict
```
An "intervals" dict is one comparison on one metric: {level: {"point": float, "lo": float, "hi": float}} over the three age-matched levels (for claim 3 the three keys are the clusterings of REAL_CLUSTERINGS for one real-case comparison, and `levels_needed` is 3); `by_comparator`, `first`, `fresh` and `pooled` are {comparator: intervals}.

What each function fixes (sections 7.3, 7.4 and 12b are the specification; nothing here adds to them):
- `fit_inputs`: raises on a spec key outside FIT_INPUT_KEYS, on a table holding a row with split != "val", on a table path outside `eval/learner/` (or `eval/learner/seed_<k>/` when `tgn_seed` is k), and on a table whose code record (`features.code_record`) differs from the installed files; returns the tables, the truths, `mask_work_ids`, and the event labels cut to the event ids of the tables.
- `mask_work_ids` is defined as `source_check` counted the 1,353: slice works with a DOI and `is_retracted_oa` true whose normalised DOI is not in `labels.parquet`. K3a computes it once with `make_mask` and saves `eval/learner/mask_work_ids.parquet`, whose sha256 goes into `freeze.json`; the fitting phases read only that file, never the label list. `make_mask` asserts its count against the yaml's expected count (1,353, from `results/c0_idea1_2026-12/summary.json`), which the dry run overrides.
- `rehearsal`, `shuffled_truth_control`, `alarms`: section 7.4 steps 1, 2 and 4 exactly (halves by `half_of`, the last learning stream read and the others fitted, rows learner_full and learner_cheap, the primary view, the three alarms a, b, c; `alarms` returns one dict per alarm with its name, row, level and value).
- `fit_all`: every (row, fold) of ROWS x FOLDS through `training_frame` and `fit`, then LOSO_ROW again per fold with each learning stream left out (booster names `<row>__<fold>` and `learner_full__<fold>__without_<r>`). Raises when `opened.json` exists and `post_hoc` was not acknowledged.
- `write_freeze` / `check_freeze`: section 7.4 steps 5 to 7. `write_freeze` raises when `rehearsal.json`'s record (the pinned code files, and the yaml without its `stage_t` block) differs from the files it hashes. `check_freeze` recomputes the sha256 of every file of PINNED_FILES, of every booster, of `mask_work_ids.parquet`, of the learning tables when they are present, and of the stage T files when `stage_t.status` is "frozen"; it accepts `freeze_posthoc_<n>.json` only with `posthoc_ack.json`.
- `fit_seed` / `check_seed_freeze`: step 8. `fit_seed` calls `check_freeze` first, runs `seed_tables_differ_only_by_tgn` on every learning table (a FAIL raises), fits ROWS x FOLDS on the seed-k tables with the frozen nthread, and writes `freeze_seed_<k>.json`.
- `check_stage_t`: raises when the status is "withdrawn"; with "frozen" it checks the generator module (its path is in the yaml) and `manifest_T0.json` against the sha256 values in `freeze.json`; with "deferred" it checks them against `eval/learner/t/freeze_t.json`, which cell T0 writes through `write_stage_t_freeze` before any model scores a stage T stream, and raises when that file is missing (section 12b).
- `better_than`, `claim_outcome`: section 7.3. The metric is chosen by the caller, who passes the AUROC intervals for the verdict and the AP intervals for the AP reading. `levels_needed` is 2 for claims 1 and 2 and 3 for claim 3 (every clustering); `claim_outcome` returns the outcome "not testable" when it is handed None, which the caller does for claim 3 when the unseen-identities view is below its floor.
- `share_reading`: the four ordered cases of section 7.3; the sentences live in the yaml per block ("curvature", "tgn").
- `seed_stability` (stage S, ruling R6): for a claim established on seed 0, "not stable across TGN trainings" when, for any comparator and level of the claim, a point difference on seed 1 or 2 lies below the lower bound of seed 0's interval, else "stable"; for a claim not established on seed 0 it returns "not applicable" and the points are still printed. For claim 3 the points are those of the unseen-identities view, and the bound is the lowest of seed 0's three lower bounds.
- `stage_u_reading`: section 12b, stage U, for claims 1 and 2 only (claim 3 has no track in stages T and U): the three outcomes (first test, fresh realisations, six pooled), and, only when the first test's outcome is "established", the flag "consistent" with the list of cells that break it.

`configs/learner.yaml` holds, and a test checks each against the code constant it mirrors: B and C; the realisation numbers per stage (learning 10 to 12 with 13 to 15 in reserve, first test 0 to 2, stage T 20 to 22 with 23 to 25 in reserve, stage U 3 to 5); the 17 feature names and the seven feature sets; the fit settings, rounds, seed and the nthread rule; the weight shares; FOLDS and ROWS; the rehearsal rows and the three alarm rules; the success rule (metric auroc, second reading ap, view primary, two of three levels, 1000 draws, seed 0); COMPARISON_A, COMPARISON_T, COMPARISON_REAL with its three clusterings, and the lists of comparisons D and E; the wording of the four share cases per block; the unseen-identities floor (40 positive events, 5 positive clusters per clustering); the NaN-share gate (5 points); the expected count of `mask_work_ids` (1,353); stage S's seeds and reading rule; the `stage_t` block (status, the fixed parts of section 12b with the group names `age_matched/<level>`, and the generator module's path); stage U's reading rule and power line.

- [x] Tests (a fixture with three hand-made learning realisations, fake paths):
  - `test_fold_for_group` (a kind other than age_matched and plain raises); `test_rows_name_known_feature_sets` (9 rows); `test_yaml_mirrors_the_code` (every constant listed above).
  - `test_fit_inputs_allow_list`: an extra spec key raises; a table with a "test" row raises; a table path under `eval/s45` raises; the labels handed on hold only event ids of the tables; `test_fit_inputs_refuses_table_of_other_code`; `test_make_mask_count_guard` (a count other than the expected one raises).
  - `test_rehearsal_rows_are_disjoint`: no event id is both a fitted row and a read row; `test_rehearsal_fits_only_full_and_cheap`; `test_rehearsal_reports_levels` (xgboost).
  - `test_shuffled_flags_are_shared_and_split`: the flagged ids are equal in every stream, fitted ids lie in half A and read ids in half B; `test_shuffled_truth_control_is_near_chance` (xgboost).
  - `test_alarm_rules` on hand-made outputs: learner_cheap at 0.996 gives alarm a; learner_full at 0.54 gives alarm b; learner_real_only is never read; a control mean outside 0.5 +- 3 standard errors gives alarm c; a healthy output gives none.
  - `test_positive_control_trips_the_alarm` (xgboost): with a noisy copy of the truth flag added to the cheap features, the rehearsal raises alarm a.
  - `test_fit_all_counts_and_names` (xgboost): 36 + 4 x n boosters for n = 3 and for n = 4 learning streams; each leave-one-stream-out booster's training frame holds no row of the left-out stream.
  - `test_freeze_lists_every_pinned_file`; `test_check_freeze_refuses_changed_pinned_file` (parametrised over PINNED_FILES and one booster); `test_check_freeze_accepts_changed_report_code` (an edit to `report.py` or to the notebook passes).
  - `test_freeze_refused_after_opened`; `test_freeze_refused_with_unacknowledged_alarm`; `test_freeze_accepted_with_alarm_ack` (the ack is copied into freeze.json); `test_freeze_refused_without_stage_t_status`; `test_freeze_refuses_unrehearsed_code` (a pinned file edited after the rehearsal); `test_freeze_accepts_stage_t_status_set_after_rehearsal`.
  - `test_posthoc_freeze_needs_ack_and_flags`: without `posthoc_ack.json` a freeze after `opened.json` raises; with it the file is `freeze_posthoc_1.json` and `check_freeze` returns `post_hoc: True`.
  - `test_seed_refit_allowed_after_opened`; `test_seed_refit_refused_when_check_freeze_fails`; `test_seed_final_refuses_changed_seed_booster`; `test_seed_tables_check` (a changed cheap column fails, a changed s_embed passes).
  - `test_load_booster_refuses_unfrozen_file`; `test_check_stage_t` (one case per status, and a changed generator file under "frozen" raises); `test_write_stage_t_freeze_only_when_deferred`.
  - `test_success_rule`: `better_than` on hand-made interval dicts: "established" needs a lower bound above 0 on two of three levels and three positive points (an interval wholly below 0 does not count as "excludes 0" here); "contradicted" needs an upper bound below 0 on two levels; everything else is "not established".
  - `test_claim_outcome`: one failing comparator of fifteen gives "not established" and names it; one contradicting comparator gives "contradicted".
  - `test_claim_3_rule`: with `levels_needed=3`, "established" needs a lower bound above 0 under all three clusterings; one clustering whose interval holds 0 gives "not established"; "contradicted" needs an upper bound below 0 under all three, and two of three give "not established"; None gives "not testable".
  - `test_share_reading`: one hand-made case per outcome, and the order of the cases (a lower bound that passes wins over an upper bound that holds 0).
  - `test_seed_stability`: only an established claim can be "not stable"; a point below seed 0's lower bound triggers it; a sign flip above that bound does not.
  - `test_stage_u_reading`: the three outcomes come from `claim_outcome` on each input; "consistent" is None unless the first outcome is "established"; a contradicted comparator on the fresh realisations, or a non-positive fresh point on a cell whose first-test lower bound was above 0, makes it False and lists the cell.
- [x] Code, pass, break once, commit `feat(learner): pinned decisions, fits, freeze and the frozen config`.

### Task 6: records and orchestration (the unpinned module)

**Files:** create `src/citecurv/eval/learner/records_ring.py`, `records_real.py`, `records_capped.py`, `report.py`; test `tests/test_learner_report.py`.

**Interfaces.** Consumes Tasks 3 to 5. Produces:
```python
def learner_injection_record(row, frames_by_fold: dict, planted, labels, **kw) -> dict
def learner_real_intervals(pairs: list, labels, events, batches, *, row_mask=None, n_draws=1000, seed=0) -> list[dict]
def positive_cluster_counts(events, labels, batches, row_mask) -> dict              # {"src": n, "dst": n, "batch": n}
def unseen_identity_mask(natural_events, event_labels, cutoff_c) -> pd.Series      # event_id -> keep
def capped_learner_records(scores_by_fold: dict, subset, track) -> list[dict]
def contribution_frame(boosters_by_fold: dict, table, truth) -> pd.DataFrame
def loso_range(frames_by_left_out: dict, planted, labels) -> dict                   # {group: (min, max) of AUROC}
def period_drift(table_a, table_b, features=FEATURES) -> pd.DataFrame
def planted_feature_shift(learn_tables, learn_truth, test_tables, test_truth,
                          features=("burst_z", "s_temp")) -> pd.DataFrame
def run_learner(spec: dict) -> list[dict]
```
- Modules, one per kind of record, so that a fix to one kind leaves the others' records alone (ruling R35): `records_ring.py` (`learner_injection_record`, `contribution_frame`, `loso_range`), `records_real.py` (`learner_real_intervals`, `positive_cluster_counts`, `unseen_identity_mask`), `records_capped.py` (`capped_learner_records`); `report.py` holds `run_learner`, the diagnostics, the tables and `RECORD_CODE`, the files on each kind's path: ring = `records_ring.py`, `report_s45.py`, `eval/metrics.py`, `inject_run.py`; real = `records_real.py`, `report_s43.py`, `report_s45.py`, `eval/metrics.py`; capped = `records_capped.py`, `baselines/run_s44.py`, `report_s45.py`, `eval/metrics.py`.
- `learner_injection_record` (ruling R14): `report_s45.injection_record` scores every planted group from one frame, so the wrapper calls it once per fold (method kind "baseline": sign +1, no NaN allowed), takes `groups[g]` from the fold `fold_for_group(g)` and records the union of the folds' inputs.
- `learner_real_intervals` (rulings R14, R23): `report_s45.real_track_records` can only make `full` minus a method, so comparison D is built here on `report_s43.paired_paper_bootstrap_both` (which takes `row_mask`), `cluster_keys` and `interval_record`, the model comparators (full, full_learned, no_curvature) passed as their own run frames, as `real_track_records` does (their cold rows hold NaN, which `as_scores_frame` with nan_rule "none" refuses), every other side through `as_scores_frame` on the rows of `eval/matrix/real_orcdir/runs/full_0`; `pairs` is a list of (left name, left frame, right name, right frame). `batches` is the batch map the stored real track used (`paper_batch.json`, written by notebook cell 22 and named in the stored report spec); the function builds `cluster_keys(events, labels, batches)` itself and raises on None or an empty map, because without the map the "batch" clustering silently equals "src" (ruling R34). `real_track_records` stays in use only for the per-row real records and the masked view of choice 3.
- `unseen_identity_mask`: section 7.1; one mask for every pair of comparison D.
- `capped_learner_records` (comparison A-capped): the stored subset is read with `run_s44.load_capped` (read-only) and `run_s44.evaluate_on_rows` runs first. Injection track: one record `learner_full` whose `groups[g]` is `run_s44.capped_record("learner_full", "model", scores_by_fold[fold_for_group(g)], subset, ...)["groups"][g]`, whose `pooled_auroc` is the mean of those group AUROCs, and whose top-level `test` and `reweighted` are left empty (the capped table's "all" row would otherwise mix models of different folds), plus one record `learner_full_seen` from fold "all" as it comes. Real track: one record from fold "all". The records go to the learner's own folder and are joined to the stored capped records only in the tables step.
- `contribution_frame` (choice 5): for learner_full, the age-matched planted rows of level L from fold lolo_L, every other scored row from fold "all"; a column `fold` names the model; one `contributions_<stream>.parquet` per test stream.

`run_learner(spec)`: `spec["phase"]` is "rehearsal", "freeze", "fit_seed" or "final"; `spec["stage"]` is "first" (default), "S", "T" or "U"; `spec["tgn_seed"]` defaults to 0; `spec["streams"]` lists the stage's ring-test realisations. The three fitting phases only call `decide.fit_inputs` and the matching `decide` function. Phase "final" never fits and takes every booster through `decide.load_booster`. Every record is written as soon as it exists and reused on a rerun only when its settings, its input hashes and its `code_sha` are unchanged (the rule of `c0_checks.run_c0`, widened by rulings R27 and R35: `code_sha` is the sha256 of the files `RECORD_CODE` lists for the record's kind). The inputs of every learner record name the booster files and the feature tables it used, and its settings carry the sha256 of the active freeze file; records made under a post hoc freeze go to `eval/learner/posthoc_<n>/`.

Final phase, stage "first", in order:
1. `check_freeze`; the anchor check (the stored `full` rows against `results/s44_s45_2026-11`, as C0 did); every test-stream table's code record against the active freeze file; the NaN-share gate of section 7.5. This step runs in the final phase of every stage.
2. `mark_opened`.
3. Score frames per (row, fold, stream) and the twelve leave-one-stream-out frames of learner_full; `as_scores_frame(..., sign=1, nan_rule="none")`.
4. `learner_injection_record` per (row, realisation); extra records `<row>_seen` for the age-matched groups from fold "all".
5. `cartel_delta(..., groups=[g])` per comparison of A, B, C and E; from each result the AUROC and the AP intervals of the primary view.
6. `claim_outcome` per claim on AUROC (the verdict) and on AP (the AP reading); `share_reading` for the two brackets; the summary lines of section 7.3.
7. Real track: per-row records and the masked view through `real_track_records`; `learner_real_intervals` for every pair of comparison D on the main view and, with `row_mask`, on the unseen-identities view; the headline view by the floor of section 7.1; `positive_cluster_counts` on the unseen-identities view; `claim_outcome` for claim 3 from that view (AUROC verdict, AP reading), or "not testable" below the floor of section 7.1.
8. `capped_learner_records`; `contribution_frame` per test stream.
9. Diagnostics of section 7.5 (`period_drift`, `planted_feature_shift`, gain importance, `loso_range`, counts); tables.

Final phase, other stages:
- Stage "S" (`tgn_seed` k above 0): raises unless `manifest_K3.json` exists and `check_seed_freeze(k)` passes; every stream path is resolved under `eval/learner/seed_<k>/` (run folders stay `full_0`: the injected cells hard-code that name, so only the TGN outputs are that seed's; ruling R14); computes no interval; writes `seed_points.csv` (comparison, group, seed, AUROC and AP of both sides, point differences) and `seed_stability` per claim. The file also holds the real-case rows of claim 3's comparators on the unseen-identities view, from the natural stream's seed-k table.
- Stage "U": raises unless `manifest_K3.json` exists; steps 3 to 6 on the fresh realisations with the comparators of the first test; then `cartel_delta` again on the six realisations pooled (inj0 to inj5) for the same comparisons; `stage_u_reading` for claims 1 and 2; records under `eval/learner/u/`. No capped records, no real track, no claim 3.
- Stage "T": raises unless `manifest_K3.json` exists and `decide.check_stage_t` passes; steps 3 to 6 with COMPARISON_T in place of COMPARISON_A, claims 1 and 2 only; records under `eval/learner/t/`, every one labelled "second ring test, without the text giveaway".

- [x] Tests (a fixture with three hand-made learning realisations and one planted test realisation, fake paths):
  - `test_final_refuses_without_freeze`; `test_final_refuses_table_of_other_code`; `test_final_never_fits` (the `train.fit` name is patched to raise; the final phase still completes); `test_opened_written_before_first_score`.
  - `test_injection_record_groups_come_from_their_fold` and `test_group_frames_come_from_their_fold`: the record of age_matched/blatant is built from the lolo_blatant model's scores (checked by planting a marker score).
  - `test_real_intervals_flip_with_the_sides` (swapping left and right flips the sign of every interval); `test_real_intervals_take_a_row_mask`; `test_real_intervals_accept_model_frames_with_cold_nan`.
  - `test_unseen_mask_drops_known_works`: a test positive whose cited work was an endpoint of a training-period positive is dropped, one whose endpoints appear in no earlier positive is kept, and every negative is kept; `test_unseen_view_below_floor_is_description` (39 kept positives, or 60 that come from three papers: no real-case view leads); `test_batch_map_required` (None raises; on a fixture with a batch paper "batch" differs from "src"); `test_claim_3_judged_on_unseen_view_only` (below the floor the outcome is "not testable", whatever the main view shows).
  - `test_capped_groups_come_from_their_fold` (marker scores per fold); `test_capped_requires_every_subset_row` (a subset row without a score raises).
  - `test_contribution_rows_name_their_fold`.
  - `test_ap_reading_beside_the_verdict`: hand-made intervals where AUROC establishes and AP does not give a summary line naming both outcomes.
  - `test_seed_stage_needs_first_result`; `test_seed_stage_needs_seed_freeze`; `test_seed_stage_writes_points_only` (no interval record with a seed above 0).
  - `test_stage_u_scores_fresh_and_pooled`: records exist for the fresh realisations alone and for the six pooled, and nothing is written outside `eval/learner/u/`.
  - `test_stage_t_needs_status`: with `stage_t.status` "withdrawn" the phase raises; with "frozen" it uses the twelve comparators.
  - `test_planted_feature_shift_reports_levels`; `test_period_drift_is_numpy_only` (the module imports neither scipy nor sklearn).
  - `test_records_reused_only_when_inputs_equal`; `test_record_remade_after_report_change`; `test_record_code_is_per_kind` (an edit to `records_capped.py` remakes only the capped records); `test_posthoc_records_have_their_own_folder`.
  - `test_final_checks_run_in_every_stage` (stages S and U refuse a table built by other code); `test_later_stages_read_two_claims`; `test_seed_points_hold_real_rows`.
- [x] Code, pass, break once, commit `feat(learner): records, intervals and the run phases`.

### Task 7: notebook cells and their dry run

**Files:** modify `notebooks/50_eval.ipynb`, `docs/colab_runbook.md`; test `tests/test_learner_cells_dry_run.py`, extend `tests/test_eval_notebook.py`.

Every cell has a watchdog, release on error, a Drive budget check, sha256 manifests, and its results printed between `=== FILE` marks, as the C0 cell. Every cell after K3f installs a commit whose pinned hashes pass `check_freeze`. Base cells of this plan are written under `eval/learner/base/host_<key>/` (per TGN seed: `eval/learner/seed_<k>/base/host_<key>/`), made once per host and reused there; the stored base folders in `eval/s45/base/` and `eval/c0_idea1/base/` are only read. Every cell of this plan may write its base cells there, whatever its own root, and makes the ones its methods need (X2 with COMPARISON_A needs `full`, `no_curvature`, `full_learned` and `no_temporal`; K3a makes only `full`).

Cross-host component check (rulings R14, R24), run by K3a, S2 and X2 on every `full` base cell they make or reuse: the maximum absolute difference per component column (s_embed, s_geom, s_temp, s_curvdyn) between this host's seed-0 base cell and each stored natural `full` run with pipeline seed 0 and TGN seed 0: `eval/matrix/real_orcdir/runs/full_0` and every `eval/s45/base/host_*/runs/full_0`. No comparable stored run exists for TGN seeds 1 and 2 (the matrix runs `full_<k>` use pipeline seed k as well), so the S cells run the check on this host's seed-0 base cell, making it when the host has none, before any seed-k cell. The tolerance is not picked: it is the largest such difference measured between the stored runs themselves, per component. When this host's difference is above it, or when fewer than two stored runs exist to measure a spread, the cell prints every number and stops for Maor.

- **K0 (CPU, a few minutes):** the test suite on this runtime (the pattern of cell 7 / D0); a read-only Drive step that prints the free space, the size of one stored injected TGN output folder and of one stored injected `runs` folder, the stored natural `full` runs with their host keys, and writes `drive_budget.json` (needed space per later step = measured size x number of streams + 20 GB).
- **K1 (CPU):** plant learn10, 11, 12 with `period=(B + 1, C)`; `learning_checks` and `split_reasons` (a stop reason stops for Maor); the count gate of section 3 (after realisation 15 still short: stop for Maor); a pre-check that `batch_boundaries` of the original and the injected timestamps agree up to the prefix length; planted files; injected DyGLib datasets with `cutoff=B`; `manifest_K1.json`.
- **K2 (L4, `CITECURV_GPU_STEP=1`):** refuses when the free space is below `drive_budget.json`'s line for it; the D3 L4 logic on the learning datasets, with its own stack file `eval/learner/gpu_stack.json`; drift check on rows with t <= B against the stored seed-0 outputs; `done.json` per stream.
- **K3a (CPU):** base cell `full` on this host and the cross-host component check; per learning stream: coupling, merged TGN outputs, the `full` cell, `injected_calibration(boundary_t=B)`; `mask_work_ids.parquet` by `decide.make_mask`; the feature table of each learning stream, saved cut by `val_rows` with its code record (the raw tier-1 features saved per stream); `run_learner` phase "rehearsal"; timing probes written to `probes.json` (one fit at final size, one `block_contributions` pass, the tier-1 pass of one whole stream). Writes no freeze. Reads no learner input from the test period.
- **K3r (CPU), only after a fix between K3a and K3f (ruling R33):** rebuilds from the stored run folders any learning table whose code record no longer matches, then `run_learner` phase "rehearsal". Runs no pipeline cell.
- **K3f (CPU, after Maor has read K3a's output and said so):** `run_learner` phase "freeze" (section 7.4 step 5); `MAX_HOURS` set from the probe fit x the number of fits (48 with three learning streams).
- **K3b (CPU, a session of its own, after Maor's word):** feature tables of inj0, inj1, inj2 and the natural stream, each with its code record; the batch map of the stored real track read and its sha256 recorded; `same_as_stored` on inj0; `run_learner` phase "final"; one timed real-track interval first, and `MAX_HOURS` set from K3a's probes and this one; tables; `manifest_K3.json`. A dropped session is resumed by rerunning the cell.
- **S1 (L4), once per seed k in (1, 2), only after K3b (choice 6):** a read-only pre-step first checks that seed k's checkpoint and the natural stream's seed-k outputs exist, and whether they carry a manifest (they were made by a scratch cell on 2026-11-25; without a manifest their sha256 values are printed and recorded now); missing files or free space below `drive_budget.json`'s line: stop for Maor; then the D3 L4 logic with seed k's checkpoint on the six datasets (learn10, 11, 12 and inj0, 1, 2); drift check on the unchanged prefix (t <= B for the learning streams, t <= C for the test streams) against the natural seed-k outputs; `done.json` per stream and seed.
- **S2f (CPU), once per seed k:** the cross-host check on this host's seed-0 base cell; base cells `full` and `no_curvature` of the natural stream for seed k on this host; the `full` cell of the three learning streams with their calibration gates; their val-only feature tables; `run_learner` phase "fit_seed".
- **S2 (CPU), once per seed k:** the `full` and `no_curvature` cells of the three test streams with their calibration gates; feature tables of the three test streams and of the natural stream (from this host's seed-k base cell); `run_learner` phase "final", stage "S", `tgn_seed=k`; `manifest_S_<k>.json`.
- **U0 (CPU): plant the fresh realisations (re-check ruling R19).** The logic of D3.0 with these differences, each a named constant at the top of the cell: `REALISATIONS = [3, 4, 5]`; the member exclusion set starts from the members files of every earlier stream (inj0 to 2 in `eval/s45/`, the learning streams, and the stage T streams when they exist) instead of the empty set; every output goes under `eval/learner/u/` (planted files in `eval/learner/u/inj<r>/`, the manifest as `eval/learner/u/manifest_U0.json`); no capped subsets are made. Before planting, a known-answer check of the injector (ruling R29): r = 0 is planted again in memory with D3.0's own exclusion set, and its planted rows, truth and cartels must equal, as frames, the stored ones read through `load_planted` (which checks the stored files' own sha256). Frames are compared and not file bytes, because a parquet file's bytes carry library versions (ruling R36). A mismatch means the injector changed since the first test, and the cell stops for Maor. Gates as D3.0 (`planted_checks`, `split_reasons`).
- **X1 (L4), X2 (CPU), X3 (CPU): the later-stage cells, one set for stages U and T.** Constants at the top: `STAGE` ("U" or "T"), `ROOT` (`eval/learner/u` or `eval/learner/t`), `REALISATIONS`, `METHODS` (COMPARISON_A for U, COMPARISON_T for T).
  - X1: the D3 L4 logic for `REALISATIONS`; reads `ROOT/manifest_<stage>0.json`; writes its stack file to `ROOT/gpu_stack.json`; runs the pre-cutoff p_link check on the first realisation of the list (D3 L4 runs it only for r == 0); drift tolerance as D3 L4.
  - X2 (one or two realisations per session): the D3 CPU logic for the methods of `METHODS` that need a pipeline cell or a baseline pass, plus, when `no_temporal` and `text_cosine` are in `METHODS`, the matching parts of the C0 cell without its source check (C0-d makes outside calls and is not repeated); base cells and the cross-host check as above; the Drive budget counts this stage's realisations; `ROOT/inj<r>/manifest_X2.json`.
  - X3: feature tables of the stage's streams; `same_as_stored` on the first of them; the NaN-share gate against the learning tables; `run_learner` phase "final" with `stage=STAGE`; tables; `ROOT/manifest_X3.json`.
- **Write guard:** K cells write only under `eval/learner/` and the learning streams' TGN folders; S cells only under `eval/learner/seed_<k>/` and the seed-k TGN folders of the six streams; U0 and the X cells only under their `ROOT` and the TGN folders of their own realisations. The base folders are the one shared place: every cell may write under `eval/learner/base/` and `eval/learner/seed_<k>/base/`. `eval/s44/`, `eval/s45/`, `eval/c0_idea1/`, `eval/matrix/` and the stored TGN outputs are opened read-only.

- [x] `tests/test_learner_cells_dry_run.py`: runs the cells' own text with a fake Drive and a fake TGN (the pattern of `tests/test_c0_cell_dry_run.py`). K1 and U0 plant on the 9,000-work synthetic stream of `tests/test_inject_run.py` (the 60-work mini fixture cannot hold one cartel), with the cells' constants (presets, MIN_SCORED, the 300-row gate) overridable by the test. Cases:
  - a healthy run K1 to K3b end to end;
  - K3b started without `freeze.json` stops; K3f started with an unacknowledged alarm stops; K3f stops when a pinned code file changed after K3a's rehearsal, and passes after K3r has run on the same fake host; the yaml's `stage_t.status` set after K3a still lets K3f pass;
  - a tampered pre-boundary TGN score stops K3a;
  - a base cell whose component differs from the stored runs by more than their own spread stops K3a, and so does a fake Drive holding only one stored natural run;
  - S1, S2f and S2 for seed 1 run end to end after K3b; S2 stops when `manifest_K3.json` is absent and when S2f has not run; S2f on a second fake host makes its seed-0 base cell and passes the write guard;
  - U0, X1, X2, X3 with STAGE "U" run end to end after K3b; afterwards the bytes of `eval/s45/manifest_D3.0.json`, `eval/s45/gpu_stack.json`, `eval/c0_idea1/manifest_C0.json` and `eval/c0_idea1/source_check/summary.json` on the fake Drive are unchanged, `verify_manifest` of the stored D3.0 manifest still checks the same number of files as before, and no member of inj3 to 5 is a member of an earlier stream; X2 on a second fake host makes its base cells; U0 stops when one re-planted row of r = 0 differs from the stored one;
  - X3 with STAGE "T" stops when the yaml's `stage_t.status` is "withdrawn", and when it is "frozen" but `manifest_T0.json` does not match the pinned sha256.
- [x] `tests/test_eval_notebook.py`: the K, S, U and X cells exist in order, carry the write guard, name no path under `eval/s45`, `eval/s44`, `eval/c0_idea1` or `eval/matrix` in a write call, and U0 holds no `members_before = set()` line.
- [x] Runbook section 14 (order, runtimes, what each cell prints, what to read back). Commit `feat(notebook): cells of the combined learner and its later stages`.

### Task 8: final review, records

- [x] Whole laptop suite; only the failures recorded in Task 0.
- [x] A fresh Fable 5.2 reviewer reads the whole change read-only (leak boundaries of section 7.4 first); its findings are fixed test-first.
- [x] `PROGRESS.md` rows, the repo copy of the plan brought up to date, the name check, commit, push (standing permission).

  **Build record (2026-12-21, two build sessions of "Responsible session 13: Final project", laptop only, nothing on Colab).** Commits: Task 1 0824167, Task 2 698e5fc, Task 3 d25ccdb, Task 4 bd0a853, Task 5 826d303, Task 6 6e4c613, Task 7 f232680, Task 8 (review fixes and this record) 18f076e (review fixes), then this record. Whole suite: 995 passed at Task 0, 1120 passed before Task 7, 1161 passed (21:19 to 21:35) after the review fixes; 49 skipped and 0 failed every time. Time: Tasks 0 to 6 about 18:15 to 19:29, Task 7 19:43 to 20:45, Task 8 20:45 to 21:40.

  Test-first: the tests of Tasks 3, 6 and 7 passed or were runnable only after their code was drafted (the code came first); deliberate breaks on scratch copies stood in for the red step (5, 9 and 5 breaks, every one caught after the gaps they found were closed). Every review fix of Task 8 was test-first, each new test seen red.

  Departures from this text, none a design change: `dst_in_slice` is a key column of the feature table (not a feature, never handed to a fit) so the rehearsal can read its primary view without a tenth allow-list key (kept on Maor's decision of 2026-12-21, relayed by the holder session: "keep the column"); `training_frame` takes `cartels=` (ruling R15 needs cartel members); code files are hashed with line endings normalised to LF; the stage U dry run plants two fresh streams on the synthetic stream, and X1 and X3 read their realisations from U0's (or T0's) manifest; K1 and U0 keep the age band and presets as constants at the cell's top so the dry run can open them; the final tables go to `eval/learner/report_tables/` (`eval/learner/tables/` holds the feature tables); `learner_real_only` is labelled "learner row fitted on real cases only (not trained on rings)", not "trained on rings".

  Final review (Fable 5.2, read-only, 2026-12-21 20:50; report in the project's plan-review folder): REVISE, 0 Critical, 5 Important, 20 Minor, 7 test gaps; no leak found across the boundaries of section 7.4. Fixed: L1 (K3r stops after a `pipeline.py` change), L2 (stage S checks each seed-k test table against K3b's beyond the TGN columns), L3 (K3b and X3 recompute the text cosine on a fixed sample), L4 (a citing work on two days stops before its table), C1, C2 (`report.py` in every record kind's code list), C3 (the tables step, the learner's own real-case numbers on the main, unseen and without-flagged views with the citing, cited and per-paper views, the amendment list, the version warning line, stage T's label on every record), C4 to C10, B1 to B6, T1 to T3, T6, and the NaN-share gate of T4 shown able to fail. Not fixed: T4's anchor refusal inside `run_learner` and claim 3 above the floor end to end (the dry run runs the anchor's PASS path; the reviewer traced claim 3's keys), T5, T7 (L4's stop covers its case); the anchor stays optional in the final spec because the report tests run without stored anchor tables (K3b always passes it).

  A limit for the report (review L5): K1 reads every retraction-positive event of the natural stream, test period included, as an exclusion list of ring members, so a test-period label decides which works cannot be ring members of a learning stream. No fitted row and no feature reads it.

  **Amendment after K1's stop (2026-12-22).** K1 on Colab (commit 24796ef) stopped on its first learning stream, r = 10, with `ValueError: age_matched: not enough eligible older papers for the recipients`. `inject_cartel` picked a field by its donors alone and raised when the field's remaining recipient pool was smaller than n_rec. The diagnosis and a Fable second opinion are in the holder's `k0-k2-results` folder (`k1_diagnosis.md`, `k1_fable_opinion.md`). Maor approved option 1 with three additions on 2026-12-22, relayed by holder 13: "כן, עם התוספות" (yes, with the additions), to the question "לתקן עם שלוש התוספות, להריץ שוב את K1 ולעצור לפני K2?" (fix with the three additions, rerun K1 and stop before K2?). This amends Task 1's sentence "`inject.py` itself is not changed". What changed:
  - `inject_cartel` skips an age-matched field whose recipient pool, after the donors, holds fewer than n_rec papers, as it skips a field with no donor window. The threshold is exactly n_rec, where the old code raised, so every planting it completed is unchanged: pinned in `tests/test_inject_short_field.py` (GOLDEN 8ef4eb1d, an age-matched test-period planting, an in-period planting and 16 seeds of a small two-field world, taken before the change). On the real data, U0's known-answer check re-plants r = 0.
  - A short-pool error of its own when every field was skipped or the forced field is short (no longer "no window ... holds").
  - Report only, no new gate: `plant_groups(diag=...)` collects per-ring diagnostics, `ring_report`, `ring_comparison` and `skipped_summary` in `inject_run.py`. K1 prints per group the field size, the recipient pool at pick time, events per ring, the share of recipients published before the earliest donor and the cited ages against the drawn ages, and the skipped fields per batch. All of it is saved in `checks.json`. At the end, K1 lines the learning rings up against the stored test rings inj0 to inj2 (read only) in `eval/learner/ring_comparison_K1.json`. Pool at pick time, drawn ages and skipped fields cannot be computed for the stored test rings. K2 waits until Maor has seen the comparison; there is no pass mark.
  - `inject.py` and `inject_run.py` are not pinned by the freeze (section 7.4), and no freeze existed.

## 10. Colab steps (each on Maor's word, one at a time)

| Step | Runtime | What must be true at the end |
|---|---|---|
| K0 | CPU High-RAM, minutes | the suite green on the runtime; `drive_budget.json` written from measured sizes; the stored natural runs listed |
| K1 | CPU High-RAM | three learning streams planted, no stop reason, at least 300 scored planted rows per level, manifests written |
| K2 | L4 | three streams re-scored, drift on rows t <= B inside the tolerance |
| K3a | CPU High-RAM | every calibration gate PASS, the cross-host component check inside the stored runs' own spread, `mask_work_ids.parquet` written, rehearsal and control printed, timing probes printed |
| T0 | CPU High-RAM | only when stage T's addendum is built (section 12b): txt20 to 22 planted, the text gate and the age gate PASS, `manifest_T0.json` written |
| K3f | CPU High-RAM | Maor has read K3a's output; no alarm without his acknowledgement; `stage_t.status` set; the rehearsal ran on the code being frozen; every fit done (48 with three learning streams); `freeze.json` written, committed and pushed |
| K3b | CPU High-RAM | `check_freeze` PASS, anchor PASS, `same_as_stored` PASS, the NaN-share gate PASS, tables and intervals written, files copied to `results/learner_2026-12/` with sha256 checks |
| S1, per seed 1 and 2 | L4 | six streams re-scored with that seed's checkpoint, drift on the unchanged prefix inside the tolerance |
| S2f then S2, per seed 1 and 2 | CPU High-RAM | every calibration gate PASS, `freeze_seed_<k>.json` and `seed_points.csv` written |
| U: U0, X1, X2, X3 | CPU, L4, CPU, CPU | the injector's known-answer check PASS, inj3 to 5 planted disjoint from every earlier stream, re-scored, scored by the 15 methods, the frozen boosters applied, the three outcome lines of stage U written; the stored files of `eval/s45/` and `eval/c0_idea1/` untouched |
| T: X1, X2, X3 | L4, CPU, CPU | only with `stage_t.status` "frozen", or "deferred" with the stage's own freeze file: txt20 to 22 re-scored, scored by the 12 methods, the frozen boosters applied |

Before each: every outside download answers from the laptop (runbook section 12), START and END lines in the main-session outbox, the Drive consent as in the recipe of 2026-12-15 (no desktop tool needed).

Drive space (ruling R9): the plan adds 3 (K2), 12 (S1), 3 (T) and 3 (U) TGN output sets and as many `runs` folders, 21 in all. The last free-space reading is 197.4 GB at the C0 run (`run_output.txt`), about 5 GB less after it. The two reviewers who estimated the need put it between about 160 and 180 GB for the first 18 sets, from different per-stream figures (about 6 and about 11 GB per TGN output set); nobody measured it, and stage U's three sets come on top. So K0 measures the real sizes, every L4 step refuses to start below its line of `drive_budget.json`, and before the first of stages S and U Maor decides the clean-up rule (for example: after a stage's last manifest, delete its event-embedding files and keep the link scores). No cell deletes anything without that decision.

## 11. Risks

1. **The learner learns the generator.** Train and test rings come from one injector. Leave-one-level-out answers only part of it; the report says so, shows the cross-kind row, and stage T tests a ring type without the text giveaway.
2. **Our scores add nothing over the cheap features.** Burst, degree and text features may be enough to find planted rings. Then claim 2 fails; this is reported as the result.
3. **Curvature's share comes out near 0, or cannot be separated.** Expected from the 2026-12-05 tables (full - no_curvature spans 0). It is reported by the four cases of section 7.3; case 4 ("not established, not separable from the TGN projection") is a likely outcome.
4. **Few real positives in the learning period** (2,284 events before the cold filter, from a few hundred papers; xgboost had 14,025 training events). The real-case result may come out below xgboost for that reason alone; comparison D includes learner_cheap and learner_real_only so the cause can be told apart. Claim 3 may read "not enough evidence" for the same reason.
5. **Period drift.** The learner is fitted on September 2022 to March 2023 and scored on April to December 2023; cumulative counts and TGN surprise can shift. Measured by the drift diagnostic; not fixable without touching the test period.
6. **A leak.** Guarded by one builder for both sides with its source modules pinned, the causality test, the "no id, no date" tests, val-only learning tables and the input allow-list, the hash-pinned freeze with `opened.json`, and the disjoint rehearsal. The two controls cover less than their names suggest (section 7.4 step 3): a near-perfect leak in the cheap features, and the row handling under a null.
7. **No L4 on Colab.** On 2026-12-02 four tries failed before one connected. Another GPU stack works through the cell's cross-stack path (it re-scores the original first), at about 23 more minutes.
8. **Unlabelled retractions** among the negatives (about 0.3% of unlabelled slice works). Choice 3: their citations are dropped from the learning rows.
9. **The learner recognises retracted works it has already seen** (a retracted work is cited in both periods). Answered by the unseen-identities view; it may keep too few positives to lead (floor of section 7.1), and then the report says the question stays open.
10. **Real-case labels are knowledge from after the cutoff.** A reviewer measured on the repo's label file that of 1,308 Referencing/Attributions records with an original paper date inside the learning period, 99.8% were retracted after the cutoff (label file wide, not restricted to the slice). Nobody could have trained on these labels at the cutoff. This holds for every row fitted on validation labels, the stored `full` (weight calibration) and `full_learned` included; the report states it, and learner_tier2 against the stored xgboost shows how much comes from the fresher labels and the rings alone.
11. **The TGN checkpoint was picked on validation link prediction**, so validation rows are slightly better known to the TGN than test rows. Stated; read through the drift diagnostic for `s_embed`.
12. **The laptop lacks scipy and sklearn**, and xgboost until its install (section 9). K0 runs the whole suite on Colab in any case.
13. **Drive space** may run short in stages S, T or U (section 10).
14. **A dropped Colab session in K3b** (the longest step, and the kind of step that died in D4's first pass at an untimed record type). Answered by per-record reuse, the timing probes of K3a and `MAX_HOURS` set from them.
15. **A fault found after the opening.** In report code or a cell: fixed under a recorded amendment, results stay clean. In pinned code: only the flagged second freeze of section 7.4 step 6c, and every result after it carries the flag. The K3a rehearsal, the probes and the dry run of every cell exist to find such faults before the freeze.
16. **Stage T's generator may not reach its gates** (random members of one field rarely give the upper cosine deciles). Its design is an addendum with its own gate; when T0 fails, Maor chooses between mending it before the freeze, deferring it with a label, or withdrawing it (section 12b).
17. **Stage U may read "not established" for a real effect.** Its intervals are as wide as the first test's (about +-0.03 to +-0.07) and the closest comparators lie within about 0.01 to 0.03 of each other in the stored tables. The reading rule of section 12b is written for that: three outcomes side by side, and only a contradiction counts against a claim.

## 12. Choices, answered by Maor on 2026-12-15

| Choice | Maor's answer (clock time read when recorded) | Where it lives now |
|---|---|---|
| 1. What counts as success | "1", 14:27: section 7.3 as written | 7.3; `better_than` and `claim_outcome` in Task 5 |
| 2. Extra ring type | "1", 14:33: text-matched rings as a second, harder test after the first results | section 12b, stage T |
| 3. The 1,353 works our source does not label | "1", 14:34: dropped from the learning rows; main real-case test unchanged; a second real-case view without them | `mask_work_ids` in Tasks 4 and 5; comparison D |
| 4. Plan gate | "1", 14:35: three Opus reviewers at very high effort (xhigh), after the answers are folded in | section 15 |
| 5. Per-citation breakdown | "1", 14:36: add it | `block_contributions` in Task 4; `contribution_frame` in Task 6 |
| 6. More than one TGN training | "1", 14:37: seeds 1 and 2 as a stage after the first result, same frozen settings | section 12b, stage S; phase fit_seed; cells S1, S2f, S2 |
| Colab quota | 14:47: the monthly quota is there to be used; hours and units are facts, never a reason to drop or shrink a run; each run still on his word | section 13 |
| Three fresh test realisations | "כן" (yes), 15:09 | section 12b, stage U |
| A scoped re-check of the fold | "כן" (yes), 15:09 | section 15 |
| xgboost on the laptop | "1", 15:12: install it, after the vet steps and a second yes at the install | section 9 |
| The measure of the success rule | "1", 15:12: the rule stays on AUROC; the same rule on AP is a second reading fixed in advance, both reported under their own names | 7.3; section 14 |
| Real cases as a criterion | "1", 17:31, after his question "ומה עם זיהוי ציטוטים חשודים ? זה לא קריטריון ?" (and what about detecting suspicious citations, is that not a criterion?): a third, secondary claim on real retraction cases, fixed in advance; the rings stay the headline | 7.3, claim 3 |

The order of stage T (section 12b), decided by Maor on 2026-12-15 at 17:23: "לפני התוצאה הראשונה" (before the first result). His choice 2 had said the text-matched test is built after the first results; the gate found that a generator designed after the first result could be steered by it. So the generator is designed, gated, built and planted before the freeze, and the test itself still runs after the first result.

The choices as they were put to him (kept for the record):

1. **What counts as success** (the question Zeev was not asked). Recommended: section 7.3 as written (AUROC on the age-matched rings, leave-one-level-out, a paired interval that excludes 0 on at least two of the three levels, against every simple method and against the learner on cheap features). Other answers: all three levels must exclude 0 (stricter); or ask Zeev first (the build can start meanwhile, the freeze waits for his answer).
2. **The extra test on another ring type.** Recommended: a second, harder ring test built after the first results: rings whose text similarity is matched to natural citations, planted in the test period beside the frozen test (new streams, about one L4 session and one CPU session more). Reason: C0 showed text alone finds today's rings at 0.73 to 0.76, and clique rings from random fields would be even easier by text. Other answers: clique rings as the approved plan named; or no extra test now.
3. **Retracted works our source does not label** (1,353 flagged by OpenAlex). Recommended: drop their citations from the learning rows, keep the main real-case test unchanged, add a second real-case view without them. Other answers: change nothing and state the gap; a newer retraction snapshot is not offered, because it would change the test set.
4. **The three-reviewer plan gate** before the build (three Opus reviewers read this plan, each must find flaws; the approved plan names it). Recommended: yes, after choices 1 to 3 are folded in.
5. **The per-citation breakdown of the combined score** (added 2026-12-15 14:13, from Maor's question whether the model was meant to have only four parts). The submitted book says the score "decomposes into interpretable components (embedding surprise, geometric anomaly, temporal anomaly, curvature dynamics)" (section 1.4) and requires that each score be broken "into named parts so a human reviewer can see what drove the score" (requirement 7). The four-component method (`full`) gives that breakdown; this plan as written reports only the overall gain importance of the learner. Recommended: the learner also writes, for every scored test row, the contribution of each feature block from XGBoost's own per-row contributions (`pred_contribs`), one small task with its test (the block contributions and the bias sum to the row's margin). Other answer: no per-citation breakdown for the learner; the report says the breakdown exists only for the four-component method. Not checked yet: the run time of `pred_contribs` on the test rows (K3a probes it).
6. **More than one TGN training** (added 2026-12-15 about 14:25, on Maor's question; he said the subscription's usage is not a limit). The book (4.2.1) asks that the full pipeline run with several random seeds and that every number carry the spread. Five TGN checkpoints exist (seeds 0 to 4; the real-case tables of the four-component method use all five). Every stored ring result, of every method, uses seed 0 only (ledger G18, Maor 2026-11-29). Recommended: a stage of its own right after the first result, under the same frozen settings, with seeds 1 and 2 (three trainings in all); the rule for reading it is frozen with the rest. Other answers: all five seeds; or seed 0 only with the limit stated.

### Book check, 2026-12-15 about 14:20 (on Maor's question "did you check the plan properly")

The first self-review compared the plan with the brief and the approved plan, not with the submitted book. The check against the book's requirements (3.1) and evaluation chapter (4), and against the stored tables in `results/s44_s45_2026-11`, found:

| Book item | State in this plan |
|---|---|
| 4.1.2 (i) ranking over all thresholds; (ii) top 100 and top 1000 | covered: AUROC, AP, P@100, recall@n as in the stored tables; the success rule is read on AUROC and again on AP |
| 4.1.2 (iii) quality drop when curvature is removed | covered: comparison C, as a bracket (section 7.3) |
| 4.1.2 success against CurvGAD and a temporal detector without curvature | WAS MISSING: no_curvature was not in comparison A and the capped table with curvgad was not used. Fixed in 7.2 (A widened to 15 methods, A-capped added) and in `capped_learner_records` (Task 6). |
| 4.2.1 several random seeds, spread on every number | partly: rings use three planting realisations and one TGN seed (as the stored injection tables do); real cases use TGN seed 0 only (section 3, stated). Decided (choice 6): stage S adds seeds 1 and 2 with point differences; intervals stay on seed 0. |
| 4.2.1 ablation rows: no curvature, Forman only, Ollivier only, no temporal | learner rows cover no curvature and no TGN, each as a bracket. Forman-only stays as in the stored four-component ablation table (`ablation.csv` holds full, no_curvature, forman_only, no_temporal, full_learned); Ollivier-only has no stored row at all (dropped with option A; PROGRESS: "full - ollivier_only skipped, no runs found"); neither is repeated for the learner (section 4 says why Forman cannot be isolated from the counts). |
| 4.2.1 shuffled-timestamp check | not repeated: it tests the TGN, which is unchanged; the stored `shuffle.csv` stands. |
| 4.2.1 manual review of the top fifty | not in this plan (S4.6 to S4.9); which list is reviewed, the four-component one or the learner's, is to be asked then. |
| Requirement 7 and non-functional 7: named breakdown for every score | was missing for the learner; decided (choice 5): `block_contributions` |

Not checked by this pass: the test code of the build tasks was never run (nothing is built yet); the plan gate of choice 4 was the independent check (section 15).

Relation to the book, stated once: the book's own method is the four named components; it gives no formula for combining them, and its simple methods are baselines only. The combined learner widens that (Maor's decision of 2026-12-14). The four-component method stays as a row in every table (`full`, and `full_learned`, the learned weights over the four), and the book's curvature-removal test (4.1.2 iii) is comparison C.

## 12b. Stages after the first result (their reading rules are frozen with the rest, in `decide.py` and `configs/learner.yaml`)

### Stage S: TGN seeds 1 and 2 (choice 6)

- What runs: the nine learner rows (same yaml, folds and settings) are refitted on learning tables built from seed k's TGN scores (phase fit_seed, cell S2f) and score the test streams re-scored by seed k (cell S2), for k = 1 and 2. Planting is not repeated: planted files do not depend on the TGN. The leave-one-stream-out refits are not repeated.
- Comparators on seed k: `full` and `no_curvature` of seed k (computed in S2); every method that does not read the TGN (the tier-1 rules, xgboost, cola, the controls, text_cosine, and `no_temporal`, which ignores the TGN outputs) from its stored scores. `full_learned` is not repeated on further seeds (it sits below `full` on every age-matched level in the stored table); the report says so. That leaves 14 comparisons of A, 1 of B and 4 of C per seed.
- Reading rule: claims 1 and 2 are judged on seed 0 exactly as 7.3 says. For every comparison and level the report gives the point difference on seeds 1 and 2. No interval is computed on seeds 1 and 2. A claim established on seed 0 is reported as "not stable across TGN trainings" when a point difference of that claim on a further seed lies below the lower bound of seed 0's interval (`seed_stability`). The count of cells whose sign differs from seed 0, out of 19 x 3 x 2 = 114, is printed as description only (ruling R6: with close comparators a bare sign rule would fire by noise).
- Real cases: AUROC and AP of learner_full and learner_cheap per seed, with the minimum and maximum over the three seeds. Claim 3 is judged on seed 0; the point differences against its comparators that exist on seed k (xgboost, dst_age, full, no_curvature) are printed on the unseen-identities view, and `seed_stability` reads them against the lowest of seed 0's three lower bounds.
- Curvature's and the TGN's share per seed: the point differences of the four comparisons of C.

### Stage T: text-matched rings (choice 2)

- Why: C0 showed that text similarity alone finds today's rings at 0.73 to 0.76, because their members are unrelated papers. Stage T asks whether the frozen learner still finds rings when that giveaway is removed.
- Streams txt20, txt21, txt22 (r = 20, 21, 22): the natural stream plus age-matched rings planted after C, beside the frozen test (which is not touched). Same three levels, sizes, densities, windows and age matching (G24) as the age-matched groups; members disjoint from every earlier stream; id stride as section 3. A further realisation (23, then 24, 25) when a level holds fewer than 100 scored planted rows over the stage's realisations; after 25: stop for Maor.
- Fixed now, in the yaml's `stage_t` block:
  - the matching variable: the SPECTER2 cosine of the planted (citing, cited) pair;
  - the target: the decile table of that cosine over natural citations of slice works in the 365 days before each window (pre-window rows, as G24 does for ages), with equal quotas per decile, counted per level and realisation;
  - how the cosine choice lives with the age rule: a recipient is chosen among the K candidates whose publication day is nearest to the day the age rule asks for, taking the one whose mean cosine to the cartel's donors falls in the decile that is furthest below its quota;
  - how it lives with the density: edges are drawn at the preset density among the chosen members and are never rejected by their cosine;
  - what is reported: the realised decile histogram per level;
  - the gates, which read no model score: the AUROC of text_cosine alone (fixed sign) on scored planted rows against natural scored rows lies inside 0.50 +- 3 clustered standard errors (`inject_run.clustered_auroc`) on every level; the age gate of G24 and G28;
  - the group names: the rings of a stage T stream are labelled `age_matched/<level>`, like the first test's, so each level is scored by the fold that never saw it (`fold_for_group` raises on any other name);
  - the comparators (COMPARISON_T, twelve methods) and the reading rule below.
- Left to the stage's addendum, because nobody has tried them yet (re-check ruling R21): the value of K, and how donors are drawn so that the upper deciles can be reached at all. Random members of one field rarely give top-decile cosines, so donors probably have to come from one topical neighbourhood, and that choice sets the overlap share, which is the curvature feature itself.
- The addendum (generator module, its tests, cell T0) is a plan of its own and passes the same three-reviewer gate as this one.
- Order, decided by Maor (2026-12-15 17:23, section 12): the addendum is built and T0 runs before K3f. T0's gates read no model score, so the generator can still be mended before the freeze without any result having been seen. K3f then pins the generator module and `manifest_T0.json` (`stage_t.status: frozen`). When T0's gates fail and Maor chooses not to mend the generator before the freeze, the status is "withdrawn" and stage T does not run in this form. The status "deferred" stays in the code as the path back to the original order of his choice 2, should he change this decision: the generator is designed after the first result, gets its own freeze file (`eval/learner/t/freeze_t.json`, written before any model scores a stage T stream), and every stage T result carries the line "its generator was designed after the first result was known".
- Scoring: X1 (TGN seed 0), X2 with the twelve methods: the cells `full` and `no_curvature`, xgboost, the four tier-1 rules, the four controls and the text cosine. `full_learned`, cola and `no_temporal` are not scored on stage T, and the report says so.
- Learner: the frozen boosters score the new rows. Nothing is refitted. Folds as section 6.
- Reading rule: the rule of 7.3 (verdict on AUROC, AP reading beside it) against the twelve methods, plus comparisons B and C, reported as "second ring test, without the text giveaway". It does not change the verdict of claims 1 and 2 on the first test; both tests are reported whatever they show.

### Stage U: three fresh age-matched test realisations (decided by Maor, 2026-12-15 15:09)

- Why: inj0, inj1 and inj2 were read by D4 and C0 before this plan's features, comparison list and measure were chosen (section 7.4). Stage U is the same ring test on realisations nobody has read.
- Streams inj3, inj4, inj5: planted after C by the unchanged injector (`plant_groups` with `period=None`, the six groups, G21's windows, G24's ages), members disjoint from every earlier stream. This needs build work (re-check ruling R19; an earlier version of this plan said "no new code", which was wrong): the stored cells hard-code realisations 0 to 2, start from an empty exclusion set and rewrite stored manifests. Cell U0 and the X cells of Task 7 are that work, and the dry run checks that the stored files stay byte for byte.
- Scoring: every method of comparison A on the three streams (X1, X2). Comparison E is repeated as well, because the streams hold the plain groups too. The capped-subgraph comparison is not repeated.
- Gates: those of D3.0 and D3 (the planted checks and stop reasons, drift, calibration), plus the cross-host check.
- Learner: the frozen boosters score the new rows; nothing is refitted; folds as section 6.
- Reading rule, frozen now (re-check ruling R20; the earlier rule, "confirmed" only when the outcome category repeats, would have flipped on noise). For claims 1 and 2 (claim 3 has no track in this stage) the report prints three outcomes of the rule of 7.3, in this order:
  1. on the fresh realisations alone ("on realisations nobody read before the choices were made");
  2. on the six realisations pooled (the most precise interval);
  3. on the first test (the verdict fixed in 7.3, on realisations that had been read).
  The summary line is one template with the three outcomes in it; it picks none of them. Only when the first test's outcome is ESTABLISHED, a flag is added: "consistent" when no comparator of the claim is contradicted on the fresh realisations and the fresh point difference is positive in every cell (comparator and level) whose first-test lower bound was above 0; otherwise "not consistent", with the cells listed. The flag is a description. In the report's wording only a CONTRADICTED outcome, on the fresh realisations or on the six pooled, is called evidence against a claim; NOT ESTABLISHED on the fresh realisations is called "not shown again at this size".
- Power, stated before the run: a comparison on the fresh realisations rests on about as many cartels as the first test (30, 29 and 41 there; the fresh counts are printed), so its intervals are again about +-0.03 to +-0.07 wide, while the closest stored comparators lie within about 0.01 to 0.03 of each other. A real gain of that size will often read NOT ESTABLISHED on the fresh realisations alone. Such a line is reported as "not shown again at this size", never as a refutation.
- Order: after K3b; before or after stages S and T as Colab sessions allow, each on Maor's word. U0 excludes the members of every stream planted before it.

## 13. Time (measured past steps only)

| Part | Nearest measured step | Measured |
|---|---|---|
| K1 | D3.0, three realisations with capped subsets | 0.64 h |
| K2 | D3 L4, three re-scores | 1.2 h (1,371 to 1,432 s each) |
| K3a | C0 run (`run_output.txt`): the base cell took 0.49 h (hours 1.52 to 2.01) and the three injected cells with their gates 1.22 h (2.01 to 3.23) | about 1.7 h, plus feature tables, rehearsal (6 fits), control (20 fits) and probes (not measured) |
| K3f | none | not measured: 48 fits with three learning streams (9 rows x 4 folds, and 12 leave-one-stream-out); one fit at final size is timed in K3a, and K3f's limit is set from it |
| K3b | C0 run: about 20 min per comparison over the three age-matched groups, inferred from block timings (no per-comparison time was printed); section 7.2 has 20 such comparisons and 4 on plain groups; the AP intervals come from the same draws | about 8.0 h of ring intervals. Not timed and likely to add hours: the real-track paired intervals of comparison D on two views, four feature tables over about 8 million rows each, the contributions pass, the diagnostics. May need two sessions |
| Stage S, per seed | D3 L4: 1.2 h for three streams, so 2.4 h for six. C0: base cell 0.49 h, three injected cells 1.22 h, so two base cells about 1.0 h and nine injected cells about 3.7 h (C0's cells were `no_temporal`) | about 2.4 h of L4 and about 4.7 h of CPU per seed, plus 36 fits (not measured) and a seed-0 base cell (0.49 h) on a host that has none; two seeds: about 14.2 h |
| Stage T | D3.0: 0.64 h (T0). D3 L4: 1.2 h. D3 CPU r = 1 and 2: 7.16 h for two streams with every cell, so about 10.7 h for three (stage T runs fewer cells, so this one figure is on the high side). Intervals: 17 comparisons (12, 1 of B, 4 of C) at about 20 min | about 1.2 h of L4 and about 17.1 h of CPU, about 18.3 h in all; the addendum's build is not timed |
| Stage U | D3.0: 0.64 h, and about 0.2 h more for the injector's re-plant of one realisation. D3 L4: 1.2 h. D3 CPU: about 10.7 h for three streams. C0: 0.49 h and 1.22 h for the `no_temporal` cells. Intervals on the fresh realisations: 24 comparisons (the 20, and the 4 on plain groups) at about 20 min, about 8.0 h. Intervals on the six pooled: not measured; twice the rows, so about 16.0 h if the time grows with the rows | about 1.2 h of L4 and about 37.3 h of CPU, about 38.5 h in all |
| Build | the C0 build: two modules, one cell and their tests were written and reviewed in about one hour of session time | no number for this build until Task 1 is timed; it is several times larger |

Colab run time from these lines, at the measured rates (CPU High-RAM 0.26 units an hour, L4 1.94 an hour). The untimed parts above come on top.
- First result (K0 to K3b): about 11.5 hours over six steps, about 5 compute units. With stage T in the order Maor chose, T0 (0.64 h, counted under stage T) and the build and gate of its addendum also come before K3f.
- Stage S (two more seeds): about 14 hours (4.8 of L4), about 12 units.
- Stage T (text-matched rings): about 18 hours (1.2 of L4), about 7 units.
- Stage U (three fresh realisations): about 38.5 hours (1.2 of L4), about 12 units.
- All four: about 82 hours, about 36 units.
Colab hours and units are facts for the schedule, not a cost to save (Maor, 2026-12-15: the monthly quota is there to be used).

No calendar promise: waiting for an L4, approvals and fixes set the pace, as before.

## 14. Departures from the submitted book, stated (gate round 1, ruling R8)

| Book | This plan | Decided by |
|---|---|---|
| Success is judged by top-of-list quality (4.1.2, paragraph on success) | The verdict of each claim is read on AUROC; the same rule is read on AP, a top-of-list measure, as a second reading fixed in advance and printed beside the verdict; P@100 and recall at n are printed beside every number. In C0 the measure mattered: on AP the four-component method beats the two tier-1 rules with intervals that exclude 0, on AUROC it does not | Maor's choice 1 (14:27) and his answer of 15:12 |
| Success is measured on Retraction Watch labels; planted rings are the fallback of requirement 10 | Planted rings are the headline; real cases come second, under a third claim fixed in advance (section 7.3, claim 3) | the advisors' meeting of 2026-12-10 (focus on rings), Maor's decision of 2026-12-14 and his answer of 2026-12-15 17:31 |
| Success means beating CurvGAD and a temporal detector without curvature | `no_curvature` and `no_temporal` are in comparison A; CurvGAD is only in the capped table, read as description with no bar | this plan, because CurvGAD runs only on a capped subgraph (G20) |
| The method is four named components with a named breakdown | The learner adds eleven cheap features; the four-component method stays as its own row; the learner's breakdown is by block and is descriptive | Maor's decision of 2026-12-14 and choice 5 |
| A small drop without curvature means the architectural choice "has failed its own test" (4.1.2 iii) | Reported with that wording when the upper bound of curvature's share holds 0 on every level (section 7.3, case 2) | the book itself |
| Every number carries the spread over several seeds | Intervals on seed 0; point differences on seeds 1 and 2 (stage S) | Maor's choice 6 |
| Ablation rows Forman only and Ollivier only | Not repeated for the learner; Ollivier only has no stored row | option A, 2026-11-26 |

## 15. Plan gate ledger

### Round 1, 2026-12-15

Three Opus reviewers at xhigh (Maor's choice 4), blind, read-only. Reports saved word for word in `C:\Users\maor4\.claude\final-project\plan-review\` (`plan-review-r1-agent1-leakage-fairness.md`, `-agent2-code-feasibility.md`, `-agent3-process-cost-book.md`).

| Reviewer | Verdict | Findings |
|---|---|---|
| 1, leakage and fairness | PASS | 6 Important, 4 Minor |
| 2, feasibility against the code | PASS | 5 Important, 6 Minor |
| 3, process, cost, book | PASS | 6 Important, 3 Minor |

Unanimous PASS, no Critical. The controller checked four claims against the code before folding (s_curvdyn's ridge reads endpoint representations; `counting_controls` takes the first day over the whole stream; the repo has no CONTRACTS.md; `real_track_records` pairs only `full` against a frame; C0's cell times 0.49 h and 1.22 h): all correct.

Rulings (each is written into the section or task it names; task numbers are those of this text):

| Ruling | What changed | Where |
|---|---|---|
| R1 | Rehearsal and shuffled control were in sample (the three learning streams share their natural rows): halves by citing work, leave-one-level-out, per-event flags, measured band, positive control | 7.4 steps 1 to 4; Task 5 |
| R2 | The freeze pinned a commit and was written by the cell that measures: its own cell K3f, every final fit before the freeze, hashes of the decision files and boosters, `opened.json`, amendment rule | 5; 7.4 steps 5 to 7; Tasks 5 and 7; section 10 |
| R3 | `s_curvdyn` carries the TGN: its own block | 4; 5; Tasks 3 and 4 |
| R4 | Real-case result inflated by works seen in both periods and by fresher labels: unseen-identities view, row learner_tier2 | 5; 7.1; 7.2 D; Task 6; risks 9 and 10 |
| R5 | `cited_age_days` read later rows: NaN before the first day | 4; Task 3 |
| R6 | Claim readings ignored power; stage S's sign rule was noise-driven: three outcomes per claim, lower bound above 0, stage S judged against seed 0's lower bound | 7.3; Task 5; 12b |
| R7 | "One opening" was not exact: reworded to what is and is not read | 7.4 opening paragraph; Global constraints |
| R8 | Departures from the book unstated; comparators missing: `no_temporal` in A, `dst_age` in E, `full_learned` and `no_curvature` in D, a reading line for A-capped, null wording for curvature, the Ollivier line corrected | 7.1 to 7.3; section 14; Book check table |
| R9 | No Drive budget: K0 measures, steps refuse below the budget, clean-up is Maor's decision | section 10; Task 7 |
| R10 | xgboost, scipy and sklearn are absent on the laptop; the K1 dry run cannot run on the mini fixture: K0, the synthetic stream, numpy-only drift, the install question (answered 15:12) | 9; Task 7; 7.5 |
| R11 | Stage T's generator would have been designed after the first result: its fixed parts in the yaml; three-reviewer gate for its addendum; exact comparator list; measured gate band | 12b |
| R12 | Time table: 1.22 h and 0.49 h from the C0 log, K3b's untimed parts listed, units recomputed | section 13 |
| R13 | Stale lines: "open choice", the plan-file move, S cells missing from files and tests, the stop after realisation 15, the manifest pre-step of S1 | swept |
| R14 | Interfaces that did not exist as assumed: `learner_injection_record`, `learner_real_intervals`, the exact keys of `learning_checks`, stage S folder names, the cross-host component check, `build_table` raising on a silently empty feature, the definition of the 1,353 | Tasks 1, 3, 5, 6, 7 |
| R15 | Held-out-level context rows dropped; learning-window compression stated and measured; what an interval covers and the leave-one-stream-out range; the TGN checkpoint picked on validation | 6; 7.1; 7.5; Task 4; risk 11 |

Adjudicated differently from the proposal, on purpose:
- Reviewer 2 proposed keeping natural rows once in the final fits. Kept in all three streams instead: each copy carries its own stream's ring context, and the weight shares are unchanged by the copies. The cost is fit time, which K3a measures.
- Reviewer 1 proposed, as optional, three never-viewed age-matched test realisations as a confirmatory test. Put to Maor, who said yes (15:09): stage U.
- Reviewer 1 proposed an optional label variant "retraction date at or before the cutoff"; not added, because the reviewer's own measurement says it would be almost empty. The limit is stated as risk 10.
- Reviewer 3 asked for P@100 and R@1000 on real cases: added. A change of the success measure from AUROC to a top-of-list measure was put to Maor, who kept AUROC for the verdict and added the AP reading (15:12).

### Scoped re-check of the fold, 2026-12-15

One fresh Opus reviewer at xhigh (Maor, 15:09), read-only; report saved word for word as `plan-review-r1-recheck-of-fold.md`. Verdict REVISE: 1 Critical, 5 Important, 4 Minor; 22 of the 30 round-1 findings folded where they belong, 8 half folded or contradicted by another part of the fold. The learner, the streams, the folds and the step order K0 to K3b were not in question. This text is the re-fold; sections 7 to 15 and Tasks 3 to 8 were rewritten as one text rather than patched.

| Ruling | Flaw | What changed | Where |
|---|---|---|---|
| R16 | 1, Critical: the freeze pinned all of `run.py`, left the feature-source modules unpinned, and gave stages T and U no code path that could exist at the freeze | `run.py` split into a pinned `decide.py` and an unpinned `report.py`; five feature-source modules pinned by name (six since ruling R26); the pipeline components guarded by the cross-host check; three explicit paths for a change after the freeze, the flagged second freeze among them; the entry points of stages T and U built and tested before the freeze | 7.4; 8; Tasks 5 to 7 |
| R17 | 2: the final phase both fitted and never fitted; the leave-one-stream-out refits and the boosters of stage S were pinned by nothing | a phase table; the twelve refits fitted and pinned in K3f (48 fits); phase fit_seed with its own freeze file; the final phase never fits, tested | 7.4; Tasks 5 to 7; section 13 |
| R18 | 3: learner_full minus learner_no_curv still credited the TGN projection inside s_curvdyn to curvature | rows learner_no_curv_core and learner_no_tgn_core; each share reported as a bracket; four ordered wording cases, the book's null wording tied to the upper bound | 4; 5; 7.2 C; 7.3; Tasks 3 to 5 |
| R19 | 4: stage U's "no new code" was false; the stored cells hard-code realisations, start from an empty exclusion set and rewrite stored manifests | cell U0 and the stage cells X1 to X3 with their own root; the exclusion set seeded from every earlier stream; a dry-run case that checks the stored files byte for byte; Drive and time lines | Task 7; 10; 12b; 13 |
| R20 | 5: stage U's category-equality rule would have made "not confirmed" the likely headline of a real effect | three outcomes side by side, the pooled six-realisation interval, a narrow "consistent" flag read as description, the power stated before the run | 12b; `stage_u_reading` in Task 5 |
| R21 | 6: stage T's generator was still under-determined | its fixed parts written out (quota scope, how the cosine choice lives with the age rule and with the density, the gates); K and the donor rule left to a gated addendum; T0 before the freeze and three statuses; one set of stream names | 12b; 7.4 step 5; Tasks 5 to 7 |
| R22 | 7: alarms had no clearing path; rows, view and band statistic unnamed; the positive control overclaimed | `alarm_ack.json`; rows learner_full and learner_cheap on the primary view; the mean of 20 shuffles against 3 standard errors; the control's claim narrowed; the probe at final size | 7.4 steps 1 to 4; Task 5 |
| R23 | 8: the unseen-identities view was asymmetric against xgboost, varied by row, had no `row_mask` and no size rule | one mask from the positives of both earlier periods; `row_mask`; counts printed; the floor of 40 positive events | 7.1; Task 6 |
| R24 | 9: the cross-host tolerance pointed at a note without a number | the tolerance is the spread measured between the stored runs; otherwise stop for Maor; the stored runs named | Task 7 |
| R25 | 10: stale counts and lists; the test-path ban was a name check | counts recomputed (15 methods, 9 rows, 114 cells, six steps); val-only learning tables and an input allow-list | swept; 7.4; Tasks 3 and 5 |

Adjudicated differently from the proposal, on purpose:
- The reviewer offered a feature canary as an alternative to pinning the feature-source modules. Pinned by name instead: rebuilding a table for a canary costs a whole tier-1 pass, and the slow pass is timed in K3a, so a speed-up is made before the freeze.
- The reviewer proposed writing stage T's whole procedure into the yaml now. Its principles are fixed now; K and the donor rule go to the addendum, which is gated and, in the proposed order, built and run before the freeze. Fixing two untried values here would have frozen a generator nobody had seen pass its own gates.
- The reviewer proposed only learner_no_curv_core. learner_no_tgn_core was added as well, so both shares are read the same way.

### Re-check of the re-fold, 2026-12-15

One fresh Opus reviewer at xhigh (Maor: "כן, לשלוח בודק"), read-only, sent at 16:01; report saved word for word as `plan-review-r1-recheck-of-refold.md`. Verdict PASS: 2 Important, 7 Minor. It traced the 10 flaws of the first re-check and the 8 half-folded round-1 items to the text: all folded, one of them half (comparison D, fixed below). Against its own verdict it wrote that the two Important flaws are silent-failure classes, and that a stricter reader could want a short re-check after they are folded.

| Ruling | Flaw | What changed | Where |
|---|---|---|---|
| R26 | 1, Important: nothing tied the learning tables or the rehearsal to the code the freeze pins, so a fix between K3a and K3f could leave old tables behind the freeze | a code record beside every feature table; `fit_inputs` and the final phase check it; K3f refuses code the rehearsal did not run; `pipeline.py` added to the pin (a helper that `controls.py` imports) | 7.4; Tasks 3, 5, 6, 7 |
| R27 | 2, Important: record reuse ignored the code, so a fix after the opening would not reach the records it fixes | `code_sha` in every record's settings | 7.4 step 6a; Task 6 |
| R28 | 5: "not post hoc" for further seeds rested on tables nobody compared | seed-k tables may differ from seed 0's only in s_embed and s_curvdyn, checked before fitting and before scoring | 7.4 step 8; Task 5 |
| R29 | 8: stage U's injector was unpinned | U0 plants r = 0 again and compares with the stored checksum | Task 7 |
| R30 | 3, 4, 6, 7: the mask could not be built from the allow-list; three learning streams were assumed everywhere; the write guards refused base cells; stage T's group names and freeze file were loose | `mask_work_ids.parquet` made once and pinned; roles and counts by rule (36 fits and 4 per learning stream) and a three-stream fixture; base folders writable by every cell; group names fixed, `fold_for_group` raises on others, `write_stage_t_freeze` | 7.4; 12b; Tasks 5, 7 |
| R31 | 9: comparison D's model frames; the missing pair learner_tier2 against xgboost; stage U's time without comparison E; T0 before K3f; the anchor-check sentence; loose ends of the pin | fixed where they stand; stage U is about 38.5 h, all four stages about 82 h and about 36 units | 7.2; 7.4; 13; Tasks 5, 6 |

Adjudicated differently from the proposal, on purpose:
- The reviewer offered a dated acknowledgement by Maor as a second way past "the code differs from what the rehearsal ran". Not taken: the rehearsal is rerun instead; it is 26 small fits.
- Library versions stay a record with a warning line, not a gate: a Colab image update weeks later would otherwise block stage U for a reason unrelated to the plan.
- The reviewer noted from memory, unverified, that xgboost may require scipy. No text depends on it: the vet step reports what the install pulls in, and Task 0 measures the failure list after it.

Added after this round, on Maor's question and answer (2026-12-15 17:31): claim 3 on real cases (section 7.3). No reviewer has read it. It adds no run and no new interval: it reads comparison D's intervals on the unseen-identities view through `claim_outcome`. Checked in the code before writing it: `report_s43._bootstrap` returns one interval per clustering ("src", "dst", "batch") for each metric.

Maor then chose one more short re-check before approving ("קודם עוד בדיקה קצרה"), below.

### Short re-check of the last fold and of claim 3, 2026-12-15

One fresh Opus reviewer at xhigh, read-only, sent at 17:32, scoped to rulings R26 to R31 and to claim 3; report saved word for word as `plan-review-r1-recheck-of-last-fold.md`. Verdict PASS: 1 Important, 7 Minor. It found the 9 flaws of the previous report folded, and no sequence in which old tables sit silently behind the freeze (pipeline run folders are bound to their commit). Folded at 17:46, all as proposed, nothing adjudicated differently.

| Ruling | Flaw | What changed | Where |
|---|---|---|---|
| R32 | 2, Important: claim 3's floor counted events only, and the real-case bootstrap has no cluster floor of its own, so the claim could be established on two or three papers | the floor is 40 positive events and 5 positive clusters under each clustering; the counts are printed | 7.1; 7.3; Tasks 5, 6 |
| R33 | 1: K3f's refusal fired on the planned order (the stage T status is set after K3a), and its remedy ran into the commit-bound run folders | the rehearsal record leaves the `stage_t` block out; cell K3r re-enters without a pipeline cell | 7.4; Tasks 5, 7 |
| R34 | 3, 4, 8: the main view's role below the floor; the batch clustering silently equal to the citing-paper one without a batch map; claim 3 undefined in the later stages | below the floor no real-case view leads; the batch map is a required input; stages T and U read claims 1 and 2 only, stage S reads claim 3's points on the unseen-identities view | 7.1; 7.3; 12b; Tasks 5, 6, 7 |
| R35 | 5, 6: `code_sha` missed `run_s44.py` and the boosters and worked on whole files; the code-record check was written only for stage "first" | one records module per kind of record, each with its own file list; boosters, tables and the active freeze file named in every record; post hoc records in their own folder; the checks of step 1 in every final phase | 7.4; 8; Task 6 |
| R36 | 7: U0's known-answer check compared parquet bytes, which carry library versions | frames compared through `load_planted` | Task 7 |

Approved by Maor on 2026-12-15 at 17:48 ("מאשר את התוכנית"). Later, before the first of stages S and U: the Drive clean-up rule.

## 16. Not in scope

TGN retraining; a new data pull; any change to the test set; cold rows inside the learner; group-level scores (research rank 2) and venue or retraction-history features (rank 3), which are the natural next ideas if the per-citation learner stalls; the second field (approved as a late optional stage, unchanged).
