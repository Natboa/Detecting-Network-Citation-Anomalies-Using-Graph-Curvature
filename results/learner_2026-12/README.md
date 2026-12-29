# Combined learner: the freeze and the first result

## The freeze

`freeze.json` was written by the notebook cell K3f (`notebooks/50_eval.ipynb`) on 2026-12-23 at 13:42 UTC, from commit 11e36750dbe9f0ebc6d4638c75db6edfa2312430. It locks the combined learner before any test row is scored: the sha256 of the ten pinned files, of the 48 fitted boosters, of the three learning tables and of the list of masked works, with the library versions and the thread count. It was committed (996dc35) before the test period was opened.

After the freeze, code that is not pinned can still change under a dated entry in `eval/learner/freeze_amendments.json` on Drive. One such change stands: commit 628b101 (the rule that leaves retraction notices out of the real-case readings takes its filler words off as whole words).

The sha256 of `freeze.json` is 3383d116093348a1b17e27834a7b5a86faff52320cbf62e5b678b6df97304666, equal to the file on Drive.

## The first result (cell K3b)

`first_result/` holds the output of the one K3b run at 996dc35. The test period was opened on 2026-12-24 at 08:51:14 UTC (`opened.json`) and the run ended at 18:19:25 UTC. The files are byte copies of the ones on Drive: ten of the eleven match the run's `manifest_K3.json`; `same_as_stored_inj0.json` is written before the run and is not listed there.

- `summary.json`: the claims, their intervals, the shares, the matched reading and the diagnostics. Its `lines` are the wording fixed by the code.
- `tables.md` and the five CSV files: every method per ring group, the paired intervals, the capped subgraph and the real cases.
- `anchor.json`: the check that the stored tables of `results/s44_s45_2026-11` come out the same.
- `spec_K3b.json`, `opened.json`, `same_as_stored_inj0.json`: the inputs of the run, the opening time and the check of the feature table.

The three claims and their rules were fixed before the run. The verdict is read on AUROC; the same rule on AP is printed beside it, and neither is picked when they differ.

| Claim | AUROC | AP |
|---|---|---|
| 1. The combined learner is first on the age-matched planted rings, against 15 methods | established | not established |
| 2. The model's scores add to the cheap features | established | not established |
| 3. The combined learner is better than the five stored methods on real retraction cases | not established (xgboost) | not established |

AUROC on the age-matched rings, mean of three planted sets:

| Method | blatant | moderate | subtle |
|---|---|---|---|
| combined learner | 0.914 | 0.868 | 0.857 |
| the same learner without the model's scores | 0.837 | 0.830 | 0.836 |
| best stored method of that level | 0.789 | 0.808 | 0.831 |

Real cases, on identities the learner never saw (1,308 labelled citations): 0.707 for the combined learner, 0.691 for xgboost; the interval of the difference holds 0.

What these numbers do not say:

- The combined learner was trained on other planted rings; the stored methods were not. The fair neighbour is the same learner without the model's scores.
- AP is small on every level (0.086, 0.019 and 0.001), so the top of the list still holds mostly ordinary citations.
- Curvature's own share is not established: its interval is above 0 on the blatant rings only. The temporal model's own share is not established either, and on the matched reading that score adds no measurable signal.
- Everything here rests on one training of the temporal model (seed 0) and on planted sets that earlier tables had already read. Stage S (seeds 1 and 2) and stage U (three new planted sets) test exactly these two points.

## Stage S: two more trainings of the temporal model (seeds 1 and 2)

The first result rests on one training of the temporal model (TGN seed 0). Stage S repeats the learner on TGN seeds 1 and 2 at the same commit (996dc35), with the same planted rings and the same real cases, and asks whether the two established claims survive.

### The rule, fixed before the runs

`decide.seed_stability` (plan section 12b): a claim established on seed 0 is "not stable across TGN trainings" when a point difference on a further seed lies below the lower bound of seed 0's interval for that cell, else "stable". A claim that was not established on seed 0 is "not applicable". The count of cells whose sign differs from seed 0 is description only. A further seed gives points, not intervals.

### The reading

| | seed 1 | seed 2 |
|---|---|---|
| Claim 1: first on the age-matched planted rings, AUROC (42 cells) | stable | stable |
| Claim 2: the model's scores add to the cheap features, AUROC (3 cells) | stable | stable |
| Claim 3: better than the stored methods on real cases | not applicable | not applicable |

No point fell below seed 0's lower bound and no sign changed, on either seed. The two established claims do not depend on one training of the temporal model, by this rule.

Points, seed 0 / seed 1 / seed 2:

| | blatant | moderate | subtle |
|---|---|---|---|
| combined learner, AUROC | 0.914 / 0.909 / 0.915 | 0.868 / 0.866 / 0.864 | 0.857 / 0.856 / 0.856 |
| the same learner without the model's scores, AUROC | 0.837 / 0.838 / 0.837 | 0.830 / 0.831 / 0.830 | 0.836 / 0.836 / 0.836 |
| combined learner, AP | 0.086 / 0.093 / 0.085 | 0.019 / 0.020 / 0.020 | 0.001 / 0.001 / 0.001 |

Real cases, on identities the learner never saw: combined learner 0.707 / 0.711 / 0.706; xgboost 0.691 on every seed (it reads no output of the temporal model); difference +0.016 / +0.020 / +0.015 (points, no interval).

### What these numbers do not say

- "Stable" means that no point difference fell below seed 0's lower bound. It is no new interval and no new test data: the same planted rings and the same real cases on all three seeds.
- It is a mild test for the learner. Only the outputs of the temporal model change with the seed, and that block adds almost nothing to the combined learner (against the learner without it: +0.002, +0.004, -0.009 on seed 1; +0.008, +0.002, -0.008 on seed 2). A similar reading is no surprise.
- `full_learned` has no run on seeds 1 and 2, so 14 of the 15 stored methods are compared.
- AP is not part of the rule. On the subtle level the combined learner does not lead on AP on any seed (seed 2: the stored `full` 0.0062, `no_curvature` 0.0050, text cosine 0.0032, against 0.0013).
- Curvature's share is a bracket. Its upper end, against the learner without any curvature feature: +0.032, +0.014, +0.014 on seed 1; +0.040, +0.005, +0.010 on seed 2. Its lower end, against the learner that keeps the mixed feature `s_curvdyn`: +0.026, +0.009, +0.008 on seed 1; +0.026, +0.008, +0.000 on seed 2. Points only. Curvature's own share is still not shown.

### Files

`stage_s/seed_1/` and `stage_s/seed_2/` hold, for each seed, byte copies of the files on Drive: `summary.json` (the reading and its fixed wording), `seed_points.csv` (every point), `gates_S2.json` (the six calibration gates, all PASS), `cross_host_<key>.json` (the check that this host reproduces the stored runs, PASS, every difference 0.0) and `manifest_S_<k>.json`. The sha256 of `summary.json`, `seed_points.csv` and `gates_S2.json` equal the manifest's; all 12 files the manifest lists were checked on Drive. `spec_S2.json` is listed in the manifest but has no byte copy here.

### How the runs went

Times are local (UTC+2). Hosts are named by their key only. Nobody saw a stage S number before each seed's reading had ended.

- The steps per seed: S1 (the six TGN sets on an L4), S2f (36 boosters on the learning streams, `freeze_seed_<k>.json`), S2 (the model cells of the three test realisations, six gates, the cross-host check, the four feature tables, then the reading).
- The base cells that S2 compares against were made by a side cell (`cells/s2_base_side_cell.py`) in S2's own session, on that session's host. This was decided on 25/12, before any number of an extra seed was seen, because the host of S2f could not be had again.
- Seed 1: S2 ran its model cells, gates and cross-host check on host 2c4b21ef from 25/12 about 10:46. The runtime was lost in the reading part between 12:13 and 14:46, with no error file; cause not known. The reading part ran again alone, from the saved `spec_S2.json`, in a fresh runtime (host 3ebc9c47), 15:23 to 17:19, with `cells/s2_finish_cell.py`. `opened.json` therefore holds two "S1" entries (25/12 10:13:00 and 13:27:52 UTC); the manifest's `reading_part` says it too.
- Seed 2: S2 took three runtimes.
  1. Host fe233e40, 27/12 from about 04:19: stopped at 05:48 on "Bad CRC-32 for file z_dst.npy" while reading the TGN set of the third realisation. The file was checked afterwards and is intact (sha256 and every member's CRC). Cause not known.
  2. Host 0b9ba271, from 08:53: the base cells, the six model cells and the six gates finished (`gates_S2.json` at 10:24, all PASS; cross-host check PASS). Then the runtime was gone, with no error file. Cause not known.
  3. Host 5992219f, 12:30 to 14:26: `cells/s2_continue_cell.py` rebuilt the four feature tables from the runs of 0b9ba271 with cell 62's own lines, then wrote `spec_S2.json` and ran the reading. No model cell ran and no TGN set was read. The first rebuilt table equals the one an earlier runtime had stored (7,959,092 rows, 0 differing columns). The manifest's `reading_part` says it.
- Memory: the printed peaks of S2's base cells for seed 2 were 34.2 and 34.1 GB (K3a's peak was 35.8 GB), on a machine with 47 GiB, which is 51 GB; 25.3 GB at most in seed 2's third runtime, 9 to 13 GB in the reading part.

### Cells that ran outside the notebook

These cells ran after the notebook's setup cells (1 to 5, 24, 42) at 996dc35. They are kept here so that the record holds what really ran.

| File | sha256 | Ran as |
|---|---|---|
| `cells/s2_base_side_cell.py` | 2603d52f277d2e44f457d65337afcf8a7e943b5464686ad5df78e23f704b874d as stored; d3fcdbf73efbb03298d0f202e1d04d8fc68139d9b8098842e30429973de280c2 with call value 2 | `_s2_base_side_cell(1)` for seed 1 (the file as stored); the same text with `_s2_base_side_cell(2)` for seed 2 (in its first two S2 runtimes): the base cells of S2 on that session's host, before cell 62 |
| `cells/s2_finish_cell.py` | 2d1e50bbec72e10dfa21decee793dbfba2f7541f2da44d855aff43b979c59bb9 | `_s2_finish(1, "2c4b21ef")`: seed 1's reading part in a second runtime |
| `cells/s2_continue_cell.py` | b040d32ee9998e29c2bd58ba03454b605b53dbd22c5a85afb45c855bcc46be8d | `_s2_continue(2, "0b9ba271")`: seed 2's tables and reading in a third runtime |

## Stage U: three fresh planted sets (inj3, inj4, inj5)

The first result was read on planted sets (inj0, inj1, inj2) that earlier tables had already read. Stage U plants three new age-matched sets that nobody had read, scores them with the 15 stored methods, applies the frozen boosters of TGN seed 0 without any refit, and reads claims 1 and 2 again at the same commit (996dc35). Claim 3 has no track here: stage U has no real cases.

### The rule, fixed before the runs

The rule is part of the freeze: `configs/learner.yaml` (block `stage_u`, sha256 b3a0f598f21e75b9af42db5a1b02179711f85189eb4e78f69982cdec1794d3c8) and `decide.stage_u_reading` in `src/citecurv/eval/learner/decide.py` (sha256 821e07005d96acd92a2ed87ad6db9a95fae8b40d358d8d0b5b5a757c39e5125b), both equal to their entries in `freeze.json`.

- Claims 1 and 2 only. Three outcomes are printed side by side: the fresh realisations alone, the six realisations pooled (inj0 to inj5), and the first test. The summary template picks none of them.
- Only when the first test's outcome is "established" is a flag added: "consistent" when no comparator is contradicted on the fresh realisations and the fresh point is positive in every cell whose first-test lower bound was above 0; otherwise "not consistent", with the cells that break it.
- Only a "contradicted" outcome on the fresh or pooled realisations counts as evidence against a claim. "Not established" on the fresh realisations reads "not shown again at this size".
- Power, stated before the run: a comparison on the fresh realisations rests on about as many cartels as the first test, so its intervals are about ±0.03 to ±0.07 wide, while the closest stored comparators lie within about 0.01 to 0.03 of each other. A real gain of that size will often read "not established" on the fresh realisations alone; that is reported as "not shown again at this size", never as a refutation.

### The reading

The verdict is read on AUROC, as in the first result. `x3/records/summary.json` holds it; its `lines` are the wording fixed by the code.

| | fresh (inj3 to inj5) | six pooled (inj0 to inj5) | first test (inj0 to inj2) | consistent |
|---|---|---|---|---|
| Claim 1: first on the age-matched planted rings, against 15 methods, AUROC | not established (no_curvature, tier1_rank_avg) | established | established | not consistent: tier1_rank_avg on the subtle level, fresh point not positive |
| Claim 2: the model's scores add to the cheap features, AUROC | not established (learner_cheap) | established | established | consistent |

By the rule, both claims are "not shown again at this size" on the fresh realisations. No comparator is contradicted, on the fresh realisations or on the six pooled, so nothing in stage U is evidence against either claim. The six pooled realisations include the first test's three, which had been read before the features and the comparison list were chosen, so the pooled outcome is no independent confirmation.

The code's own lines:

> claim_1: fresh realisations NOT ESTABLISHED, six pooled ESTABLISHED, first test ESTABLISHED; not consistent ([{'comparator': 'tier1_rank_avg', 'level': 'subtle', 'reason': 'fresh point not positive'}])
>
> claim_2: fresh realisations NOT ESTABLISHED, six pooled ESTABLISHED, first test ESTABLISHED; consistent

Where the difference holds, on the fresh realisations:

- Blatant rings: the combined learner is first, and the lower bound of its difference is above 0 against every one of the 15 methods, as on the first test.
- Moderate rings: first by the point; against no_curvature and tier1_rank_avg the interval holds 0.
- Subtle rings: third by the point, after no_curvature (0.834) and tier1_rank_avg (0.822).

Points, AUROC on the age-matched rings, mean over the realisations, fresh / six pooled / first test:

| | blatant | moderate | subtle |
|---|---|---|---|
| combined learner | 0.884 / 0.899 / 0.914 | 0.854 / 0.861 / 0.868 | 0.817 / 0.837 / 0.857 |
| the same learner without the model's scores | 0.809 / 0.823 / 0.837 | 0.840 / 0.835 / 0.830 | 0.802 / 0.818 / 0.836 |
| best stored method of that level | 0.763 tier1_venue_gini / 0.769 no_curvature / 0.789 no_curvature | 0.840 no_curvature / 0.824 no_curvature / 0.808 no_curvature | 0.834 no_curvature / 0.825 no_curvature / 0.831 full |

The stage U main table holds the learner rows only, so a stored method's value is the combined learner's minus the difference in its interval record; the pooled value of the combined learner is the mean of its six realisations.

The differences that decide it (combined learner minus the comparator, 95 % interval):

| | blatant | moderate | subtle |
|---|---|---|---|
| no_curvature, fresh | +0.136 (0.096 to 0.176) | +0.014 (-0.018 to 0.044) | -0.017 (-0.063 to 0.023) |
| no_curvature, pooled | +0.130 (0.104 to 0.158) | +0.037 (0.007 to 0.064) | +0.012 (-0.025 to 0.045) |
| tier1_rank_avg, fresh | +0.251 (0.207 to 0.291) | +0.046 (-0.006 to 0.087) | -0.005 (-0.045 to 0.040) |
| tier1_rank_avg, pooled | +0.266 (0.236 to 0.292) | +0.071 (0.040 to 0.100) | +0.016 (-0.012 to 0.049) |
| learner_cheap, fresh (claim 2) | +0.076 (0.060 to 0.091) | +0.013 (-0.004 to 0.033) | +0.016 (-0.005 to 0.037) |
| learner_cheap, pooled (claim 2) | +0.076 (0.066 to 0.086) | +0.026 (0.014 to 0.038) | +0.019 (0.004 to 0.038) |

AP beside AUROC: the same rule on AP gives, on the fresh realisations, claim 1 not established (full, no_curvature, text_cosine) and claim 2 established; the summary's line says "the two readings differ and neither is picked". On the six pooled realisations the run prints no AP reading; the same rule applied to the pooled AP intervals in the records gives not established for both claims (claim 1: full, no_curvature, full_learned, text_cosine; claim 2: learner_cheap). Neither metric is picked over the other.

The matched reading (each planted row against natural rows of the same cited age and text cosine; it describes the covered planted rows only), as the summary's lines give it:

- Fresh: claim 1 NOT ESTABLISHED (not established against no_curvature, tier1_venue_gini, tier1_rank_avg); claim 2 NOT ESTABLISHED (learner_cheap). Covered share 0.863 (1,113 of 1,289), 0.834 (287 of 344), 0.899 (134 of 149).
- Pooled: claim 1 NOT ESTABLISHED (tier1_venue_gini); claim 2 ESTABLISHED. Covered share 0.863 (2,370 of 2,746), 0.828 (617 of 745), 0.875 (246 of 281).
- Flags: claim 1 not consistent (no_curvature on the subtle level, fresh point not positive); claim 2 consistent. No comparator is contradicted.
- A method that leans on cited age may be under-rated here by about 0.01 (a placebo with an age term read -0.005 to -0.007 on the first test's rows); text_cosine and dst_age read 0.5 by construction.

### What these numbers do not say

- The boosters were fitted once, on other planted rings, and frozen before any test row was scored; stage U changes the test rings, not the learner. The compared methods were not fitted on rings. The fair neighbour is still the same learner without the model's scores.
- The age match is looser on one set. In inj5's age-matched blatant level, the cited age alone (`dst_age`) separates planted from natural citations with AUROC 0.646 on the primary view, outside the band [0.40, 0.60] the planting check asks for; its interval [0.581, 0.711] overlaps the band, so the check noted it and did not stop (`u0/inj5_checks.json`, check G28). The blatant reading does not rest on inj5: on each fresh set alone the combined learner's smallest difference to the 15 methods on blatant is positive (+0.072 on inj3, +0.080 on inj4, +0.137 on inj5, points), and claim 2's difference on blatant is +0.092, +0.066 and +0.069.
- One cartel on the age-matched levels plants nothing: inj5's age-matched subtle level has one cartel with 0 events (check G27, noted). So the fresh subtle level holds 59 cartels with events, not 60. On the plain levels, inj4 and inj5 each have one such cartel on plain/subtle.
- The intervals on the fresh realisations rest on 30, 29 and 46 cartels with scored rows (blatant, moderate, subtle; 0, 1 and 14 left out). They are wide (see the power line above), so "not established" there is no evidence against a claim, and this stage cannot tell "no gain on subtle rings" from "a gain too small to see".
- AP is small on every level (0.047, 0.010 and 0.002 on the fresh realisations; 0.086, 0.019 and 0.001 on the first test), so the top of the list still holds mostly ordinary citations.
- Curvature's own share is not established, as in the first test. Its upper end (against the learner without any curvature feature) is +0.040 (0.029 to 0.050), +0.004 (-0.012 to 0.019), +0.010 (-0.007 to 0.028) on the fresh realisations; its lower end (against the learner that keeps the mixed feature `s_curvdyn`) is +0.033 (0.025 to 0.042), +0.007 (-0.009 to 0.023), +0.006 (-0.007 to 0.021). Both ends are above 0 on the blatant level only; the rule needs two levels. Pooled the same holds: upper +0.037 (0.030 to 0.045), +0.008 (-0.004 to 0.020), +0.008 (-0.004 to 0.023); lower +0.029 (0.022 to 0.036), +0.010 (-0.002 to 0.022), +0.010 (-0.002 to 0.025).
- The temporal model's own share is not established either, on the fresh realisations and on the matched reading.
- Everything here rests on TGN seed 0 only.

### Files

`stage_u/` holds byte copies of the files on Drive:

- `u0/`: `manifest_U0.json` (34 files, every sha256 checked on Drive), `known_answer_r0.json` (the injector, run again for r = 0, gives back the stored inj0: planted rows, truth and cartels all equal), `inj3_checks.json`, `inj4_checks.json`, `inj5_checks.json` (no stop reason in any; the notes above), and the heartbeat file of the session.
- `x1/`: `gpu_stack.json` and the three `TGN_full_seed0_inj<r>_done.json`, and the heartbeat file.
- `x2/`: per realisation `inj<r>/gates_X2.json`, `inj<r>/manifest_X2.json` and `inj<r>/scores/frames.json`; `cross_host_6a4ddb43.json`, `cross_host_7ba6dfd8.json`, `cross_host_7c001b82.json` (each PASS); the heartbeat and watch files of the three sessions.
- `x3/`: `records/` (`summary.json` and the 200 records the reading wrote: 54 learner records, 72 fresh and 72 pooled interval records, the two matched readings), `report_tables/` (`injection_main.csv`, `injection_delta.csv`, `tables.md`), `spec_X3.json`, `same_as_stored_inj3.json` (PASS), `manifest_X3.json`, `opened.json`, and the heartbeat and watch files of the two runtimes.
- `cells/`: the cells that ran (next sections) and their offline tests in `cells/tests/`, with the printed outputs in `cells/tests/outputs/`.

Of the files in `x2/` and `x3/`, 205 equal their sha256 in `manifest_X3.json` (every record, report table and `spec_X3.json`) and 6 equal theirs in the realisation's `manifest_X2.json` (the gates and the frames); the manifests, `same_as_stored_inj3.json`, `opened.json`, the cross-host, heartbeat and watch files are listed in neither. All 211 files `manifest_X3.json` lists were checked on Drive before the copy, the six feature-table files under `u/tables/` among them (`inj<r>.parquet`, about 478 MB each, and their code records); the feature tables, the runs folders and the TGN sets have no byte copy here. The values labelled "GB" in the heartbeat and watch files are GiB (kB / 1,048,576), except "phase peak", which is the notebook's own peak log in GB (kB / 1e6).

Planted counts per level, from the three checks files (planted citations / scored in the test period / cartels):

| | inj3 | inj4 | inj5 |
|---|---|---|---|
| age-matched blatant | 725 / 571 / 10 | 499 / 360 / 10 | 470 / 358 / 10 |
| age-matched moderate | 173 / 109 / 10 | 212 / 109 / 10 | 212 / 126 / 10 |
| age-matched subtle | 139 / 46 / 20 | 142 / 58 / 20 | 114 / 45 / 20 |
| plain blatant | 955 / 497 / 10 | 1090 / 566 / 10 | 1082 / 581 / 10 |
| plain moderate | 257 / 40 / 10 | 349 / 68 / 10 | 249 / 49 / 10 |
| plain subtle | 344 / 14 / 50 | 296 / 9 / 50 | 285 / 13 / 50 |

### How the runs went

Times are local (UTC+2). Hosts are named by their key only. Nobody saw a stage U number before `manifest_X3.json` had been written.

- U0 (plant inj3 to inj5, CPU), 27/12 from 15:53: `manifest_U0.json` at 16:48. The known-answer check passed; no stop reason.
- X1 (re-score the three sets with TGN seed 0, L4), 27/12 from 17:08: done files at 17:55, 18:16 and 18:37. Colab gave python 3.13.18 (torch 2.14.1+cu130, CUDA 13.0), not the stored stack; the natural stream re-scored on it differs by 0.0 from the stored scores, so every tolerance was set to 1e-12, and the unchanged prefix of inj3 differs by 0.0 (`p_link` check PASS).
- X2 (the 15 methods on each set, CPU), one realisation per session, each on a new host: inj3 on host 6a4ddb43, 27/12 18:50 to 21:48; inj4 on host 7ba6dfd8, 22:20 to 01:31; inj5 on host 7c001b82, 28/12 01:54 to 04:48. In each: the four calibration gates and the TGN drift gate PASS, the cross-host check PASS, CoLA ran at full size. No runtime was lost.
- X3 (the frozen boosters on the fresh sets, and the reading, CPU High-RAM) took two runtimes.
  1. 28/12 from about 05:12, on a runtime that printed no host key: the three feature tables were written by 06:00; `same_as_stored` on inj3 PASS; `spec_X3.json` at 06:00; the test period was opened for stage U at 04:01:45 UTC (`opened.json`). The cell reached its planned 20-hour limit at about 01:12 on 29/12 with 172 of the 200 records written and no error file; its last watch line (23:12:15 UTC) shows the kernel alive and oom_kill 0.
  2. Host 37566121, 29/12 from 01:42: `cells/x3_finish_cell.py` ran the reading part again from `spec_X3.json` as stored. It reused the 172 records already on Drive (settings, code and inputs unchanged), wrote the other 28 and `summary.json`, and wrote `manifest_X3.json` at 04:35:48 UTC (06:35 local). `opened.json` therefore holds two "U" entries (28/12 04:01:45 and 23:46:14 UTC); the manifest's `reading_part` says it too.
- Memory, X2: the kernel's resident memory peaked in the phase `inj<r>_coupling` at 45.1, 45.0 and 45.1 GB (inj3, inj4, inj5) by the notebook's own peak log. The CoLA child ran beside the kernel with at least 14.1 GiB still free and reached 16 to 22 GiB itself; the lowest free memory, 5.2 to 5.6 GiB, came before CoLA, in the coupling phase. The machine has 47 GiB, which is 51 GB.
- Memory, X3: the peak was 29.9 GB in the first runtime (phase `inputs`, the notebook's peak log) and 28.5 GB in the second; the lowest free memory in the watch files was 8.5 and 10.1 GiB. The kernel was never killed for memory: oom_kill 0 in every line of every watch file of stage U.

### Cells that ran outside the notebook

These cells ran after the notebook's setup cells (1 to 5, 24, 42) at 996dc35. The heartbeat cell takes the step's name in its call line, so its sha256 depends on that line.

| File | sha256 | Ran as |
|---|---|---|
| `cells/u_heartbeat_cell_v1.py` | 77516bcf06d14d247dae1016df109c4845887640d68ba74314c44ab3dfcc529e with call line "U0"; 5fd3c3db8fb98842d6b5525becd2a5624d798c77f5ee868552df1f08a4fa64bb with "X1"; ea312fe0f68f72b084b19eeb2278adfcf0cdebd0dfe7ee114c182c1ce9a5f777 as stored ("X2") | before U0 and X1: a heartbeat line every 2 minutes to `u/heartbeat_<step>_<UTC>.txt` (time, phase, memory, free disk, the number of files in `u/records/`) |
| `cells/u_heartbeat_cell.py` (v2) | b08ae35278170126167e9b906f0b4b164a27b424470754108e3feb80908f5a1c as stored ("X2"); 344c8a7985c67849f3de60d2f4fa51d2a9eca58d94275b904cfa2845538abc03 with "X3" | before each X2 session and in both X3 runtimes: v1's heartbeat, plus a watcher process writing every 60 s to `u/watch_<step>_<UTC>.txt` (whether the kernel lives, free memory, the largest other process, oom_kill, the Drive mount). In X2 it also sets cell 68's `orig` (seed 0's natural TGN set, about 11 GB) to None just before CoLA's child starts, because cell 68 frees it only after the realisation loop and the child's memory budget would otherwise have been too small |
| `cells/x3_watch_tail.py` | 9af30b9a64cee7cfe7bb8d35ea4c0c11cba647baa5b13d662d606ec84435c44d | in X3's second runtime, before the finish cell: read the watch files of the first runtime; "WATCH TAIL CLEAN" (1,201 X3 watch lines, 0 bad, largest gap 1.0 min, last line 23:12:15 UTC) |
| `cells/x3_records_parse_check.py` | 66b8f06630e14d7486fe465306e6253804a16ace01f493de7dcedc985baedfdf | next: every file under `u/records/` parses as JSON, printing no content; 172 of 172, `summary.json` absent, "PARSE CHECK PASS" |
| `cells/x3_finish_cell.py` | c39cc15d15b98be235f205ee45f05395b6f18f3baf430c1711804b9a8da8efc5 | `_x3_finish()`: X3's reading part in the second runtime, from `spec_X3.json` as stored (above) |
| `cells/x3_copy_cell.py` | 71827b932884a9a631907bad10f682b4c538a0c66220f3ff858ca261f149e789 | on a separate scratch runtime after `manifest_X3.json`: checked on Drive every file the manifest lists (all 211 equal), zipped the files of `x2/` and `x3/` and asked one download (at most 10 MB), printing names, sizes and sha256 only. The zip: 539,789 bytes, sha256 c6d527a715e02e5e18c2bc3105439f7ed90abec100913f18c28f29dc7d17e172, 234 members |
| `cells/x3_copy_verify.py` | 2a3cac8a1a7f29bb9ded5f37ab4f59b5c59089ca49dc23237b87e786ab154bad | on the laptop, with `python -I`, on the downloaded zip: its sha256 equals the page's; 233 files equal `COPY_LIST.txt`, 205 checked against `manifest_X3.json` and 6 against `manifest_X2.json`; "VERIFY ALL EQUAL" |

One more cell was written for a lost X2 runtime (it would have finished a realisation from the gates of that runtime). It was tested on stand-ins and not needed, so it is not kept here.

### Tests of the helper cells

All run offline, on made-up stand-ins for Drive and the notebook's globals; none ran on Colab.

- `test_hb_v2.py`: 36 of 36 PASS (it reads the text of cell 68 as it stands in the notebook at 996dc35, saved to a file), including a proof from that text that `orig` is not read after the point where v2 releases it; `mutate_hb_v2.py`: seven deliberately broken copies of v2, 7 of 7 caught.
- `test_u_cells.py`: 61 of 61 PASS: the heartbeat (5), the finish cell's refusals, good case and a runtime lost in the reading with the rerun after it (25), and the X2 continue cell that is not kept here (31); it reads that cell's file too. `test_store_reuse.py`: 6 of 6 PASS, the record reuse rule the finish cell relies on, with the real `report._Store` of the package.
- `test_x3_watch_tail.py`: 16 of 16 PASS. The same tests on the cell's first version (`x3_watch_tail_v1_dc33ec15.py`, which never ran) give 8 of 16: the eight cases added with the fixes fail on it.
- `test_x3_parse_check.py`: 15 of 15 PASS.
- `test_x3_copy.py`: 40 of 40 PASS. Every stand-in file holds a marker string, and the marker never appears in what the copy cell or the verifier prints; 18 refusals each ask no download and print nothing per file. `mutate_x3_copy.py`: 13 deliberately broken copies, 13 of 13 caught.
