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
- Memory: 34 to 36 GB of about 47 at the peaks of a full S2 session, 25.3 GB at most in seed 2's third runtime, 9 to 13 GB in the reading part.

### Cells that ran outside the notebook

These cells ran after the notebook's setup cells (1 to 5, 24, 42) at 996dc35. They are kept here so that the record holds what really ran.

| File | sha256 | Ran as |
|---|---|---|
| `cells/s2_base_side_cell.py` | 2603d52f277d2e44f457d65337afcf8a7e943b5464686ad5df78e23f704b874d as stored; d3fcdbf73efbb03298d0f202e1d04d8fc68139d9b8098842e30429973de280c2 with call value 2 | `_s2_base_side_cell(1)` for seed 1 (the file as stored); the same text with `_s2_base_side_cell(2)` for seed 2 (in its first two S2 runtimes): the base cells of S2 on that session's host, before cell 62 |
| `cells/s2_finish_cell.py` | 2d1e50bbec72e10dfa21decee793dbfba2f7541f2da44d855aff43b979c59bb9 | `_s2_finish(1, "2c4b21ef")`: seed 1's reading part in a second runtime |
| `cells/s2_continue_cell.py` | b040d32ee9998e29c2bd58ba03454b605b53dbd22c5a85afb45c855bcc46be8d | `_s2_continue(2, "0b9ba271")`: seed 2's tables and reading in a third runtime |
