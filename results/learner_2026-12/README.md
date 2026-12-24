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
