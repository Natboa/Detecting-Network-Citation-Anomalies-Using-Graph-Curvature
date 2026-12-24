# Combined learner: files of the first result

`freeze.json` was written by the notebook cell K3f (`notebooks/50_eval.ipynb`) on 2026-12-23 at 13:42 UTC, from commit 11e36750dbe9f0ebc6d4638c75db6edfa2312430. It locks the combined learner before any test row is scored: the sha256 of the ten pinned files, of the 48 fitted boosters, of the three learning tables and of the list of masked works, with the library versions and the thread count.

At the time of this commit the test period has not been opened: `opened.json` does not exist, and no learner score on a test row has been computed.

After the freeze, code that is not pinned can still change under a dated entry in `eval/learner/freeze_amendments.json` on Drive. One such change stands: commit 628b101 (the rule that leaves retraction notices out of the real-case readings takes its filler words off as whole words).

The sha256 of `freeze.json` is 3383d116093348a1b17e27834a7b5a86faff52320cbf62e5b678b6df97304666, equal to the file on Drive.
