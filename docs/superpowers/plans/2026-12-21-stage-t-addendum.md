# Stage T addendum: text-matched rings (idea 1)

> **STATE 2026-12-21 21:37: APPROVED by Maor, as relayed by holder 13 (local_99423f35): at 21:14 "לאשר אחרי הבדיקה" (approve after the check), and at 21:37, answering the holder's recommendation of option 1 of section 13 item 4, "מאשר את ההמלצה" (I approve the recommendation). The fourth check passed at 21:17. The history follows.** Written by the session "stage T plan" (started by holder 13, local_99423f35) for the approved plan `plan-idea1-detailed.md` (Maor, 2026-12-15 17:48). Round 1 of the three-reviewer gate returned three PASS with 36 findings; the fold, rewritten as one text, passed a scoped fold check (PASS, 3 Important and 11 Minor new flaws), whose findings are folded too (section 14). A scoped re-check of that fold returned PASS (1 Important, 8 Minor), folded as T-R38 to T-R46; a last narrow check of that fold returned PASS (1 Important, 4 Minor, 2 nits), folded as T-R47 to T-R53. A fourth scoped check of that fold (2026-12-21, holder's request) returned PASS with 1 Important (the age readings, risk 9) and 5 Minor, folded as T-R54 to T-R60. The check raised an Important point whose closing options change a rule; Maor chose option 1 (section 13, item 4), which changes no rule. Nothing here is built or run. One measurement (M0, section 4.4) is proposed before the generator's main build and waits for Maor's word.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a generator that plants age-matched rings whose text similarity (the SPECTER2 cosine of each planted citing/cited pair) follows the natural citations' distribution, so that `text_cosine` alone sits at chance on them; its tests; a probe cell TP that fixes its free values by a rule written now; cell T0 that plants streams txt20 to txt22 and checks the gates of section 12b; and the joins to Tasks 5 to 7 of the approved plan. T0 runs before K3f (Maor, 2026-12-15 17:23).

**Architecture:** one new module `src/citecurv/eval/inject_text.py`, beside `inject.py` and `inject_run.py`, which it imports and does not change. It returns the same `PlantedStream` as `plant_groups`, so `save_planted`, `load_planted`, `inject_dyglib_dataset` and the stage cells X1 to X3 take its streams. Two new notebook cells: TP (probe, writes JSON only) and T0 (plant, gate, write). Stage T's reading, comparators and freeze stay as section 12b and Tasks 5 to 7 fix them; the few additions to approved code are listed in section 11.

**Tech stack:** Python 3.12, numpy, pandas; the injector helpers of `citecurv.eval.inject`; `inject_run.clustered_auroc`, `learning_checks`, `split_reasons`, `save_planted`; `tier2_xgb.embedding_cosine`; `data.cited.prior_citation_counts`; `tgn.convert.inject_dyglib_dataset`; Colab CPU High-RAM.

**Spec:** `plan-idea1-detailed.md` section 12b, "Stage T: text-matched rings", and ruling R21; sections 3, 4, 6, 7.4, 9, 10, 13, 15 of the same file; the committed Task 5 code (`configs/learner.yaml`, `src/citecurv/eval/learner/decide.py`, commit 826d303).

## 1. What 12b fixed, and what is left here

Fixed in the approved plan (12b, the yaml's `stage_t` block and the top-level `realisations` block), and taken as given here:

| Item | Fixed value |
|---|---|
| Streams | txt20, txt21, txt22 (`realisations.stage_t`); 23, 24, 25 in reserve (`realisations.stage_t_reserve`) when a level holds fewer than 100 scored planted rows over the stage's realisations; after 25, stop for Maor |
| What is planted | age-matched rings only, the three levels, with the sizes, densities, windows (G21) and age matching (G24) of the first test's age-matched groups, after C, beside the frozen test; members disjoint from every earlier stream; ids as section 3 |
| Matching variable | the SPECTER2 cosine of the planted (citing, cited) pair |
| Target | the decile table of that cosine over natural citations of slice works in the 365 days before each window, equal quotas per decile, counted per level and realisation |
| Recipient choice | among the K candidates whose publication day is nearest to the day the age rule asks for, the one whose mean cosine to the cartel's donors falls in the decile furthest below its quota |
| Density | edges at the preset density among the chosen members, never rejected by their cosine |
| Reported | the realised decile histogram per level |
| Gates (no model score read) | text_cosine alone, fixed sign, scored planted rows against natural scored rows: AUROC inside 0.50 +- 3 cartel-clustered SE (`inject_run.clustered_auroc`) on every level; the age gate of G24 and G28 |
| Group names | `age_matched/<level>`; `fold_for_group` raises on any other |
| Comparators, reading | COMPARISON_T (12 methods), comparisons B and C, "second ring test, without the text giveaway"; claims 1 and 2 only |
| Freeze | K3f pins the generator module and `manifest_T0.json` when `stage_t.status` is "frozen"; "withdrawn" when T0 fails and Maor does not mend; "deferred" kept as a path back; the committed yaml holds `status: pending` until then |

Left to this addendum (ruling R21): the value of K, and how donors are drawn so the upper deciles can be reached at all. This text also says how the donor rule meets the overlap share, which is the curvature feature (section 3.5).

## 2. Facts from the code and the stored tables that shape the design

1. **"One field" is the first OpenAlex concept.** `inject._eligible_works` and `scoring.components._field_of` take `works["field"]` when present, else the first entry of `works["concepts"]`; the slice's works frame carries `concepts` and no `field` column (`data/openalex.py` line 548). `inject_cartel` draws the field uniformly among the fields with a valid window, not by size (`inject.py` lines 326 and 334). The D4 fairness gate of the full run records its largest (field, year) cell as `C41008148-2023`, holding 42.7 % of the top 1 % flags, over 878 flagged cells (`results/s44_s45_2026-11/tables.md`, gate `d4`). C41008148 is OpenAlex's id of the level-0 concept "Computer science". Not measured: the share of slice works per first concept. If one concept holds most of the slice, today's rings in that field are random computer-science papers, which is the text giveaway C0 found; and many cartels sit in small fields, where a candidate count K spans many days (section 3.3).
2. **Where the planted rings sit today.** `injection_confounds.csv` (inj0, age_matched/blatant, primary view): the planted rows' cosine quartile edges are 0.863, 0.900 and 0.922; the natural primary rows in those four bins are 12,149, 53,378, 81,481 and 174,182 of 321,190, so 54 % of natural citations lie above the planted rings' upper quartile. The natural upper deciles lie above 0.922; their exact edges are in no stored file.
3. **The same table's null pairs** (a planted pair's cited work replaced by a non-member of the same field and cited age) score 0.51 to 0.62 AUROC on the coupling control against 0.66 to 0.76 for the planted pairs (inj0, age-matched, both views). The null pairs are as unrelated in topic as the planted pairs, so most of coupling's extra signal on today's rings is not text unrelatedness; it comes from how a ring's pairs share references. A donor rule that changes topics will move the overlap share too, in a direction nobody has measured.
4. **Text vectors.** `embeddings.npz` holds the slice works (`ids`, `vectors` float32, d = 768); `embeddings_cited.npz` the cited works outside the slice (by `cited_only_ids`); cell 5's `load_inputs` concatenates them. Every planted endpoint is a slice work and a DyGLib node, and the natural citations of the target table cite slice works, so the generator needs only `embeddings.npz`. The comparator `text_cosine` reads `cosine.parquet`, written by D3 CPU with `tier2_xgb.embedding_cosine` (float64 dot product over float32 rows, float64 norms per node, NaN where a vector is missing or of zero norm), and scores it as a control: score = minus the cosine, NaN below every finite value. In C0's table `text_cosine` has no NaN on the primary view.
5. **The age gate code exists.** `learning_checks` (Task 1 of the approved plan, commit 0824167) computes the dst_age AUROC in its fixed direction with the cartel-clustered SE over a period's natural scored rows of slice works, reads no label, and returns exactly the keys `split_reasons` reads, `n_scored` per group among them. With `t_lo = C + 1` and `t_hi` = the stream's last day it is the G24 and G28 gate on the test period. It differs from D3.0's `planted_checks` in two ways: it keeps retraction-labelled rows among the negatives (it reads no label), and it computes no age KS distance; section 5 adds the KS as a reading. It calls `counting_controls`, which needs the stream's `reference_overlap` frame and computes every control on the way; only dst_age leaves the function.
6. **The X cells read `checks.json`.** The D3 L4 logic (cell 34) reads `inj_dir(r)/checks.json` for `stop_reasons` and `planted_sha256`; the D3 CPU logic (cell 36) reads its `planted_sha256` and the scored counts `checks["groups"][g]["n_scored"]`. D3.0 writes that file; the approved X1 and X2 are "the D3 L4 logic" and "the D3 CPU logic".
7. **The committed Task 5 code** (826d303): `stage_t.status: pending` and `generator: null` in the yaml; the stage T realisation numbers at the top level (`realisations.stage_t`, `realisations.stage_t_reserve`) and in `decide.REALISATIONS`, both inside the rehearsal record (only the `stage_t` block is left out of it, ruling R33); `write_freeze` refuses a status outside ("frozen", "deferred", "withdrawn") and records the generator's and the manifest's sha256 under "frozen"; `check_freeze` re-hashes both and compares the stage T status with the freeze's.
8. **No authorships on the slice.** `self_citation` is NaN (section 4 of the approved plan), so the author-disjointness rule of `inject.py` is inactive here as in the first test.

## 3. Design

### 3.1 Donors: one topical neighbourhood per cartel

For each cartel (sizes, recipient share 0.4 and window as `inject_cartel(age_matched=True)`):
1. The field and the window start w0 are chosen exactly as `inject._pick_members` does: a random field in turn, a random start among the starts whose window holds at least n_donors eligible papers of that field with a vector (a start whose whole window ends by the last publication day preferred).
2. An anchor is drawn uniformly among the eligible papers of that field in [w0, w0 + window_days] that have a text vector.
3. The neighbourhood is the M eligible papers of the field in the window with the highest cosine to the anchor (the anchor counts as its own nearest); M = "all" means the whole window.
4. The n_donors donors are drawn uniformly without replacement from the neighbourhood.

M = "all" is today's donor draw (uniform in the window); a small M is a tight topic. A neighbourhood is never filled from outside the window or the field, so the windows and the age rule of G24 stay as they are.

### 3.2 The target table: fourteen bins whose deciles are equal

For a cartel with window start w0, the reference rows are the natural citations with w0 - 365 <= t < w0 whose cited work is a slice work and which are scored on the natural stream (`prior_citation_counts >= 3`), rows with a NaN cosine left out. Their cosine quantiles at 1, 5, 10, 20, ..., 90, 95 and 99 % (numpy's default linear rule) cut the cosine axis into fourteen bins with quota shares 0.01, 0.04, 0.05, eight times 0.10, 0.05, 0.04, 0.01. Each decile keeps its quota of 0.10: the first and last decile are split into three bins in the proportions the natural rows have, so most of a tail decile's quota is filled near the body of the natural distribution (a decile-1 quota could otherwise be filled by pairs far below most natural citations, which a ranking model would put at the top of its list). The outermost bins (below the 1 % point, above the 99 % point) stay open-ended, and pairs of a recipient chosen for one bin can spill into its neighbours; so inside bins 0 and 13 the candidate nearest the bin's inner edge is preferred (3.3 step 5), and the planted shares beyond the natural 1 %, 5 %, 95 % and 99 % points are reported (5.4). The histogram is reported by bin and by decile.

Every cosine of the generator is computed by `pair_cosine`, which has the arithmetic of `embedding_cosine` (float64 dot products of the float32 rows, divided by float64 norms); a test holds the two equal within 1e-12. The cosine stored per planted row is recomputed by `embedding_cosine` itself after planting, so the histogram and the gates read the comparator's exact values.

### 3.3 Recipients: K candidates, then the bin furthest below its quota

For each of the n_rec recipients of a cartel, in turn:
1. An age a is drawn from the field's natural cited ages (`inject._field_ages(nat, f, w0, ref_days=365)` on citations of slice works, as G24 does).
2. The target day is (mean donor publication day) - a, as in `inject.py`.
3. The candidates are the unused eligible papers of the field in the recipient pool (as `inject.py`: no "older than" filter), with a text vector, not donors, taken in the order of `inject._pick_recipients`'s outward walk from the target day (on equal gaps the earlier paper first), up to K of them and only those within H = 30 days of the target day. Candidates that no donor can cite (published on or after every donor's day) are dropped. When no candidate is left, the first paper of the walk that some donor can cite is taken, as K = 1 would.
4. Each candidate's mean cosine is its mean pair cosine to the donors published after it.
5. The bins are ranked by deficit, q_b x (n + 1) - c_b, where n is the number of counted pairs so far in this (level, realisation), c_b the count of bin b and q_b its quota share; ties are broken by the cartel's random generator. The chosen bin is the first in that ranking that at least one candidate's mean cosine reaches (under this cartel's bin edges); the recipient is the candidate in that bin first in the walk order (nearest the target day), except in bins 0 and 13, where it is the candidate nearest the bin's inner edge (ties by walk order).
6. The recipient's edges are drawn at once: every donor published after it cites it with probability `internal_density`, and a pair already in the natural stream is skipped (tested against the cartel's donor reference set, built once per cartel as `events[events.src_id.isin(donors)]`).
7. Each realised pair whose row will be scored is counted in the bin of its own cosine. A planted row is scored when the recipient's natural citations before its day plus this cartel's planted citations of it on earlier days number at least 3 (recipients belong to one cartel only, so no other planted row reaches them); a test holds this prediction equal to `prior_citation_counts` on the final stream.

Why these readings of 12b. Step 5 reads "the decile furthest below its quota" among the deciles the candidates reach: when the neediest bin is out of reach the next neediest reachable bin is filled, so an unreachable bin never pushes its neighbour over quota (the alternative reading, "take the candidate nearest the neediest bin", piles into the bin next to an unreachable one). Step 7 counts the pairs the gate reads (scored rows), so the quota, the target table of 3.2 and the gate all speak of scored rows. Step 3's cap of 30 days keeps the age rule meaningful where a field is small: at the slice's rate of about 150 works a day (333,087 works over six years) K = 10000 would span about +-33 days, but in a field holding 3 % of the slice it would span years. Edges are never rejected by their cosine (12b).

### 3.4 Everything else as the first test

- Exclusion set (M0, TP and T0 alike): the endpoints of retraction-positive events (`EXCLUDE` of D3.0, labels read for exclusion only), the OpenAlex-flagged works (`_eligible_works` drops `is_retracted_oa`), the members files of inj0, inj1, inj2 (`eval/s45/inj<r>/members.parquet`) and of every learning stream present under `eval/learner/` (learn10 to 12, and 13 to 15 when K1 planted them), and the members of the realisations planted before in the same cell. A paper without a text vector is never a member (counted and printed).
- Batches, top-ups and shorts as `plant_groups`: 10 cartels at a time, more batches while a group holds fewer than 40 scored planted rows, at most 50 cartels; a group still short is marked in `meta["short"]`.
- Seeds: r x 100 + k + 10 x j, with k = 3, 4, 5 for the three age-matched levels (their index in `inject_run.GROUPS`) and j the batch, so cartel ids follow D3.0's scheme r x 10000 + k x 100 + 10 x j + c.
- Ids: base = max(natural ids, context ids) + 1 + r x 10^7, rows ordered by (group, t, src_id, dst_id), as `plant_groups`.
- Realisation numbers of attempt n (section 8): T0 plants the numbers of `realisations.stage_t` and `realisations.stage_t_reserve` plus 10n (attempt 0: 20 to 25; at most attempt 2: 40 to 45); TP's probe realisations are 90 to 95 plus 10n. None collides with another stream.
- `meta` holds `plant_groups`' keys plus `attempt`, `generator` ({"neighbourhood": M, "n_candidates": K, "day_cap": 30, "module_sha256"}) and `bin_hist` (counted pairs per bin, per group).

### 3.5 The overlap share (the curvature feature): not matched, not gated, not read before the freeze

A tight neighbourhood gives donors with similar topics, and a recipient chosen in an upper bin is close to them, so the planted pairs' shared references will change, and with them `overlap_share`, `s_geom`, `coupling_share` and `tier1_ref_overlap`. Fact 3 says the overlap signal of today's rings is mostly not text unrelatedness, so nobody can say in advance whether the stage T rings will share fewer, as many or more references than natural citations of the same cosine. The overlap is not matched and not gated, because 12b fixes the gates as text and age only, and because the comparators that read it (`coupling_share`, `tier1_ref_overlap`, the learner's curvature block) are scores to be compared on stage T: no setting and no mend may be chosen after seeing them.

So M0, TP and T0 read only the text cosine, the cited age, counts and cold flags. The overlap frame that `learning_checks` needs is computed in memory, never returned, printed or saved, and only dst_age leaves the function (a test holds the cells' printed output and files free of any coupling, overlap or curvature key). TP and T0 do not reuse D3.0's `report_checks`, which prints every control.

The reading is fixed now, pinned with the rest (`stage_t.overlap_reading` in the yaml, the case chosen by `decide.overlap_reading`). After the opening, per level, one stratified AUROC of the overlap share: each scored planted row is compared with the natural scored rows (primary view, test period) of its own natural cosine decile (test-period edges), its share of lower natural values plus half the ties is its contribution, the AUROC is the mean contribution, and its SE is the cartel-clustered bootstrap of `clustered_auroc` (the same arithmetic, 2000 draws, seed 0). A rank comparison, because the overlap is often 0 and medians would tie. Four outcomes, first matching case:
1. fewer than 40 scored planted rows or fewer than 5 cartels on the level (the repo's floors, `min_scored` and `min_cartels`): "not readable at this size";
2. AUROC - 2 SE > 0.5: "the stage T generator made planted pairs share more references than natural citations of the same text distance; part of any drop in the curvature share on stage T may come from the generator";
3. AUROC + 2 SE < 0.5: "the stage T generator made planted pairs share fewer references than natural citations of the same text distance; part of the curvature share on stage T may come from that";
4. otherwise: "no difference in overlap between planted and natural citations of the same text distance was found".
No sentence attributes the first test's curvature signal to text unrelatedness. `report.py` computes the AUROC and SE (unpinned, like every interval); `decide.overlap_reading` reads them (pinned).

### 3.6 M, K: fixed by a probe with a rule written now

Nobody has measured whether, or at which M and K, the upper deciles are reached. The values are fixed by cell TP before T0, by this rule:
- **Ladder**, in this order (`stage_t.probe_ladder`): (M, K) = (all, 1000), (all, 10000), (1000, 1000), (1000, 10000), (200, 1000), (200, 10000), (50, 1000), (50, 10000). The order moves away from today's injector one step at a time: K first, because it touches only how exactly the age rule is met inside the 30-day cap, then M, which changes who the donors are. M0 may append settings to the end (section 4.4), never remove or reorder.
- **Per setting**, TP plants six probe realisations (90 to 95 plus 10n) with the generator exactly as T0 will (same exclusion set, period and groups; no reserve), in memory only. It computes the text gate first; the age readings (with their `reference_overlap` pass) only for a setting whose text reading passes.
- **The chosen setting** is the first in the ladder that passes, on every level, all of:
  1. the text reading: |AUROC - 0.5| <= 2 x SE, pooled over the six probe realisations (section 5.1's statistic);
  2. the age gate: at most one probe realisation of the six with a stop reason of `split_reasons` on a level (T0 itself allows none on any of its three to six realisations, reserves included; the age rule is G24's, which M and K hardly touch, but the rungs' draws are not the same: the probe numbers and seeds are, yet the donor draw depends on M, and every later draw of a batch follows from it, so a stop on one rung need not appear on the next). `probe_choice.json` records, per level, the stop count s of the six and a plug-in forecast of T0's age pass, labelled as such and not a gate: (1 - s/6)^3 for three realisations, (1 - s/6)^6 for six, and the product over the levels. With s = 1 on a level the forecast is about 0.58 (three) and 0.33 (six); a scoped reviewer's normal approximation from the first test's blatant points (0.595 and 0.629, SE about 0.037) puts T0's blatant age fail at about 7 % to 31 % with three realisations even before any stop is seen (not measured). When any level has s = 1, the runbook has Maor read the forecast before T0, as he reads the count note;
  3. the age shape, per level: KS_probe - KS_ref <= 2 x SE of that difference. KS_probe is the KS distance of the cited ages of the scored planted rows pooled over the six probe realisations against those of the natural scored primary test rows (retraction rows kept, as the gates); KS_ref is the same for the first test, the scored age-matched planted rows of inj0, inj1, inj2 pooled, recomputed read-only from their stored files (`load_planted` on the natural stream, cold flags on each stream), against the same natural rows. The age is `planted_checks`' (t minus the cited work's publication day). The SE comes from a cartel-clustered bootstrap: in each draw each sample's cartels are resampled with replacement within that sample, independently, the natural rows held fixed; 2000 draws, seed 0; the multiplier is `probe_band_se`. Without that margin two equally age-matched samples would fail the comparison on noise alone about one time in five to one in four per level, and about half the time over three levels; and because the rungs' draws diverge (condition 2), such a failure is a fresh draw on each rung, so age noise alone can move the ladder on (section 12, risk 9).
  The count gate is a note in TP, not a condition (a tight M may need reserve realisations, which T0 plants; the ladder must not move on for a reason that is not text). TP stops at the first passing setting and writes `probe_choice.json`; when none passes it writes "none passed" with every number, and Maor chooses (section 8).
- **Why 2 SE and six realisations (a chosen value, with its two error rates).** T0's gate (12b) is 3 SE on three realisations, whose SE is about 1.4 times the probe's, so T0's band is about 4.2 probe SE. A probe passing at 3 SE would put the chosen setting at the edge of T0's band, where a fresh T0 fails often; and the plain 3 SE band, read on few cartels, lets a setting with a real text giveaway pass (at an SE of 0.04 it accepts 0.38 to 0.62). Any probe band up to about 2.5 probe SE keeps a setting that sits at the band's edge inside T0's band by one standard deviation of the probe-to-T0 difference (about 1.7 probe SE). Within that range the band trades two errors, computed under a normal approximation: at 1.5 SE a setting whose true text AUROC is exactly 0.5 passes all three levels with probability about 0.65 (so a perfect rung is skipped one time in three, and the ladder moves to a tighter M that changes more than the text); at 2 SE it passes with about 0.87. A setting whose true AUROC sits at the probe's edge fails T0 on a level about 6 % of the time; one whose probe estimate sits at the edge (the view of the difference SD above) about 10 %. 2 SE is taken. The age-shape condition at 2 SE of its own difference passes an equally age-matched generator on a level about 0.98 of the time (about 0.93 over three levels, the re-checker's computation), so conditions 1 and 3 pass a perfect rung about 0.8 of the time. Condition 2's rate is not computed: the first test's own age-matched points were 0.386 to 0.629, two of nine only noted under G28, so it depends on where the new generator's age reading sits. `probe_choice.json` and every `setting_<i>.json` name the condition each failing rung failed, so an age failure on any rung is visible to Maor before any mend. Rough size, from the scoped reviewer's arithmetic (not measured): a rung that passes the text reading fails condition 2 or 3 on age noise about 0.08 to 0.2 of the time. At a subtle-level probe SE near 0.028 (an inference from reviewer 1's figures, not measured) it accepts about 0.444 to 0.556. The quota's shared counter makes cartels of one level negatively dependent, so the cluster bootstrap SE is, if anything, too large.
- **Why a probe and not T0 itself.** T0's gate must stay an independent check of the chosen setting. If T0 tried the ladder on txt20 to 22 and kept the first passing setting, the gate would have selected the test streams and could no longer test them.

## 4. Measurements

### 4.1 What M0, TP and T0 read

Natural events, works, the context rows (for `learning_checks`), `embeddings.npz`, the members files named in 3.4, the retraction-positive event list (exclusion only, as D3.0), and, of inj0 to 2, the stored `planted_events.parquet`, `truth.parquet`, `cartels.parquet` and `meta.json` (through `load_planted`) (ages, roles, counts; the age-shape reference of 3.6 and the comparability counts of 5.4). They read no TGN output, no pipeline run, no learner, no stored method score, no `cosine.parquet` and no coupling frame of another stream. The cell T0 (not `text_readings`) also computes, as description, the text AUROC on each realisation's own evaluation rows (its own scored rows, retraction rows dropped), from the label list it already holds for the exclusion.

### 4.2 Run time

| Part | Nearest measured step | Measured, inferred, or guessed |
|---|---|---|
| M0 (4.4) | none | guess: under 30 minutes (cell 5's input load and one matrix product per simulated cartel) |
| TP | D3.0: 0.64 h for three realisations, about 0.21 h each, with coupling, checks, DyGLib datasets and capped subsets | at most 8 settings x 6 realisations = 48 plantings; the age readings run only for settings whose text reading passes. Upper figure, inferred: 48 x 0.21 h, about 10 h; likely less (no DyGLib, no capped subset). `MAX_HOURS = 6` per session (a chosen value, inside a Colab session's span); TP times its first setting, prints a projection, and stops cleanly after the setting in progress when the projection passes `MAX_HOURS`; it resumes per setting, so two sessions are expected at the upper figure |
| T0 | D3.0: 0.64 h | three realisations, up to six with the reserve; not measured beyond that |
| K3r | none | only when T3 lands after K3a (section 8); not measured: the learning tables are rebuilt from stored run folders and 26 small fits run |
| Each reserve realisation, later | D3 L4: 1.2 h for three; D3 CPU: 7.16 h for two | about 0.4 h of L4 and 3.6 h of CPU in stage T's X1 and X2, and one more TGN output set |

Section 13 of the approved plan counts T0 at 0.64 h and the first result (K0 to K3b) at about 11.5 h. Before the freeze this addendum adds, on Colab: M0 (under 0.5 h, guessed), TP (up to about 10 h, inferred, one or two sessions), T0 (0.64 h measured for three realisations, up to about 1.3 h with the reserve), and K3r only if T3 comes late (not measured). So the run time up to the first result grows from about 11.5 h to between about 13 h and 23.5 h, the upper end only when TP walks the whole ladder; plus the build of Tasks T1 to T5 (not timed).

### 4.3 Drive

M0 writes nothing to Drive. TP writes only JSON under `eval/learner/t/probe/attempt_<n>/`. T0 writes the planted files (small parquet, as `eval/s45/inj0/`) and, only after its gates pass, one DyGLib dataset per kept realisation (`tgn/data_inj<r>/`). The approved Drive line (section 10) counts stage T's three TGN output sets and runs folders, not these datasets, and not the reserve. T0 takes its line from K0's `drive_budget.json` when that file holds one for T0, else it measures the stored `tgn/data_inj0/` read-only; it refuses to start when the free space is below that size x 6 + 20 GB. Each reserve realisation adds one TGN output set and one runs folder in X1 and X2.

### 4.4 M0: a reach check before the main build (BLOCKED, waits for Maor's word)

The ladder of 3.6 may hold no setting that reaches the upper deciles at all; then the build of Task T2 and TP's hours would be spent before anyone knows. M0 answers that first.

- **Code:** `inject_text.reach_table` and the helpers it shares with the generator (the bin table, `pick_donors` for the neighbourhood, the candidate walk with its cap), all built test-first in Task T1, so that TP later runs the same code. M0 needs no edges and no quota.
- **Where:** a scratch cell in Colab, CPU High-RAM, the repo commit of Task T1 installed as the D cells do, with the watchdog and release; it writes nothing to Drive. It prints its result as JSON between `=== FILE` marks, and the session saves it under `results/stage_t_m0_<date>/` on the laptop.
- **Reads:** as 4.1 (labels for the exclusion set only).
- **Prints:**
  1. the share of slice works per first concept (top 10), and the share whose first concept is C41008148;
  2. per level, 200 simulated cartels drawn as 3.1 and 3.3 steps 1 to 4, each with its own window and bin edges: the share of recipients whose candidate set reaches decile 1 and decile 10, and the share of donor-recipient pairs (all donors after the candidate, no density draw) in each decile;
  3. per level, the median and the 90th percentile of |chosen day - target day|, and the share of cartels whose field holds fewer than K candidates within the cap;
  4. the natural decile edges of the reference year next to those of the scored test-period rows, for three window starts (C + 1, C + 90, C + 180), to show any drift between the target table and the gate's negatives;
  5. its own run time.
- **Reading, fixed now:** a setting "reaches" when, on every level, at least 10 % of recipients (one decile's quota) have a candidate in decile 1 and at least 10 % one in decile 10.
- **What it can change:** M0 may append settings to the end of the ladder (for example (20, 10000) when no setting reaches decile 10), never remove or reorder them; each change is a dated ledger entry with M0's numbers and Maor's word. It needs no re-check, because the rule and the gates are unchanged. M0 alone never leads to "withdrawn": that needs a TP with no passing setting.

## 5. Gates and readings (T0; the same readings in TP, whose pass rule is that of 3.6)

1. **Text gate, per level, pooled over the stage's realisations.** Positives: the planted rows of the level, from each realisation, that are scored on their own stream (`prior_citation_counts(stream) >= 3`). Negatives: the natural stream's rows with t > C, scored on the natural stream, whose cited work is a slice work (the primary view, about 321,000 rows on inj0), each counted once. Score: minus `embedding_cosine` of the pair, NaN below every finite value (the control rule of the comparator). `clustered_auroc(score, pos, neg, clusters=cartel_id, n_boot=2000, seed=0)` on the stacked array. Pass: |AUROC - 0.5| <= 3 x SE. No SE (fewer than two cartels) fails. Retraction-labelled natural rows stay among the negatives (no label is read by the gate); their count in the primary view is printed.
2. **Age gate, per realisation.** `learning_checks(planted, works, context=ctx, coupling=reference_overlap(planted stream), t_lo=C + 1, t_hi=last day)` and `split_reasons`: in T0 any stop reason fails (TP instead counts the stops per level, condition 2 of 3.6; the shared code returns the reasons, and each cell applies its own rule).
3. **Count gate, first.** Each level holds at least 100 scored planted rows over the stage's realisations; otherwise the next reserve realisation is planted; after the last reserve, T0 stops for Maor and writes the counts, M, K, the attempt and the generator hash (no text or age number is computed before the count gate is met, so a stop decision is never made after seeing them).
4. **Reported, no gate:** per level and realisation the counted-pair histogram by bin and by decile under the per-cartel edges, and by decile under the test-period natural edges; the KS distance of planted against natural (primary, scored, test-period) cosines and the planted shares below the natural 1 % and 5 % points and above the 95 % and 99 % points; the KS distance of planted against natural cited ages per level, pooled over the stage's realisations, beside the first test's pooled reference of 3.6; the per-realisation text AUROC with its SE, and the same on each realisation's own evaluation rows (retraction rows dropped); the median and the largest |chosen day - target day| per field; the share of recipients taken by the walk's fallback of 3.3 step 3; per level the realised edges per cartel, the skipped existing pairs and the 0-event cartels, beside the same counts for inj0 to 2 (edges and 0-event cartels from their stored `cartels.parquet` column `n_events`; skipped pairs recomputed read-only as the natural donor-to-recipient pairs of each stored cartel, with the time rule of the injector); the members dropped for want of a vector.

A failing gate stops T0 for Maor; `t0_gate.json` holds every number. None of the gates reads a model score, a label or a comparator other than the text cosine and the cited age, which 12b names as the gate variables.

## 6. Files

| File | Pinned at K3f | Responsibility |
|---|---|---|
| `src/citecurv/eval/inject_text.py` (create) | yes, as `stage_t.generator` when the status is "frozen" | vector table, pair cosines, bin table, donor and recipient rules, scored-row prediction, `plant_text_groups`, the text gate, the readings, `reach_table`, the probe choice |
| `tests/test_inject_text.py` (create) | no | Tasks T1 and T2 |
| `configs/learner.yaml` (modify: `stage_t` block only) | yes (already) | section 7 |
| `src/citecurv/eval/learner/decide.py` (modify) | yes (already) | `_stage_t_record` refusals at K3f, `check_stage_t` additions, `overlap_reading` (section 9) |
| `src/citecurv/eval/learner/report.py` (modify: stage T diagnostics) | no | `text_match_diagnostics`, the comparator labels and the attempts table (section 9) |
| `notebooks/50_eval.ipynb` (modify) | no | cells TP and T0, after K3r and before K3f; refusals at the top of X1, X2, X3 for STAGE "T" |
| `tests/test_learner_decide.py`, `tests/test_learner_report.py`, `tests/test_learner_cells_dry_run.py`, `tests/test_eval_notebook.py` (extend) | no | Tasks T3 and T4 |
| `docs/colab_runbook.md`, `PROGRESS.md` (modify) | no | section 14 of the runbook gains M0, TP and T0; rows per step |

`inject.py` and `inject_run.py` are not changed (U0's known-answer check re-plants r = 0 with `plant_groups` and must keep matching).

## 7. The yaml's `stage_t` block after this addendum

The block of 12b, as committed in 826d303, keeps its keys; the realisation numbers stay where they are (top level, `realisations.stage_t` and `stage_t_reserve`), with no second copy. This addendum sets `generator` and adds:

```yaml
stage_t:
  status: pending            # committed value; "frozen" or "withdrawn" after T0, on Maor's word; "deferred" hands
                             # the generator to a later addendum (this T0 refuses it)
  generator: src/citecurv/eval/inject_text.py
  attempt: 0                 # section 8; realisation numbers are the top-level ones plus 10 x attempt; at most 2
  probe_realisations: [90, 91, 92, 93, 94, 95]   # plus 10 x attempt
  probe_ladder: [[all, 1000], [all, 10000], [1000, 1000], [1000, 10000], [200, 1000], [200, 10000], [50, 1000],
                 [50, 10000]]
  probe_band_se: 2
  day_cap: 30
  neighbourhood_m: null      # null = not set yet; "all" = the whole window; set from probe_choice.json after TP
  n_candidates_k: null       # null = not set yet; set from probe_choice.json after TP
  ref_days: 365
  bin_quantiles: [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
  min_scored_per_level: 100
  gate_band_se: 3
  gate_n_boot: 2000
  manifest: eval/learner/t/manifest_T0.json
  overlap_reading:
    min_scored: 40
    min_cartels: 5
    band_se: 2
    n_boot: 2000
    not_readable: "not readable at this size"
    more: "the stage T generator made planted pairs share more references than natural citations of the same text distance; part of any drop in the curvature share on stage T may come from the generator"
    fewer: "the stage T generator made planted pairs share fewer references than natural citations of the same text distance; part of the curvature share on stage T may come from that"
    none: "no difference in overlap between planted and natural citations of the same text distance was found"
```

Who sets the block, and when (the holder asked, 2026-12-21): `generator` and the new keys are set by Task T3's commit, before K3a. `neighbourhood_m` and `n_candidates_k` are set by a commit after TP, made by the session that holds Maor's word for TP (the holder, or a build session on its brief), copied mechanically from `probe_choice.json`. `attempt`, and any change to `probe_ladder` by a mend, are set by the mend's commit, on Maor's word, before the next TP; ladder settings M0 appends go in with T3's commit. `status` is set after T0, or after a TP with no passing setting, on Maor's word, by the same kind of commit: "frozen" on a pass, "withdrawn" or "deferred" (with the generator path of 8) on his choice after a fail; always before K3f, which refuses "pending". All of these plug into the committed functions: `write_freeze`/`_stage_t_record` at K3f, `check_freeze` after it, `check_stage_t` and `write_stage_t_freeze` (section 9 adds checks inside `_stage_t_record` and `check_stage_t`, none inside `check_freeze`, and one reading function, `overlap_reading`; no new freeze function). The values of `neighbourhood_m` and `n_candidates_k` are copied from `probe_choice.json` ("all" stays the string "all"; only the code maps it to "no limit"). Every change to the block is made before K3f: the rehearsal record leaves the block out (ruling R33), so these commits need no K3r, and after K3f `check_freeze` re-hashes the whole yaml and compares the status, so the block is never edited again.

## 8. Order, attempts and what happens when a gate fails

1. Build Task T1 (any time; no file of the approved tasks).
2. M0 (read-only, on Maor's word; section 4.4).
3. Build Task T2; then Tasks T3 and T4 after the approved Tasks 6 and 7, and T5. **T3 is committed before K3a runs**, because it changes `decide.py`, which the rehearsal record pins; if K3a has already run, K3r runs before K3f (4.2).
4. TP after K1 (it needs the learning streams' members), on Maor's word; preferably before K3a, so that no learner result is known while the generator can still change. If TP or T0 runs after K3a was read, the attempt's entry in `manifest_T0.json` says so.
5. The commit of M and K.
6. T0 after TP, before K3f, on Maor's word.
7. Maor reads `t0_gate.json`; on his word the status becomes "frozen" (pass), or he chooses on a fail.

**Files per attempt.** TP writes under `eval/learner/t/probe/attempt_<n>/` (n = `stage_t.attempt`), and its `probe_choice.json` records n and whether K3a had been read when it ran. T0 writes `eval/learner/t/inj<r>/`, `t0_gate.json` and `manifest_T0.json`, each recording n.

**TP's refusals:** the status is not "pending"; `eval/learner/freeze.json` exists; a `manifest_T0.json` of the current attempt exists; `probe/attempt_<n>/probe_choice.json` exists (a resume after a `MAX_HOURS` stop has none yet; a mend must raise the attempt first); `stage_t.attempt` is above 2. A TP of attempt n never touches another attempt's folder. A rung whose (M, K) equals a failed attempt's while the generator's `features.file_sha256` is unchanged counts as not passing, recorded in its `setting_<i>.json` (T0 keeps its re-roll refusal as a backstop). When a level stays under 100 scored planted rows over the six probes, `probe_choice.json` says "count short: T0 is likely to stop on counts", and the runbook has Maor read it before T0; likewise when any level has one age stop among its six probes, the runbook has him read the plug-in forecast of T0's age pass (3.6, condition 2) before T0.

**T0's refusals:** the status is not "pending"; `eval/learner/freeze.json` exists; M or K is null or differs from `probe/attempt_<n>/probe_choice.json`, or that file names another attempt; a `manifest_T0.json` of the current attempt exists; `stage_t.attempt` is above 2; the attempt's (M, K) and the sha256 of `inject_text.py` both equal those of a failed attempt (that would be a re-roll of the same generator on new seeds); the Drive line of 4.3. A T0 whose session dropped before its manifest is rerun from scratch into the same attempt (its partial files are overwritten); after the manifest exists it is never rerun.

**A count stop is a failed attempt.** When the last reserve still leaves a level below 100 scored planted rows, T0 writes `t0_gate.json` and `manifest_T0.json` with `"gate": "COUNT_STOP"`, the counts (no text or age number) with M, K, the attempt and the generator's `features.file_sha256`, and stops; Maor's choices are those of a fail below.

**On a fail** (TP with no passing setting, or a T0 gate fail), Maor chooses among:
- **mend before the freeze:** a change to `inject_text.py` or to the ladder, under a scoped re-check of this addendum (plan-review-gate). Then `stage_t.attempt` goes up by one, TP runs again from the first rung of the ladder on the attempt's own probe numbers into its own folder, and T0 plants the attempt's own realisation numbers. At its start T0 moves the T0 files of an earlier attempt m < n, named in an existing `manifest_T0.json` (or, when that attempt's session dropped, in `t0_gate.json` or the `inj<r>/` folders' `meta.json`), into `eval/learner/t/failed_attempt_<m>/` (kept, never deleted); files naming the current attempt n are a dropped session's and are overwritten; probe folders stay where they are. The re-roll check reads only the manifests of attempts below n. An attempt whose TP found no passing setting has no T0 files; its probe folder is its record. Re-planting with an unchanged generator and new seeds is not a mend and is not allowed. At most two mends; after a third failed attempt only "withdraw" or "defer" remain.
- **withdraw:** status "withdrawn"; stage T does not run in this form (12b).
- **defer:** status "deferred"; the generator is redesigned after the first result in a later addendum, whose T0 writes `eval/learner/t/freeze_t.json` through `write_stage_t_freeze` (12b keeps this path); this addendum's TP and T0 refuse under "deferred". The yaml is closed at K3f like every pinned file: the later addendum puts its generator in a new module path and its own files. Because the committed `write_stage_t_freeze` and `check_stage_t` take the generator path from the yaml's `stage_t.generator`, the "defer" choice is made before K3f together with setting that key to the module path the later addendum will create (under "deferred" K3f does not hash it); the later addendum's values live in its own `manifest_T0.json`, which `freeze_t.json` pins, and the T0 files are moved at the moment "defer" is chosen, before K3f, by T0's move-only flag (on Maor's word): it skips every T0 refusal except "`freeze.json` exists" and "the status is not pending", moves the T0 files of every attempt up to and including the current one into `failed_attempt_<m>/` (unlike the m < n rule of a mend), and runs before the commit that sets "deferred" (under "deferred" K3f needs no `t/manifest_T0.json`), so the later addendum finds no T0 file in `eval/learner/t/` (the probe folders stay) and numbers its attempts, realisations (outside 20 to 45 and 90 to 115) and folders in its own files. The yaml is not edited after K3f (`check_freeze` would fail for every stage). `inject_text.py` is not edited either: under "frozen" `check_freeze` catches it, under "deferred" nothing does, so the later addendum's manifest lists the sha256 of every module its generator imports, and its X cells check them. The X cells of this addendum refuse "deferred" (D8); the later addendum opens that path.

`manifest_T0.json` lists the sha256 of the attempt's `probe_choice.json`, of every `setting_<i>.json` of every attempt's probe folder, and of every earlier attempt's `t0_gate.json`; the stage T report prints every earlier attempt's gate numbers under "attempts before this one", and its reading line names the attempt.

## 9. Joins to the approved Tasks 5 to 7 (additions to approved code are listed in section 11)

- **K3f, `decide._stage_t_record`** (called by `write_freeze`): under "frozen" it refuses unless the sha256 of the module at the yaml's `stage_t.generator` path equals the generator sha256 recorded in `manifest_T0.json` (both by `features.file_sha256`, the line-ending-normalised hash `decide` uses for code; T0 records the generator's sha256 with that function, not with the cells' raw-byte `sha_file`), the manifest's `gate` is "PASS", its `attempt` equals `stage_t.attempt`, and every planted file it lists (truth, cartels, planted_events, members, meta.json, checks.json, text_match.parquet of each realisation) still has its sha256. So the freeze cannot pin a module other than the one that planted the streams, or a failed attempt.
- **`decide.check_stage_t`** keeps its three cases and repeats, under "frozen", the generator and planted-file checks above as a second line at X3. The DyGLib files are not in this list (they may fall under Maor's Drive clean-up rule after X1); X1 checks their sha256 against the manifest before it re-scores.
- **`decide.overlap_reading(auroc, se, n_scored, n_cartels, cfg) -> str`**: the four cases of 3.5, the sentences from the yaml. Pinned with `decide.py`.
- **`report.py`** (unpinned): `text_match_diagnostics` writes `eval/learner/t/text_match_diagnostics.csv` (per level: the stratified overlap AUROC, its SE, n and cartels, which `overlap_reading` reads; per level and natural cosine decile: counts and the histogram; and the KS of each cheap feature between stage T planted rows and inj0 to 2 planted rows), labelled description; the stage T tables label the comparisons against `text_cosine` and `dst_age` "set by the generator's gates" (the generator was chosen to put both near 0.5, so beating them is a consequence of the design); the attempts table of section 8.
- **X1, X2, X3 with STAGE "T"** keep their logic and gain, at their top: refuse unless `stage_t.status` is "frozen", `check_freeze` passes, `opened.json` and `manifest_K3.json` exist (stage T runs after the first result, 12b), `check_stage_t` passes, and `manifest_T0.json`'s gate is "PASS"; `REALISATIONS` is taken from `manifest_T0.json` (so a reserve realisation or an attempt's own numbers are never left out); the cells hold no stage T realisation constant of their own. X1 reads `manifest_T0.json` (the approved name `manifest_<stage>0.json`) and each realisation's `checks.json`.
- **Write guard** of Task 7 gains: TP writes only under `eval/learner/t/probe/attempt_<n>/`; T0 only under `eval/learner/t/` and `tgn/data_inj<r>/` for its own realisations.
- `decide.fold_for_group` needs nothing: the groups are `age_matched/<level>`.

## 10. Build tasks (laptop, test-first)

Every task: write the test, see it fail, write the code, see it pass, show the test can fail by breaking the code once on a scratch copy, commit. Verify line: `.venv\Scripts\python.exe -m pytest tests\<file> -q`; whole-suite failures compared with the list recorded in the approved Task 0. The name check runs before every commit. Decile and bin numbers are 0-based in code (deciles 0 to 9, bins 0 to 13); the text says "decile 1" and "decile 10" for 0 and 9.

### Task T1: vectors, cosines, the bin table, the reach table

**Files:** create `src/citecurv/eval/inject_text.py`; test `tests/test_inject_text.py`.

**Interfaces.** Produces:
```python
BIN_QUANTILES = (0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
BIN_SHARES = (0.01, 0.04, 0.05, *(0.10,) * 8, 0.05, 0.04, 0.01)                 # 14 bins, each decile 0.10
TEXT_GROUPS = (("age_matched", "blatant"), ("age_matched", "moderate"), ("age_matched", "subtle"))
GROUP_INDEX = {"blatant": 3, "moderate": 4, "subtle": 5}                         # k of inject_run.GROUPS
DAY_CAP = 30

class VectorTable:          # ids, the float32 rows, float64 norms; row_of(ids) -> positions (-1 when missing)
    ids: np.ndarray; vectors: np.ndarray; norms: np.ndarray
    def has(self, ids) -> np.ndarray
def vector_table(ids, vectors) -> VectorTable          # a repeated id keeps its last row, as embedding_cosine
def pair_cosine(table, src_ids, dst_ids) -> np.ndarray # NaN where a vector is missing or of zero norm
def mean_cosine_to(table, cand_ids, cand_days, donor_ids, donor_days) -> np.ndarray   # 3.3 step 4; NaN when no donor is later
def reference_cosine(events, slice_ids, table, *, k_cold=3) -> pd.DataFrame   # t, cosine of scored natural rows citing a slice work
def bin_edges(ref, w0, *, ref_days=365) -> np.ndarray   # 13 inner edges; raises on fewer than 100 rows
def bin_of(cos, edges) -> np.ndarray                    # 0..13; NaN -> -1
def decile_of_bin(b) -> np.ndarray                      # 0..9
def candidate_walk(cand_days, target_day, *, k, day_cap=DAY_CAP) -> np.ndarray   # positions in walk order
def pick_donors(rng, cand, n_donors, window_days, t_last, table, *, neighbourhood) -> tuple | None  # (w0, anchor, donor ids)
def reach_table(events, works, *, node_ids, exclude_ids, table, ref, cutoff, ladder, n_cartels=200, seed=0) -> dict
```

- [ ] Tests:
  - `test_pair_cosine_equals_embedding_cosine`: on 500 random pairs of a synthetic vector set with one zero vector and one missing id, `pair_cosine` equals `tier2_xgb.embedding_cosine` within 1e-12 and has NaN in the same places.
  - `test_mean_cosine_uses_later_donors`: a candidate published after two of three donors gets the mean over the one later donor; one before every donor the mean over all three; one after every donor gets NaN.
  - `test_reference_cosine_keeps_scored_slice_rows_only`: a cold row and a row citing a non-slice work are left out.
  - `test_bin_edges_use_the_pre_window_year`: rows at w0 - 366 and at w0 or later change nothing; rows at w0 - 365 and w0 - 1 do.
  - `test_bins_keep_equal_deciles`: `BIN_SHARES` sums to 1, and grouped by `decile_of_bin` every decile sums to 0.10; a value equal to an edge goes to the upper bin (`searchsorted` side "right"); NaN goes to -1.
  - `test_donors_come_from_the_neighbourhood`: with neighbourhood = 5 every donor is among the 5 window papers nearest the anchor; with None the donors are uniform over the window (no donor outside it, every window paper drawn at least once over 300 seeds on a 12-paper window).
  - `test_candidate_walk_cap_and_order`: the walk order of `inject._pick_recipients` (on equal gaps the earlier paper first); no position beyond `day_cap` days; at most k positions.
  - `test_reach_table_reads_no_label_or_score` (`inspect.signature` holds no `event_labels`, `labels`, `scores`, `run_dir`) and `test_reach_table_shape` (the keys of 4.4's prints, per setting and level).
- [ ] Code, pass, break once, commit `feat(inject_text): vectors, pair cosines, bins, donors and the reach table`.

### Task T2: the generator, its gates and readings

**Files:** modify `src/citecurv/eval/inject_text.py`; test `tests/test_inject_text.py`.

**Interfaces.** Produces:
```python
def pick_text_recipient(rng, cand, target_day, donors, donor_days, table, edges, counts, n, *, n_candidates,
                        day_cap=DAY_CAP) -> dict   # {"work_id", "day", "mean_cosine", "bin", "fallback", "day_gap"}
def predict_scored(nat_days_of, recipient, planted_days, row_days, *, k_cold=3) -> np.ndarray   # 3.3 step 7
def inject_cartel_text(events, works, n_cartels, *, size_range, internal_density, window_days, seed, t_min,
                       exclude_ids, recipient_pool, age_dst_ids, table, ref, counts, neighbourhood, n_candidates,
                       recipient_share=0.4, age_ref_days=365) -> tuple       # (InjectionResult, info)
def plant_text_groups(events, works, cutoff, r, *, attempt, node_ids, exclude_ids, context_max_id, table, ref, neighbourhood,
                      n_candidates, n_cartels=10, min_scored=40, max_cartels=50, k_cold=3) -> PlantedStream
def text_match_table(planted, table, ref) -> pd.DataFrame
    # one row per planted row: event_id, group, cartel_id, cosine (embedding_cosine), bin, decile, scored
def text_gate(streams, natural_events, cutoff, table, slice_ids, *, k_cold=3, band_se=3.0, n_boot=2000,
              seed=0) -> dict          # a pipeline.gate dict; value: per level auroc, se, n_pos, n_clusters,
                                       # per-realisation auroc and se, pass
def age_shape(streams, ref_streams, works, natural_events, cutoff, *, k_cold=3, n_boot=2000, seed=0) -> dict
    # per level: KS of the pooled scored planted ages of `streams` and of `ref_streams` against the natural rows,
    # the difference and its cartel-bootstrap SE
def text_readings(streams, natural_events, cutoff, table, slice_ids, ref, *, k_cold=3) -> dict   # section 5.4
def probe_choice(results: list, *, band_se) -> dict | None
    # 3.6's rule; each result holds the text reading, the stop count per level, age_shape's per-level diff and se;
    # the returned dict and each rung's record name the condition a failing rung failed
```
`inject_cartel_text` follows 3.1 and 3.3; `counts` is the per-(level, realisation) bin counter, updated in place across cartels and batches. `plant_text_groups` plants `TEXT_GROUPS` only, with `plant_groups`' loop (batches, top-ups, `short`, temporary ids for the cold count, id renumbering, cartel ids, the endpoint, pair and membership asserts) and returns a `PlantedStream` whose truth, cartels and meta have `plant_groups`' columns and keys, plus `meta["generator"]` and `meta["bin_hist"]`. `neighbourhood=None` means "all".

- [ ] Tests (hand-made vectors on a small frame for the rules; for the stream, the 9,000-work synthetic stream of `tests/test_inject_run.py`, which has sub-topics inside fields, with `n_cartels = 2`, `min_scored = 0` and the members of a fixed small set excluded):
  - `test_recipient_k1_is_the_age_rule`: with n_candidates = 1 the recipient is the paper `inject._pick_recipients` would take for the same age draw, when some donor can cite it.
  - `test_recipient_takes_the_neediest_reachable_bin`: counts make bin 13 the neediest and bin 2 the next; no candidate reaches bin 13, one reaches bin 2 and one bin 7: the bin-2 candidate is taken. In bin 0, of two candidates the one nearer the bin's inner edge is taken even when the other is nearer the target day.
  - `test_recipient_respects_the_day_cap`: a candidate 31 days from the target is never taken while one within 30 days exists; with none within 30 days the walk's first citable paper is taken and `fallback` is True.
  - `test_counts_are_scored_pairs`: after one cartel the counter's total equals the cartel's planted rows that `prior_citation_counts` on the final stream marks scored; `predict_scored` equals that flag row for row.
  - `test_edges_ignore_cosine`: with internal_density = 1 every time-feasible donor-recipient pair not already in the stream is planted, whatever its cosine.
  - `test_plant_text_groups_shape`: groups are exactly the three `age_matched/<level>`; ids start at base + r x 10^7 in (group, t, src_id, dst_id) order; cartel ids follow r x 10000 + k x 100 + 10 x j + c with k in {3, 4, 5}; no member in `exclude_ids`; every member has a vector; `save_planted` then `load_planted` gives equal frames; `meta["generator"]` holds the values passed.
  - `test_planted_rows_reach_the_outer_deciles` (synthetic stream, neighbourhood 20, n_candidates 500): the counted histogram has pairs in deciles 1 and 10 per level; with None and 1, decile 10 holds fewer pairs (the test that the neighbourhood does what it is for).
  - `test_text_gate_passes_and_fails`: on a stream planted with 20 and 500 the gate's |AUROC - 0.5| is smaller than on the same stream planted with None and 1; on a fixture whose `field` column is a random permutation of the fields (so "one field" is text-unrelated) and None and 1, the test first asserts AUROC - 0.5 > 3 SE and then that the gate fails; fewer than two cartels fails.
  - `test_text_gate_negatives_are_the_natural_stream`: the negatives are the natural stream's scored primary test rows, counted once for three realisations.
  - `test_generator_reads_no_label_or_score`: `inspect.signature` of `plant_text_groups`, `text_gate`, `text_readings` and `age_shape` holds no parameter named `event_labels`, `labels`, `scores` or `run_dir`.
  - `test_probe_choice_rule`: the first setting passing all three conditions is taken; a setting passing at 3 SE but not at 2 SE is skipped; the age-shape condition compares one pooled KS per level with the pooled first-test KS through the 2 SE margin on their difference, and, per level with a smaller `n_boot` in the test, two generators with the same age distribution pass it on at least 90 % of 200 seeded draws while a probe whose KS is worse by about 4.5 SE of the difference (the SE being the bootstrap SE measured on the equal case) fails on at least 90 %; both 200-draw cases call `age_shape` with the small `n_boot` and then `probe_choice`, since `probe_choice` alone takes a given difference and SE; `probe_choice.json` holds the per-level stop count and the plug-in forecast of 3.6 condition 2; one stop among six probes passes condition 2, two do not; a rung equal to a failed attempt's (M, K) with an unchanged generator does not pass; a setting failing only the count is not skipped; none passing gives None.
- [ ] Code, pass, break once, commit `feat(inject_text): text-matched age-matched rings, gates and readings`.

### Task T3: the yaml block, K3f's refusals, the overlap reading, the report diagnostics

**Files:** modify `configs/learner.yaml` (`stage_t` block), `src/citecurv/eval/learner/decide.py`, `src/citecurv/eval/learner/report.py`; extend `tests/test_learner_decide.py`, `tests/test_learner_report.py`. After the approved Task 6; committed before K3a (section 8).

- [ ] Tests:
  - `test_stage_t_yaml_mirrors_the_generator`: `bin_quantiles`, `day_cap`, `ref_days`, `gate_band_se`, `gate_n_boot`, `probe_band_se` and the group names equal the constants of `inject_text`; `probe_ladder` parses into (neighbourhood, n_candidates) pairs with "all" kept as a string; the stage T realisations are read from the top-level block (no second copy in `stage_t`).
  - the committed `test_freeze_refused_without_stage_t_status` kept (it already refuses "pending"); the committed `test_check_stage_t` fixture rewritten with a `manifest_T0.json` of attempt 0 that carries a PASS gate, the generator's sha256 and its file list (the new K3f refusals would otherwise reject its `"{}"` manifest).
  - `test_freeze_refuses_generator_edited_after_T0`, `test_freeze_refuses_failed_T0_manifest`, `test_freeze_refuses_other_attempt`, `test_freeze_refuses_changed_planted_file`.
  - `test_check_stage_t_repeats_the_generator_check`; a changed DyGLib file does not fail it.
  - `test_overlap_reading_cases`: hand-made (AUROC, SE, n, cartels) give each of the four sentences; the floor gives "not readable" whatever the AUROC.
  - `test_overlap_auroc_is_stratified` (report side): a planted row is compared only with natural rows of its own cosine decile; the SE is the cartel bootstrap.
  - `test_text_match_diagnostics_per_decile`, `test_stage_t_tables_label_gate_comparators`, `test_attempts_table`.
- [ ] Code, pass, break once, commit `feat(learner): stage T freeze checks, overlap reading and diagnostics`.

### Task T4: cells TP and T0, the X-cell refusals, and their dry run

**Files:** modify `notebooks/50_eval.ipynb`, `docs/colab_runbook.md`; extend `tests/test_learner_cells_dry_run.py`, `tests/test_eval_notebook.py`. After the approved Task 7.

Both cells have the watchdog, release on error, a Drive budget check, sha256 manifests and their results printed between `=== FILE` marks, as the C0 cell. Constants at the top of each; the keyword names are `neighbourhood` and `n_candidates` (D3.0's `K` is the cold-start k and must not reach the generator).

- **TP (CPU):** loads events, works, labels (exclusion only), context and `embeddings.npz` alone; builds the exclusion set of 3.4; computes `reference_cosine` once; for each ladder setting not yet done (a done setting is a `setting_<i>.json` whose recorded code sha and inputs equal the present ones): plants the six probe realisations in memory with `plant_text_groups`, computes the text reading, and only when it passes the age gate and the age shape; writes `eval/learner/t/probe/attempt_<n>/setting_<i>.json` with its time; stops at the first setting passing 3.6's rule; writes `probe_choice.json` there (or "none passed"), with the attempt and whether K3a had been read. TP's refusals of section 8. Times the first setting, prints the projection, stops cleanly after the setting in progress when it passes `MAX_HOURS`. Saves no planted file and prints no control but dst_age.
- **T0 (CPU):** the refusals of section 8; moves a failed attempt's files (section 8); loads as TP; plants the attempt's realisations (three, then reserves until the count gate is met, counting scored planted rows only), each excluding the members of the earlier ones, and asserts `planted.meta["generator"]` equals the yaml's values; on a count stop after the last reserve it writes the counts, M, K, the attempt and the generator hash (no text or age number) and stops; then per realisation: `save_planted` to `eval/learner/t/inj<r>/`, `text_match_table` as `text_match.parquet`, and `checks.json` in D3.0's layout (`{"r", "checks": learning_checks output, "stop_reasons", "noted", "age_gap": null, "files", "planted_sha256"}`, `stop_reasons` and `noted` from `split_reasons`); then the text gate, the age gate and the readings of section 5; writes `t0_gate.json`; only on a pass, the DyGLib dataset of each realisation with `inject_dyglib_dataset(..., cutoff=C)` to `tgn/data_inj<r>/`, as D3.0 does; last, `manifest_T0.json` (every planted file's and DyGLib file's sha256, the sha256 of `inject_text.py` (by `features.file_sha256`), of `inject.py` and `inject_run.py` (recorded for the record and not compared later: the planted streams themselves are stored and pinned), of `probe_choice.json`, of every `setting_<i>.json` and of every earlier attempt's `t0_gate.json`; M, K, the attempt, the realisations, the gate result, and whether K3a had been read). On a fail the manifest carries `"gate": "FAIL"` (or `"COUNT_STOP"`, section 8) and no DyGLib dataset is written.
- **X1, X2, X3 with STAGE "T":** the refusals of section 9 at their top; `REALISATIONS` from `manifest_T0.json`.

- [ ] `tests/test_learner_cells_dry_run.py` (fake Drive, the synthetic stream with the overrides of Task T2, fake inj0 to 2 and learning members files holding a fixed small set, `min_scored_per_level` lowered):
  - TP end to end picks the first passing setting of a short test ladder, writes no planted file, and prints no line naming coupling, overlap or curvature;
  - TP resumed after a stop reuses its done settings;
  - T0 end to end after TP; afterwards the bytes of `eval/s45/manifest_D3.0.json`, the members files of inj0 to 2 and of the learning streams, and `eval/c0_idea1/manifest_C0.json` are unchanged; no member of the stage T streams is a member of an earlier stream; `t0_gate.json`, `checks.json` and the printed output hold no coupling, overlap or curvature key;
  - T0 refuses: with null M or K; with values that differ from `probe_choice.json`; under "frozen", "withdrawn" and "deferred"; when `freeze.json` exists; when the attempt's manifest exists;
  - T0 with a forced text-gate failure (the permuted-field fixture of Task T2) writes `t0_gate.json` and a manifest marked FAIL, writes no DyGLib dataset, and stops;
  - the count gate plants realisation 23 when a level is short over 20 to 22, and on a count stop after the last reserve writes the counts, M, K, the attempt and the generator hash, and no text or age number;
  - "defer" after a FAIL of attempt 1: T0's move-only flag moves attempt 0's and attempt 1's T0 files into `failed_attempt_0/` and `failed_attempt_1/`, leaves `probe/` byte-identical, and leaves no T0 file in `eval/learner/t/`; then the status commit to "deferred" and K3f pass;
  - attempt 1 after a mend runs TP then T0: TP writes `probe/attempt_1/`, T0 moves attempt 0's T0 files into `failed_attempt_0/` and plants 30 to 32, and attempt 0's probe files are byte-identical afterwards;
  - T0 refuses an attempt whose (M, K) and generator sha256 equal a failed attempt's; TP refuses after `freeze.json` exists, when the attempt's manifest exists, and when the attempt's `probe_choice.json` exists;
  - T0 killed after `t0_gate.json` and rerun: no `failed_attempt_<n>/` of the current attempt appears, the partial files are overwritten, and the rerun passes;
  - X1 to X3 with STAGE "T" on attempt 1's realisations (30 to 32) take them from the manifest;
  - a count stop after the last reserve writes a manifest marked COUNT_STOP with the counts, M, K, the attempt and the generator hash, and no text or age number;
  - TP and T0 write no file holding an overlap, coupling or curvature column;
  - after T0, the status "frozen", K3f and K3b: X1, X2 and X3 with STAGE "T" run end to end on T0's output (fake TGN), X2's scored-counts gate is PASS, and realisation 23 is scored when T0 planted it;
  - X1 and X2 with STAGE "T" refuse before K3f, before `opened.json`, without `manifest_K3.json`, under "withdrawn", "pending" and "deferred", and on a FAIL or COUNT_STOP manifest;
  - K3f stops when `inject_text.py` changed after T0.
- [ ] `tests/test_eval_notebook.py`: TP and T0 exist after K3r and before K3f, carry the write guard, name no path under `eval/s45`, `eval/s44`, `eval/c0_idea1`, `eval/matrix` or a learning stream folder in a write call; T0 holds no `members_before = set()` line and no `k=K` argument; neither calls `report_checks`.
- [ ] Runbook section 14: M0, TP and T0 (order, what each prints, what Maor reads back). Commit `feat(notebook): cells TP and T0 of stage T, X-cell refusals`.

### Task T5: final review, records

- [ ] Whole laptop suite; only the failures recorded in the approved Task 0.
- [ ] A fresh Fable 5.2 reviewer reads `inject_text.py` and the diffs of T3 and T4 read-only, the leak boundary first (M0, TP and T0 read no model score, no label beyond the exclusion set and the described evaluation rows, and print or save no coupling, overlap or curvature value); its findings are fixed test-first.
- [ ] `PROGRESS.md` rows, the repo copy of this addendum (`docs/superpowers/plans/2026-12-21-stage-t-addendum.md`, copied at the first build commit), the name check, commit, push (standing permission).

## 11. Departures from section 12b, and additions

Departures (a reviewer or Maor should see each):

| | Approved text | This addendum | Why |
|---|---|---|---|
| D1 | realisations 20 to 22, reserve 23 to 25 | attempt n uses them plus 10n (n at most 2) | a failed attempt's seeds and files are kept and not reused; applies only when Maor chooses to mend |
| D2 | T0 then K3f (section 10 lists T0 between K3a and K3f) | M0 (Maor's word) and TP before T0; TP and T0 preferably after K1 and before K3a | M and K must come from a rule before T0, so that T0's gate stays a check; before K3a, no learner result is known while the generator can change |
| D3 | equal quotas per decile | equal per decile, with deciles 1 and 10 split into three bins in natural proportions | the open-ended tails otherwise collect the spread of the choice (3.2) |
| D4 | the decile table over natural citations of slice works | over the scored ones; the quota counts scored pairs | target, quota and gate then read the same rows (3.2, 3.3 step 7) |
| D5 | "the K candidates whose publication day is nearest" | at most K, and only within 30 days of the target day | in a small field K = 10000 spans years and the age rule would be nominal (3.3) |
| D6 | the age gate of G24 and G28 (D3.0 dropped retraction rows from its negatives) | `learning_checks`, which keeps them and reads no label | the gate reads no label; 2,255 positives among about 835,000 test rows, and the band is symmetric |
| D7 | the approved cell order K3r, K3f | TP and T0 inserted between them in the notebook; they may run any time after K1 | as D2 |
| D8 | section 10, row T: "only with `stage_t.status` frozen, or deferred with the stage's own freeze file" | this addendum's X cells accept "frozen" only, and also need `opened.json` and `manifest_K3.json` | "deferred" hands the generator to a later addendum (section 8), which opens that path; the X cells must not run before the first result |

Additions where 12b is silent, or to approved code (no fixed text changed): the donor rule and M (3.1); the bin table's quantile rule (3.2); the walk order, the drop of uncitable candidates, the reading "neediest reachable bin" and the fallback (3.3 steps 3 and 5; the alternative reading is named there); "mean cosine to the donors published after it" (3.3 step 4); the text gate's pooling, negatives and NaN rule (5.1); the readings of 5.4; TP's rule (3.6); the overlap reading (3.5); M0; the attempt and mend rules, attempt folders and the count stop as a failed attempt (8); TP's and T0's refusals (8); K3f's refusals in `_stage_t_record` and the repeat in `check_stage_t` (9); the refusals at the top of X1, X2, X3 and their realisations from the manifest (9); T0's `checks.json` (9); the DyGLib space check (4.3); `text_match_diagnostics`, the comparator labels and the attempts table (9); Task T5's review.

## 12. Risks

1. **No setting passes.** M0 or TP says so before T0, and Maor chooses (section 8). M0 exists to find this before the main build.
2. **The text gate is lenient on small levels.** At an SE of 0.04 the 12b band accepts 0.38 to 0.62. TP's rule (2 SE on six realisations) chooses a setting well inside it, and the per-realisation values, the KS and the tail shares are printed beside the gate.
3. **The fourteen bins cannot be filled** when the natural 99 % point is out of reach. The neediest-reachable rule then fills the other bins evenly, the tail shares are printed, and TP's text reading decides whether the setting is good enough.
4. **Tight neighbourhoods change more than the text.** Overlap share, venue concentration, degrees and the TGN's link surprise of the planted pairs move too (3.5). Stage T then tests "rings among topically close papers"; the comparability counts of 5.4 and the overlap reading say how far.
5. **The day cap leaves small fields with few candidates.** With about 4.5 works a day in a field of 3 % of the slice, the cap holds about 270 candidates; such cartels reach fewer bins. M0 prints the share of cartels whose field holds fewer than K candidates within the cap.
6. **The first-concept fact (2.1) is inferred, not measured.** M0 measures it; the design does not depend on it beyond the expectation that M = "all" will fail.
7. **The probe plants in the test period.** It reads only text cosines, cited ages, counts and cold flags of natural and planted rows, as G24 already reads ages there; it saves no stream and is never scored.
8. **T3 after K3a costs a K3r session** (section 8). Building T1 to T5 before K3a avoids it.
9. **Age readings, not text, can decide TP's rung and T0's fate** (found by the scoped check of T-R47 to T-R53; the numbers are a reviewer's normal approximation, not measured). The first test's blatant age points sat near 0.60 to 0.63, an offset D3.0 found structural (a dense ring gives its young recipients their first citations), and M and K hardly touch it. So (a) a rung that passes the text reading fails condition 2 or 3 of 3.6 on age noise about 0.08 to 0.2 of the time, and the ladder then moves to a tighter M for a reason that is not text; (b) TP's one-stop allowance lets a level with s = 1 reach T0, whose age gate then fails about 0.42 of the time with three realisations and about 0.67 with six (the forecast `probe_choice.json` records); (c) none of section 8's mends fits a T0 that fails only the age gate: a re-plant on new seeds is not allowed, and a ladder mend changes M or K, which hardly touch the age. The plan states these and records the forecast; the rule changes that would close them are Maor's choice (section 13, item 4), not folded.

## 13. What waits for Maor

1. M0, the reach check (section 4.4): a read-only Colab CPU run, under 30 minutes by a guess, after Task T1 is built.
2. This addendum's approval after its gate.
3. Each Colab step on his word: TP (one or two sessions), then T0; then the status ("frozen" on a pass; on a fail his choice of section 8).
4. A choice on risk 9 (the age readings), from the scoped check of T-R47 to T-R53. **Decided 2026-12-21 21:37: option 1** (Maor, relayed by holder 13: "מאשר את ההמלצה", I approve the recommendation). Options 2 to 4 would have changed a rule and needed one more narrow check; none was taken. The options were:
   1. keep the text as folded: the forecast is recorded and read before T0, no rule changes;
   2. count TP's one-stop allowance over all three levels together ("at most one stop among the eighteen level-realisations"), instead of one per level;
   3. fix now how an age-only T0 fail is mended: "a T0 that fails only the age gate, after s <= 1 on that level in TP, is mended only by a change to the age rule; otherwise withdraw or defer";
   4. make the rungs' age draws the same by construction (each cartel's size, field, window and ages from its own generator seeded from the batch seed and the cartel's index; a second generator for donors and edges), and read conditions 2 and 3 on the first rung that passes condition 1 only: if they fail there, TP stops for Maor instead of walking on.

## 14. Plan gate ledger

### Round 1, 2026-12-21

Three Opus reviewers at xhigh (Maor's choice 4), blind, read-only, on the frozen text `plan-review/stage-t-plan-r1.md`. Reports saved word for word in `C:\Users\maor4\.claude\final-project\plan-review\` as `stage-t-plan-review-r1-agent1-leakage-fairness.md`, `-agent2-code-feasibility.md` and `-agent3-process-cost-order.md`.

| Reviewer | Verdict | Findings |
|---|---|---|
| 1, leakage, steering, fairness | PASS | 6 Important, 6 Minor |
| 2, feasibility against the code | PASS | 4 Important, 8 Minor (and 4 nits) |
| 3, process, consistency, cost, order | PASS | 6 Important, 6 Minor |

Unanimous PASS, no Critical. Checked by the controller before folding: the committed Task 5 code (826d303) uses `status: pending`, holds the stage T numbers at the top level of the yaml and in `decide.REALISATIONS`, and `check_freeze` compares the status with the freeze's (reviewers 2 and 3 right). Because the findings hit sections 3, 5, 8 and 9 from all three sides, the text was rewritten as one text.

Rulings (each written into the section named):

| Ruling | Findings | What changed | Where |
|---|---|---|---|
| T-R1 | 1.1, 2.3, 3.12 | TP's choice: six probe realisations, a margin in the probe's SE (1.5 in the fold, 2 after the fold check, T-R27), an age-shape condition; count only a note | 3.6; Task T2 |
| T-R2 | 1.2 | fourteen bins (tails in natural proportions); KS and tail shares reported | 3.2; 5.4; D3 |
| T-R3 | 1.3, 2.9 | day cap of 30 days; age KS reported and in TP's rule; per-field day gaps; risk 5 corrected | 3.3; 3.6; 4.4; 5.4; D5 |
| T-R4 | 1.4, 2.11, 3.6 | X1, X2, X3 refuse before the opening, without "frozen", on a FAIL manifest; realisations from the manifest | 9; Task T4 |
| T-R5 | 1.5, 3.5, 2.nit | bounded mend loop (attempt key, at most two mends, TP rerun from rung one, no re-plant with new seeds), failed attempts moved and kept, attempt files in the manifest, attempts table; numbers without collisions | 3.4; 8; D1 |
| T-R6 | 1.6 | the pre-written overlap sentence deleted; a conditional reading pinned in the yaml and `decide.overlap_reading`; the false first reason deleted | 3.5; 7; 9 |
| T-R7 | 1.7 | target table and quota on scored rows; the 835,000 line corrected to the primary view; evaluation-row AUROC and test-period histogram printed | 3.2; 3.3; 5; D4 |
| T-R8 | 1.8 | count gate first in T0, counts only on a count stop; count a note in TP | 3.6; 5.3 |
| T-R9 | 1.9 | TP and T0 preferably before K3a; recorded when after | 8; D2 |
| T-R10 | 1.10 | comparisons against `text_cosine` and `dst_age` labelled "set by the generator's gates" | 9 |
| T-R11 | 1.11, 3.10 | departures and additions completed (recipient reading, age-gate negatives, cell order, the status name); section 9 retitled | 11; 9 |
| T-R12 | 1.12 | comparability counts against inj0 to 2; cheap-feature KS after the opening | 5.4; 9 |
| T-R13 | 2.1 | T0 writes `checks.json` in D3.0's layout; dry run T0 to X3 | Task T4 |
| T-R14 | 2.2, 3.1 | K3f refuses a generator other than T0's, a FAIL manifest, another attempt, a changed planted file | 9; Task T3 |
| T-R15 | 2.4, 3.2 | T0's refusals (status, freeze, existing manifest); "deferred" handed to a later addendum; yaml never edited after K3f | 7; 8 |
| T-R16 | 2.5, 3.3 | T3 before K3a, else K3r; Task T5 with the Fable review | 8; 10 |
| T-R17 | 2.6, 3.11 | status "pending" (the committed name); no second copy of the realisation numbers; "all" a string | 7 |
| T-R18 | 2.7, 3.7 | the overlap frame stays in memory; tests that nothing prints or saves it; TP's age readings only after its text reading passes; the donor reference set built once per cartel | 3.3; 3.5; 3.6; Task T4 |
| T-R19 | 2.8 | keywords `neighbourhood` and `n_candidates`; T0 asserts the generator values; no `k=K` | Tasks T2, T4 |
| T-R20 | 2.10, 3.4 | M0 from repo code built in T1, prints only, exclusion set, per-cartel edges, pair-level reach, drift line, a reading fixed now, may only append | 4.4; Task T1 |
| T-R21 | 2.12, 2.nits | dry-run overrides named; the forced failure by a permuted field column, asserted before use; 0-based numbering; `VectorTable` fields; no "older" filter | 3.3; Tasks T1, T2, T4 |
| T-R22 | 3.8 | DyGLib datasets only after the gates pass | 4.3; Task T4 |
| T-R23 | 3.9 | time and Drive lines: TP's inferred upper figure, the reserve's cost, K3r, `drive_budget.json` first | 4.2; 4.3 |

Adjudicated differently from the proposal, on purpose:
- Reviewer 1 proposed a fixed point margin (for example 0.04) for TP. Not taken: TP's margin is expressed in the probe's own SE on six realisations, so it shrinks with the evidence; its value is a chosen one, bounded by T0's 3 SE band and set by the two error rates of 3.6 (after the fold check, T-R27).
- Reviewer 1 proposed a within-decile sub-quota and a candidate rule for the tails; folded as fourteen bins in natural proportions, which does both with one rule.
- Reviewer 1 proposed a day cap "e.g. 60"; taken at 30 days, with the age KS against the first test's own spread as the check (a cap is a chosen value; the age shape condition is measured).
- Reviewer 1 proposed, as a fallback when no setting meets the margin, the passing setting with the smallest deviation. Not taken: "none passed" goes to Maor with every number, so a weaker setting is never chosen without him.
- Reviewer 3 proposed that the build session fold T3's `decide.py` parts into Task 5 while it was uncommitted; Task 5 was committed (826d303) before the fold, so T3 stays a task of its own, before K3a.
- Reviewer 2 proposed a "deferred" path in which this T0 runs after K3f with M and K from `probe_choice.json`; not taken: "deferred" now hands the generator to a later addendum (12b's own wording: designed after the first result), and this T0 refuses it, which keeps the yaml untouched after K3f.

### Scoped fold check, 2026-12-21

One fresh Opus reviewer at xhigh, read-only, on the frozen fold `plan-review/stage-t-plan-r1-fold.md`; report saved word for word as `stage-t-plan-review-r1-fold-check.md`. Verdict PASS: of the 36 round-1 findings, 33 folded and 3 partly (1.2, 3.4, 3.9); every adjudicated item's reason holds, with one residual on "deferred" (2.4); 9 contradictions named; 3 Important and 11 Minor new flaws. Folded the same day, all as proposed except where listed below.

| Ruling | Fold-check item | What changed | Where |
|---|---|---|---|
| T-R24 | N1, contradiction 1 | probe files per attempt (`probe/attempt_<n>/`), `probe_choice.json` names its attempt; TP's refusals; T0 moves only the T0 files of the attempt its manifest names; dry-run case with TP before T0 in attempt 1 | 4.3; 8; 9; Task T4 |
| T-R25 | N2 | the age-shape condition is one KS per level pooled over the six probes, against the first test's pooled KS recomputed read-only from inj0 to 2's planted files | 3.6; 4.1; 5.4; Task T2 |
| T-R26 | N3 | the overlap reading is one stratified AUROC per level with a cartel-clustered SE and four outcomes (not readable, more, fewer, no difference) | 3.5; 7; Task T3 |
| T-R27 | N4 | TP's band is 2 SE, with both error rates stated (a perfect setting passes three levels about 0.87 of the time; a setting at the edge fails T0 on a level about 6 %), called a chosen value | 3.6; 7 |
| T-R28 | N5, 3.4, contradiction 2 | `pick_donors` and its test moved to Task T1, so M0 runs tested code | 4.4; Tasks T1, T2 |
| T-R29 | N6, 1.2 | the claim about the tails reworded; inside bins 0 and 13 the candidate nearest the inner edge is taken | 3.2; 3.3 step 5; Task T2 |
| T-R30 | N7 | T0 refuses an attempt whose (M, K) and generator equal a failed attempt's | 8; Task T4 |
| T-R31 | N8, N9, contradiction 6 | the X refusals also need `manifest_K3.json`; departure D8 for "deferred"; the later addendum's constraint (yaml closed after K3f, new module path) stated | 8; 9; 11 |
| T-R32 | N10, contradictions 7, 8 | the committed test name corrected and extended with "pending"; the committed `test_check_stage_t` fixture rewritten | Task T3 |
| T-R33 | N11, contradiction 4 | inj0 to 2's planted files added to the read list; skipped pairs recomputed read-only | 4.1; 5.4 |
| T-R34 | N12, contradiction 9 | the generator's sha256 is taken with `features.file_sha256` on both sides | 9; Task T4 |
| T-R35 | N13, contradiction 3 | a count stop is a failed attempt (COUNT_STOP); "reserve rule" removed from TP | 3.6; 8; Task T4 |
| T-R36 | N14, 3.9 | TP's `MAX_HOURS = 6` per session; the run time before the first result totalled (about 12.5 h to 23.5 h against 11.5 h) | 4.2 |
| T-R37 | contradiction 5, 1.4 and 1.9 small gaps | the evaluation-row AUROC is computed by the cell, not `text_readings`; a test that no overlap file is written; `probe_choice.json` records whether K3a had been read | 4.1; 8; Task T4 |

Adjudicated differently from the proposal, on purpose:
- N6 and reviewer 1's round-1 proposal asked for a TP condition "each tail share at most 2 times its natural value". Not taken: a picked multiple; the fourteen bins put most of each tail decile near the body, the inner-edge rule limits depth in bins 0 and 13, and the tail shares are printed beside the gate.
- N4 offered keeping 1.5 SE with its cost written down; 2 SE was taken, because at 1.5 SE a perfect rung is skipped one time in three and the ladder then moves to tighter neighbourhoods, which change more than the text (risk 4).

### Scoped re-check of the last fold, 2026-12-21

One fresh Opus reviewer at xhigh, read-only, on `plan-review/stage-t-plan-r1-fold2.md`, scoped to T-R24 to T-R37; report saved word for word as `stage-t-plan-review-r1-recheck-of-last-fold.md`. Verdict PASS: 13 rulings folded, 1 partly (T-R26, section 9 left stale); every refusal path traced (start, mend, TP-only fail, count stop, dropped sessions) works under the intended reading; 1 Important and 8 Minor new flaws. Folded the same day, all as proposed.

| Ruling | Item | What changed | Where |
|---|---|---|---|
| T-R38 | F1, Important | the age-shape condition compares the two pooled KS values through 2 SE of their difference (cartel bootstrap of both pooled planted samples); the "no harder than" sentence deleted; its pass rate added to the error-rate paragraph; a test that equal age distributions pass on at least 90 % of seeded draws | 3.6; Task T2 |
| T-R39 | F2, T-R26 partly | `decide.overlap_reading(auroc, se, n_scored, n_cartels, cfg)` with the four cases; the diagnostics wording | 9 |
| T-R40 | F3 | `age_shape` takes lists of streams for the probe and the reference | Task T2 |
| T-R41 | F4 | only files of an earlier attempt m < n are moved; the re-roll check reads earlier manifests only; `attempt` in `meta`; a dry-run case of a rerun after a dropped T0 | 3.4; 8; Task T4 |
| T-R42 | F5, F6 | TP refuses when its attempt's `probe_choice.json` exists; a rung equal to a failed attempt's (M, K) with an unchanged generator does not pass in TP | 8; Task T2 |
| T-R43 | F7 | "defer" is chosen before K3f together with the yaml's `generator` path of the later module, so the committed functions pin it unchanged | 8 |
| T-R44 | F8 | both edge failure rates stated (about 6 % and about 10 %) | 3.6 |
| T-R45 | F9 | the COUNT_STOP manifest carries M, K, the attempt and the generator hash; TP's count note goes to Maor before T0 | 8 |
| T-R46 | nits, outside-scope item | the committed test already refuses "pending"; the generator hash keyed by the yaml path; lower time bound about 13 h; `meta.json` in the read list; the X cells hold no realisation constant of their own, with a dry-run case on attempt 1 | 4.1; 4.2; 9; Tasks T3, T4 |

### Last narrow check, 2026-12-21

One fresh Opus reviewer at xhigh, read-only, on `plan-review/stage-t-plan-r1-fold3.md`, scoped to T-R38 to T-R46; report saved word for word as `stage-t-plan-review-r1-last-short-check.md`. Verdict PASS: 8 rulings folded, 1 partly (T-R45, Task T4 lines stale); the new age-shape rule checked by its own simulation (an equally matched probe passes 0.97 to 1.00 per level, a clearly worse one rarely); T-R43 fits the committed `decide.py` and a committed test that already runs the "deferred" sequence. 1 Important (an estimate) and 4 Minor new flaws, 2 nits. Folded the same day, as proposed, together with the holder's question of 2026-12-21 (who sets the yaml's stage T fields, when, and how that meets the code record).

| Ruling | Item | What changed | Where |
|---|---|---|---|
| T-R47 | N4, Important | condition 2 of TP allows at most one stop among the six probes on a level (T0 still allows none on its three); the joint pass-rate sentence covers conditions 1 and 3 only and says condition 2's rate is not computed; every rung's record names the condition it failed | 3.6; Task T2 |
| T-R48 | N1 | `probe_choice(results, *, band_se)` reads `age_shape`'s difference and SE; the bootstrap reworded as resampling within each sample; the multiplier named (`probe_band_se`) | 3.6; Task T2 |
| T-R49 | N2 | under "defer", the last attempt's T0 files are moved at the choice, before K3f; the later addendum numbers everything in its own files | 8 |
| T-R50 | N3 | the sentence about `inject_text.py` after K3f corrected: under "deferred" nothing catches an edit, so the later manifest pins the modules its generator imports | 8 |
| T-R51 | N5, T-R45 partly | Task T4's COUNT_STOP lines carry M, K, the attempt and the hash | Task T4 |
| T-R52 | N6, N7 | the age-shape test gains the failing side and a smaller `n_boot`; `plant_text_groups` takes `attempt` | Task T2 |
| T-R53 | holder's question | section 7 says who sets `generator`, the new keys, M and K, and the status, when (T3 before K3a; M and K after TP; status after T0, before K3f), that the rehearsal record leaves the block out, and that everything plugs into the committed `write_freeze`/`_stage_t_record`, `check_freeze`, `check_stage_t` and `write_stage_t_freeze` (one new reading function, `overlap_reading`) | 7 |

Fourth scoped check, of T-R47 to T-R53 (asked by the holder, 2026-12-21 21:05; report `plan-review/stage-t-plan-review-r1-fold-T-R47-53-check.md`): PASS, 1 Important (F1), 5 Minor (F2 to F6), 4 nits. Rows T-R47, T-R49 and T-R53 were PARTLY folded, the others FOLDED. Folded as:

| Ruling | Finding | What changed | Where |
|---|---|---|---|
| T-R54 | F1 (a), (b), (c), Important | "T0 allows none on any of its three to six realisations, reserves included"; `probe_choice.json` records per level the stop count s and a labelled plug-in forecast of T0's age pass ((1 - s/6)^3, (1 - s/6)^6, product over levels); the runbook has Maor read it before T0 when any s = 1; risk 9 states the age-only fail and that no mend fits it. F1 (d), the rule changes, is not folded: section 13 item 4 puts it to Maor | 3.6; 8; 12; 13; Task T2 |
| T-R55 | F2 (b), Minor | the "repeat on every rung" clauses deleted: the rungs' draws diverge (donor draw depends on M); the age-noise move rate (about 0.08 to 0.2 per text-passing rung, a reviewer's arithmetic) stated. F2 (a) and (c) change behaviour and are option 4 of section 13 item 4 | 3.6; 12 |
| T-R56 | F3, Minor | the failing side of `test_probe_choice_rule` placed at about 4.5 SE of the difference, the SE named (bootstrap SE on the equal case), both cases go through `age_shape` then `probe_choice` | Task T2 |
| T-R57 | F4, Minor | T0's move-only flag specified (which refusals it skips, moves every attempt up to the current one, runs before the "deferred" commit); "finds `eval/learner/t/` clear" made "no T0 file (the probe folders stay)"; a dry-run case added | 8; Task T4 |
| T-R58 | F5, Minor | section 5's heading and 5.2 say T0 fails on any stop while TP counts stops per 3.6 | 5 |
| T-R59 | F6, Minor | section 7: checks are added in `_stage_t_record` and `check_stage_t` (none in `check_freeze`); status also after a TP with no passing setting; `attempt` and ladder changes set by the mend's commit, M0's rungs with T3 | 7 |
| T-R60 | nits | condition 3's noise rate made per level (about 0.2 to 0.3) and over three levels (about half); "prints counts only" replaced in 5.3 and T4; the import hashes in the manifest marked "recorded, not compared"; this STATE line updated | 3.6; 5; Task T4; head |

No further check was run on T-R54 to T-R60: they are wording, a recorded number, a runbook read and a test calibration, and no gate or pass rule changed. Any option of section 13 item 4 that Maor takes changes a rule and gets one narrow check.
