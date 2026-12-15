# C0 checks before idea 1 (2026-12-15)

Three cheap checks chosen by Maor on 2026-12-14, run before the combined learner (idea 1) is planned in detail. No TGN
was trained or re-scored. One Colab session, cell "C0 idea 1" of `notebooks/50_eval.ipynb` at commit a515fe2, CPU
High-RAM, runtime version 2026.07 (python 3.12.13), 3.6 hours by the cell's clock, runtime released by the run.
Code: `src/citecurv/eval/c0_checks.py`, `src/citecurv/eval/source_check.py`; runbook section 13.

## Files

Copied from the cell's printed output; each sha256 equals the one the cell printed for the file on Drive
(`eval/c0_idea1/` under the full run's folder).

| File | sha256 | What it holds |
|---|---|---|
| `injection_main_c0.csv` | 93d95aac033a4297176a9edbb8a1c73fe8069d017bc6bd8dd7a4da6c37249960 | Planted rings, three realisations: `full` (recorded again), `text_cosine`, `no_temporal`; same columns as `results/s44_s45_2026-11/injection_main.csv` plus the unused validation direction |
| `injection_delta_c0.csv` | 5dca1041a9f2cec2281999fd4cf26393c0d3058845b15e594a3a26484cc6a472 | Paired cartel-clustered intervals (1000 draws, seed 0) on the age-matched groups: full against dst_age (the anchor), tier1_venue_gini, tier1_rank_avg, text_cosine, no_temporal |
| `summary.json` | fa1d5c72672497327e6b686a95b569fbd0aa319b4327bd6c05c332001f85c8e1 | C0-d: reference lists against OpenCitations, labels against Crossref, OpenAlex's flag and the whole RWDB file |
| `run_output.txt` | (the cell's whole output) | Log lines, the part-1 tables, the gates and the three files above as printed |

## Is the run comparable with the tables of 2026-12-05?

Yes. The cell recorded `full` again and computed full - dst_age again, and compared both with
`results/s44_s45_2026-11`: "anchor ... PASS {'main_rows': 24, 'delta_rows': 12, 'n_differs': 0}". The 24 rows of
`full` are equal as printed, the 12 interval rows are equal to 1e-9. For `no_temporal`, each of the three injected
runs passed three gates: the coupling equals D3 CPU's, the run calibrates like its base cell, and its scored and cold
test rows are the rows of `full`.

## C0-a: text cosine alone, and the model without the TGN

AUROC on the scored test rows, primary view, mean and spread over three realisations (blatant / moderate / subtle):

| Method | Age-matched rings | Plain rings |
|---|---|---|
| full | 0.780 / 0.804 / 0.831 | 0.499 / 0.740 / 0.747 |
| text_cosine (low = suspicious, sign fixed before the run) | 0.759 / 0.730 / 0.734 | 0.724 / 0.739 / 0.735 |
| no_temporal | 0.707 / 0.750 / 0.729 | 0.446 / 0.692 / 0.708 |

Paired intervals on the age-matched groups, AUROC, primary view:

- full - text_cosine: +0.021 [-0.023, +0.066], +0.072 [+0.024, +0.124], +0.108 [+0.030, +0.175]. The blatant
  interval holds 0; moderate and subtle do not. In the all-rows view the three intervals exclude 0 (+0.070, +0.134,
  +0.169). On AP in the primary view none of the three excludes 0.
- full - no_temporal: +0.074 [+0.043, +0.103], +0.054 [+0.019, +0.103], +0.102 [+0.063, +0.144]. All three exclude
  0, in both views.

Reading: the static text distance alone finds the planted rings well (0.73 to 0.76), and on the plain blatant rings
it is far above the full model (0.724 against 0.499). The full model is ahead of it on the moderate and subtle
age-matched rings by 0.07 to 0.11 AUROC. Taking the TGN out costs 0.05 to 0.10 AUROC on every age-matched group, so
the temporal encoder carries a measurable part of the detection.

The validation rows would have chosen the other direction for the text cosine (column "validation direction (not
used)" is -1 in every row); the direction used was fixed before the run from the meaning of the score (a ring cites
across topics, so a low cosine is suspicious).

## C0-b: is the lead over the simple baselines outside the noise?

Paired intervals on the age-matched groups (blatant / moderate / subtle):

| Comparison | AUROC, primary view | AUROC, all rows | AP, primary view |
|---|---|---|---|
| full - tier1_venue_gini | +0.022 [-0.027, +0.069] / +0.009 [-0.055, +0.069] / +0.055 [-0.034, +0.130] | -0.050 / -0.049 / -0.008, all hold 0 | +0.019 / +0.007 / +0.007, all exclude 0 |
| full - tier1_rank_avg | +0.147 [+0.100, +0.185] / +0.033 [-0.043, +0.104] / +0.018 [-0.047, +0.087] | +0.030 / -0.051 / -0.064, all hold 0 | +0.020 / +0.007 / +0.006, all exclude 0 |

Reading: on AUROC the full model's lead over `tier1_venue_gini` is inside the noise on all three groups, and over
`tier1_rank_avg` it is outside the noise only on the blatant group (primary view). On AP the full model is ahead of
both in the primary view with intervals that exclude 0; the AP values themselves are small (0.007 to 0.022 for the
full model, 0.000 to 0.003 for the two baselines).

## C0-d: could the data be the problem?

Samples with seed 0; 600 calls in 467 seconds, no service dropped, no note. Only public DOIs left the runtime.

- Reference lists (OpenCitations, 200 slice works): all 200 answered; for 65 OpenCitations holds no reference at
  all. Over the 134 works it could match by OpenAlex id it lists 3,586 references, and 3,447 of them (96.1 %) are in
  our lists; 139 are missing in ours, spread over 67 works. Our lists hold 4,767 references for these works, 72.3 %
  of them known to OpenCitations; the rest speaks mostly about its smaller coverage (see the module docstring).
- Labels (Crossref, 150 labelled DOIs whose work is in the events): 148 carry a retraction notice of the publisher,
  2 only Retraction Watch's own record, 0 neither. Crossref cannot confirm the reason of a retraction, only that it
  happened.
- OpenAlex's own flag: all 615 labelled slice works with a DOI are flagged. 1,353 unlabelled slice works are flagged
  too: 426 of them are in RWDB under another reason (unlabelled by the label rule), 927 are not in the RWDB snapshot
  of 2026-07-06 at all. Of a sample of 150 of these 927, 143 carry a publisher's retraction notice in Crossref and
  18 a Retraction Watch record there. So about 900 retracted works sit among the 293,285 unlabelled slice works with a
  DOI (0.3 %), with a reason this snapshot does not know.
- Unlabelled, unflagged works (100): 86 found in Crossref (14 DOIs are not Crossref's), 0 with a retraction notice.

Reading: nothing here says the data are broken. The references and the retraction status of the labels agree with
the second sources. One gap is named: retracted works missing from the RWDB snapshot, counted as ordinary works.
What these checks cannot see: whether RWDB's reason field is right, and citations that no source holds.
