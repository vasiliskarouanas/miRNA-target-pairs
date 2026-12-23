# Prediction of miRNA–target-site pairs: joint report

*Authors: Vasilis Karouanas, Petros Kogios. Final version, after the one run on the official test set (2026-12-18)
and the fixes asked for by the independent read-only review of the same day (NOTES 2026-12-18, review fixes).
Every statement has a source in square brackets: a file of the repository or a dated entry of `NOTES.md`.*

## 1. Task and data

- **Task.** Predict whether a miRNA binds a 50-nt target site, on the Hejret 2023 dataset (miRBench
  `AGO2_CLASH_Hejret2023`, [Zenodo 20540907](https://zenodo.org/records/20540907)). Group project for ML Course 2026
  (Exercise 10); the starting point is the course example, a 2D CNN
  ([`exercise_10.ipynb`](https://github.com/palexiou/ML_Course_2026/blob/main/exercise_10.ipynb), the course notebook,
  which is not part of this repository) [README].
- **Columns used (only these three)** [README; NOTES 2026-12-09]:
  - `noncodingRNA`: the miRNA sequence;
  - `gene`: the 50-nt target site;
  - `label`: 1 = observed pair, 0 = synthetic negative.
- **`Nunique` is never used**, because it leaks the label; no other column is read either [README; AGENTS.md].
- The official train file has 8140 rows; the official test file is a separate file of the same record [NOTES 2026-12-09,
  2026-12-11 test-loader].

## 2. Shared setup

- **One split for every model**, exactly as in the course notebook: `groupby('label').sample(frac=0.20, random_state=42)`
  on the official train file, made once in `src/data.py` (`get_split()`): 8140 rows -> 6512 train / 1628 validation
  (validation: 817 label 1, 811 label 0) [README; NOTES 2026-12-09]. Petros's code reproduces exactly these rows
  (`tests/test_shared_split.py`) [NOTES 2026-12-14].
- **One evaluator** (`src/evaluate.py`): the 8 metrics of the notebook at threshold 0.5; ROC-AUC and PR-AUC (average
  precision) are the main ones for comparing models. Files are matched by `sample_id`; any problem in them is an error;
  `test_` ids are refused unless `--allow-test` is given. Sanity check: constant and random predictions give ROC-AUC
  0.5000 and 0.4963 [README; NOTES 2026-12-09]. Petros also has an independent evaluator (`mirna_eval/`, bootstrap over
  whole miRNAs); reports for the joint comparison use the fixed threshold 0.5 of `src/evaluate.py` [NOTES 2026-12-14].
- **Team rules** [WORKFLOW.md; NOTES 2026-12-09]:
  - fixed seed 42 and the same split for every model;
  - **the test set is evaluated once, after the models are frozen**, and never used for tuning. What
    happened in practice: the one run was done on 2026-12-18 on Vasilis's computer, with Petros informed
    beforehand and both members' models already frozen — not with the two of us literally at the same
    machine [NOTES 2026-12-18];
  - **validation is for reporting only**: nothing is selected on it. This held for Approach A; Petros had
    used the validation rows for design choices in his own repository before the move, which is why his
    validation numbers are marked exploratory (see the note under Table 1) [NOTES 2026-12-14];
  - a change to a shared file (`src/data.py`, `src/evaluate.py`, `requirements.txt`) needs a GitHub "Approve" from the
    other member;
  - every experiment gets an entry in `NOTES.md`.

## 3. Approach A: feature-based models (Vasilis)

Hand-made features from the miRNA and the site in three groups: A, 5 canonical seed flags; B, non-canonical seed flags
(one mismatch, one G-U) and the best ungapped alignment of the whole miRNA on the site, with its seed and 3'
supplementary parts; C, site composition, kept only as a diagnostic. The main feature set is A+B (10 columns). Models:
a canonical-seed rule, logistic regression, random forest, and a lightly tuned random forest and XGBoost on A+B. All
choices were made with 5-fold CV inside train; the tuning and the final choice used only the site-grouped CV, with a
rule fixed before the run. The main finding is that the features matter more than the model: adding B to the same
logistic regression raises CV ROC-AUC from 0.628 to 0.789, mostly through `align_score`. The three best models are
practically equivalent; by the pre-registered rule the final model is `xgb_AB_tuned` (+0.0052 over `logreg_AB` in
site-grouped CV, just above the 0.005 threshold), and all models were frozen on 2026-12-11 [NOTES 2026-12-10,
2026-12-11]. Full details, tables and limitations: [docs/report_vasilis.md](docs/report_vasilis.md).

![Share of label 1 per strongest canonical seed match type on the train rows](results/figures/seed_match_train.png)

**Figure 1.** Why the features were built around the seed, and why they are not enough. On the 6512 train rows the
share of label 1 falls with the strength of the strongest canonical seed match, in the order the biology predicts
(8mer 99.6%, 7mer-m8 97.2%, 7mer-A1 90.0%, 6mer 83.5%, offset 6mer 83.1%) — the last two are a tie rather than a
step, 0.4 percentage points apart on 158 and 219 rows, so the fine order at the bottom of the list is not something
this figure can show. But 5520 of the 6512 rows (84.8%) have no canonical match at all and are still 42.7% positive, so the
canonical seed alone can reach only about 0.63 ROC-AUC. That gap is what group B (non-canonical seeds and the
alignment score) and, in Approach B, the whole pair grid are there to fill. Drawn by `python -m src.make_figures`
from `results/seed_table_train.csv` [NOTES 2026-12-10, seed table; `src/seed_table.py`].

## 4. Approach B (Petros)

Three models that use the pairing between the miRNA and the site, all built from only `noncodingRNA` and `gene`:
M1, 72 hand-made features (seed matches searched in every register where they fit, pairing beyond the seed, longest
Watson-Crick stretch, composition) with LightGBM; M3, a small residual CNN on a grid of pair types (G:C, A:U, G:U,
mismatch) in which the target is reversed so that a duplex lies on a diagonal; M2, a cross-attention network, which
stayed weak (validation ROC-AUC 0.755) and is not used in the test. **The main model is the plain mean of the M1 and
M3 probabilities, trained on the 6512 train rows; M1 and M3 alone are references** [NOTES 2026-12-14, pre-test
entry]. Early stopping uses an inner 10% stopping set made of whole similar-site groups, and the threshold is fixed at
0.5. The models were built in `pkogios/mirna-target` before the move to this repository; the code is in `mirtar/` and
the independent evaluator in `mirna_eval/`. Full details, tables and limitations:
[docs/report_petros.md](docs/report_petros.md); decisions and experiments: [docs/petros_decisions.md](docs/petros_decisions.md),
[docs/petros_experiments.md](docs/petros_experiments.md).

## 5. Comparison

**Table 1.** Main models of the two approaches.

| Model | Approach | Site-grouped CV ROC-AUC | Site-grouped CV PR-AUC | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|---|---|---|
| `xgb_AB_tuned` (final) | A | 0.7938 | 0.8272 | 0.7835 | 0.8127 |
| `logreg_AB` (reference) | A | 0.7886 | 0.8227 | 0.7836 | 0.8143 |
| mean of `m1_features_gbm` and `m3_complementarity_cnn` (main) | B | 0.8675 | 0.8857 | 0.8762 (exploratory) | 0.8867 (exploratory) |
| `m1_features_gbm` (reference) | B | 0.8570 | 0.8760 | 0.8674 (exploratory) | 0.8804 (exploratory) |
| `m3_complementarity_cnn` (reference) | B | 0.8554 | 0.8725 | 0.8585 (exploratory) | 0.8706 (exploratory) |

**Note on the validation column.** Petros's validation scores are exploratory, not a clean estimate: in his own
repository the validation rows were used for design choices (redesigning M2, suggesting the M1+M3 mean, selecting
decision thresholds) [NOTES 2026-12-14]. Approach A used validation only for reporting [NOTES 2026-12-11, tuning].
**The main comparison is therefore the site-grouped CV and the test set**, not the validation column.

*Folds:* both CV columns use the same site-grouped folds. Petros's code uses Vasilis's similarity rule and
`StratifiedGroupKFold` (5 folds, seed 42), and the held-out rows of every fold are identical to those of
`src.grouped_cv` on the 6512 train rows [NOTES 2026-12-15]. The Approach B CV cells are the mean of the 5 fold scores, as in the summary of
`src.grouped_cv` (sd over the folds: 0.0086 for the mean of M1 and M3, 0.0104 M1, 0.0083 M3; source
`results/petros_site_grouped_cv/combination_cv_folds.csv`); scoring all 6512 out-of-fold predictions at once gives
slightly different numbers (0.8671, 0.8569, 0.8540) [NOTES 2026-12-14]. The Approach B CV predictions were made in
`pkogios/mirna-target` with its own library versions, not with `requirements.txt` [NOTES 2026-12-14]. The Approach A
CV cells are also the mean of the 5 fold scores (sd over the folds: ROC-AUC 0.0074 `xgb_AB_tuned`, 0.0055
`logreg_AB`; source `results/tuning/final_table.csv`, per fold in `results/tuning/cv_scores.csv`; for `logreg_AB` the
same numbers are in `results/grouped_cv/summary.csv`, scheme `site`), and their validation cells come from
`results/<model>/validation_metrics.json` [NOTES 2026-12-11, tuning].

*Where the Approach B validation cells come from:* **not** from a `results/<model>/validation_metrics.json`
— those files do not exist for M1, M3 and their mean. They are the numbers of the dry run of 2026-12-17, in
which M1 and M3 were trained through the code path of `src/final_test.py` in this repository's environment
(6512 train rows, model seed 0) and predicted the 1628 validation rows; the earlier numbers made in
`pkogios/mirna-target` (0.8725 / 0.8675 / 0.8596) are not used here, so that the report shows one value per
model. The predictions of that dry run were kept outside the repository at the time; after the independent
review of 2026-12-18 they are saved as `results/petros_dryrun_validation/<model>/validation_predictions.csv` with
their answers, and re-scored with the shared `src/evaluate.py` into
`results/petros_dryrun_validation/<model>/validation_metrics.json`, which reproduce these cells exactly
[NOTES 2026-12-17, dry run and Table 1 cells; NOTES 2026-12-18, review fixes].

## 6. Test results

The official test set was evaluated **once**, on 2026-12-18, after both members had frozen their models (entries of
2026-12-11 and 2026-12-14) and after Petros had been informed: one run of `python -m src.final_test --confirm`
on Vasilis's computer, which fits all six models on the same 6512 train rows and scores every one of them with
the shared `src/evaluate.py --allow-test`. For M1 and M3 "fitted on the 6512 train rows" means that those rows
are handed over and 5836 of them are actually fitted, because 676 (whole site groups) are kept back as the
stopping set of the early stopping; the four Approach A models use all 6512 [README; NOTES 2026-12-18]. The md5 of the downloaded file matched the md5 in `src/data.py`, the check "no (`noncodingRNA`, `gene`)
pair of the test table is also in train" passed, and no miRNA was shorter than 8 nt. The whole run took 454 s with
torch threads fixed at 4. **Nothing was changed after the results** [NOTES 2026-12-18].

The test table has **1018 rows, 495 of them label 1 (48.62%)** — the same counts as in the miRBench paper
(Bioinformatics 2025, doi 10.1093/bioinformatics/btaf233, as read by Vasilis; the file itself was counted here)
[NOTES 2026-12-18].

**Table 2.** All six models on the official test set (1018 rows, threshold 0.5), numbers exactly as they came out
[`results/<model>/test_metrics.json`; NOTES 2026-12-18].

| Model | Approach | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Log loss |
|---|---|---|---|---|---|---|---|---|
| mean of `m1_features_gbm` and `m3_complementarity_cnn` (main) | B | **0.8866** | **0.8929** | 0.8055 | 0.8100 | 0.7838 | 0.7967 | **0.4249** |
| `m1_features_gbm` (reference) | B | 0.8788 | 0.8861 | **0.8114** | 0.8330 | 0.7657 | **0.7979** | 0.4314 |
| `m3_complementarity_cnn` (reference) | B | 0.8667 | 0.8745 | 0.7760 | 0.7730 | 0.7636 | 0.7683 | 0.4558 |
| `xgb_AB_tuned` (final, Approach A) | A | 0.8283 | 0.8406 | 0.7475 | 0.7975 | 0.6444 | 0.7128 | 0.5070 |
| `logreg_AB` (reference) | A | 0.8276 | 0.8373 | 0.7505 | 0.7849 | 0.6707 | 0.7233 | 0.5088 |
| `rule_A_canonical` (reference) | A | 0.6379 | 0.6189 | 0.6473 | **0.9359** | 0.2949 | 0.4485 | 0.6092 |

**Table 3.** The same ROC-AUC next to the two earlier measures (PR-AUC in brackets). Both CV columns are now the same
quantity — the mean ± sd of the same 5 site-grouped folds — but they were **not produced in the same environment**:
the Approach B predictions were made in `pkogios/mirna-target` with its own library versions, not with
`requirements.txt`, and Petros's validation column is exploratory; see the two notes under Table 1 [NOTES 2026-12-14,
2026-12-15].

| Model | Site-grouped CV (mean ± sd of the 5 folds) | Validation | Test |
|---|---|---|---|
| mean of M1 and M3 (main, B) | 0.8675 ± 0.0086 (0.8857 ± 0.0073) | 0.8762 (0.8867) exploratory | 0.8866 (0.8929) |
| `m1_features_gbm` (B) | 0.8570 ± 0.0104 (0.8760 ± 0.0073) | 0.8674 (0.8804) exploratory | 0.8788 (0.8861) |
| `m3_complementarity_cnn` (B) | 0.8554 ± 0.0083 (0.8725 ± 0.0088) | 0.8585 (0.8706) exploratory | 0.8667 (0.8745) |
| `xgb_AB_tuned` (final, A) | 0.7938 ± 0.0074 (0.8272 ± 0.0064) | 0.7835 (0.8127) | 0.8283 (0.8406) |
| `logreg_AB` (A) | 0.7886 ± 0.0055 (0.8227 ± 0.0033) | 0.7836 (0.8143) | 0.8276 (0.8373) |
| `rule_A_canonical` (A) | 0.6267 ± 0.0091 (0.6176 ± 0.0121) | 0.6358 (0.6286) | 0.6379 (0.6189) |

Scoring all 6512 out-of-fold predictions of Approach B at once, instead of averaging the 5 folds, gives ROC-AUC
0.8671 / 0.8569 / 0.8540 and the full set of metrics (`results/petros_site_grouped_cv/summary.csv`); for Approach A
only the per-fold ROC-AUC and PR-AUC exist (`results/tuning/cv_scores.csv`, `results/grouped_cv/summary.csv`), which
is why the CV column has no accuracy, precision, recall or log loss for either approach [NOTES 2026-12-14,
2026-12-11].

**The ranking of the two approaches is the same in all three measures.** Site-grouped CV, validation and test all put
the mean of M1 and M3 first, then M1, then M3, then the two feature models of Approach A, and the canonical-seed rule
far below. This is the most robust conclusion of the project: it does not depend on which of the three estimates one
trusts. *Inside* Approach A, `xgb_AB_tuned` and `logreg_AB` are essentially tied rather than ranked: on validation
their order even turns around in the fifth decimal (0.78352 for `xgb_AB_tuned` against 0.78359 for `logreg_AB`). On
the test set the models of Approach B are about 0.06 ROC-AUC above the feature models of Approach A
(0.8866 vs 0.8283; bootstrap interval of the difference [0.038, 0.079], below), and their log loss is lower as
well (0.4249 vs 0.5070). Log loss mixes two things — how well a model ranks the pairs and how well its
probabilities are scaled — and we measured no calibration curve or Brier score, so the better log loss of
Approach B is **not** evidence that its probabilities are better calibrated; the ranking alone can explain it.
Approach A keeps one property the others do not: the seed rule has precision 0.9359 at recall 0.2949,
i.e. a canonical seed match is still almost a guarantee of a true pair, it just misses 70% of them
[Tables 1-3; `results/<model>/test_metrics.json`, `validation_metrics.json`].

**Every model scored higher on the test set than in its site-grouped CV** (`xgb_AB_tuned` 0.8283 vs 0.7938, the mean of
M1 and M3 0.8866 vs 0.8675; only `rule_A_canonical` is roughly flat, 0.6379 vs 0.6267). Two explanations, neither of
which we tested: (i) the models evaluated here are fitted on all the train rows they get (6512 for Approach A, 5836 of
them for M1 and M3 after their stopping set), while a CV model is fitted on only 4/5 of the same rows and predicts the
held-out fifth, which systematically favours the final models; (ii) the test set has only 1018 rows, so a single test
ROC-AUC carries an uncertainty of about ±0.02 (next paragraph). Differences of this size between the CV and the test
column therefore say little; the ranking, which is stable across all three, says much more. Against the random
validation split the picture is less uniform: Approach A gains clearly (0.7835 → 0.8283) while Approach B gains less
(0.8762 → 0.8866), but Petros's validation numbers are exploratory (see the note under Table 1), so that comparison
should not be pushed [Table 3; NOTES 2026-12-18].

**How uncertain the test numbers are.** `python -m src.test_confidence` draws the 1018 test rows with replacement
10000 times (seed 42), scores every model on each draw and reports the 2.5% and 97.5% percentiles; the same drawn rows
are used for every model, so the differences between models are paired. It fits nothing: it reads only the saved
`results/<model>/test_predictions.csv` of the one test run, through the checks of the shared evaluator
[`src/test_confidence.py`; `results/test_confidence/`].

The test rows are not independent — 1018 rows hold only 485 different sites and 202 different miRNAs — so a bootstrap
over rows is too optimistic. The second interval below therefore resamples **whole miRNAs** with Petros's independent
evaluator (`python -m mirna_eval compare --cluster-by noncodingRNA --n-boot 10000 --seed 42 --allow-test`, 202
clusters), which needed nothing but the `noncodingRNA` column of the test table for the grouping: no model was fitted
and no prediction was made again [`results/test_confidence/mirna_cluster/`; NOTES 2026-12-18, miRNA bootstrap]. Its
point estimates come out identical to those of the shared evaluator, which is one more check that the two evaluation
systems agree.

| Quantity | Value | 95% over rows | 95% over whole miRNAs |
|---|---|---|---|
| ROC-AUC, mean of M1 and M3 | 0.8866 | [0.8659, 0.9066] | [0.859, 0.909] |
| ROC-AUC, `m1_features_gbm` | 0.8788 | [0.8570, 0.8998] | [0.853, 0.901] |
| ROC-AUC, `xgb_AB_tuned` | 0.8283 | [0.8022, 0.8528] | [0.795, 0.856] |
| ROC-AUC, `rule_A_canonical` | 0.6379 | [0.6165, 0.6591] | [0.609, 0.671] |
| Difference: mean of M1 and M3 − `xgb_AB_tuned` | +0.0584 | [0.0384, 0.0789] | [0.0392, 0.0791] |
| Difference: `xgb_AB_tuned` − `logreg_AB` | +0.0007 | [−0.0076, 0.0090] | [−0.0083, 0.0089] |
| Difference: mean of M1 and M3 − `m1_features_gbm` | +0.0078 | [0.0001, 0.0157] | [−0.0005, 0.0154] |
| Difference: `m1_features_gbm` − `m3_complementarity_cnn` | +0.0121 | [−0.0034, 0.0276] | [−0.0028, 0.0304] |

This replaces the rough "±0.025" that stood here before the review and says three things. The gap between the two
approaches is far larger than the noise of this test set. The pre-registered choice inside Approach A is **not**:
its interval contains 0, so `xgb_AB_tuned` and `logreg_AB` are indistinguishable here, exactly as suspected. And
inside Approach B the test set does not settle anything either: **M1 minus M3 is +0.0121 with the interval
[−0.0034, 0.0276], which contains 0, so this test set cannot say whether the 72 hand-made features or the pair grid
is the better representation** — the two are tied as far as these 1018 rows can tell. **The gain of the mean over M1
alone is marginal as well: +0.0078, with [0.0001, 0.0157] over rows and [−0.0005, 0.0154] over whole miRNAs** — the
honest interval contains 0 (p = 0.06), so our main model is not measurably better on the test set than M1 by itself.
That agrees with Petros's own finding that the mean beats M1 by less than the noise on validation, and that its case
rests on the cross-validation inside train, which also chose it [docs/report_petros.md, Section 3 and Limitations;
`results/test_confidence/mirna_cluster/ref_m1/paired_tests.csv`].

**What the two columns cost and what is still missing.** Resampling whole miRNAs instead of rows widens every single
ROC-AUC interval (`xgb_AB_tuned` ±0.025 over rows against ±0.031 over miRNAs), while the paired differences barely
move, because the two models of a pair are always compared on the same drawn rows. The one number whose verdict
changes is the gain of the mean over M1, which stops excluding 0. Still not covered: the clusters are whole miRNAs,
not miRNAs *and* sites together, so two test rows that share a site but not a miRNA still count as independent
[`src/test_confidence.py`, `mirna_eval/bootstrap.py`; NOTES 2026-12-18, review fixes and miRNA bootstrap].

**The pre-registered choice inside Approach A made no practical difference.** The rule fixed before the tuning run
picked `xgb_AB_tuned` over `logreg_AB` because it was +0.0052 better in site-grouped CV, just above the 0.005
threshold [NOTES 2026-12-11]. On the test set the same two models differ by +0.0007 ROC-AUC (0.8283 vs 0.8276, with
the paired bootstrap interval [−0.0076, 0.0090] around that difference), and
`logreg_AB` is in fact slightly better on accuracy, recall and F1. The rule was worth having because it was fixed in
advance, but a lightly tuned XGBoost bought nothing over plain logistic regression on the same ten features — which
repeats the main finding of Approach A, that the features matter and the model family hardly does.

**No drop on new sites.** The official test set is the sites of chromosome 1, and our own check (Section 7) confirms
that not one test row has a site identical to a train site, while 99.8% have a miRNA that the official train file
also contains (98.9% against the 6512 rows the models were fitted on). The
test numbers are therefore an estimate for *known miRNAs on new sites*, which is exactly what the site-grouped CV was
built to imitate — and no model fell when it moved from one to the other. Two things this does **not** show: it says
nothing about unseen miRNAs — against the 6512 rows the models were actually given, 1007 of the 1018 test rows
(98.92%) have a known miRNA and only 11 have a new one, and against the full official train file it is 1016 (99.80%)
against 2; either way far too few rows to measure anything — and both approaches were only ever trained and tested on
negatives generated the same way, so a part of what all six models learned may be the difference between real sites
and miRBench's synthetic negatives rather than binding itself [NOTES 2026-12-18; Section 7].

![ROC and precision-recall curves of the six frozen models on the official test set](results/figures/test_curves.png)

**Figure 2.** The six frozen models on the official test set (1018 rows, 48.6% label 1): ROC curves (left) and
precision-recall curves (right), solid for Approach B, dashed for Approach A, with the area in the legend. Drawn by
`python -m src.make_figures` from the saved `results/<model>/test_predictions.csv` and `test_answers.csv`; no model is
fitted or re-run to make the figure, and the areas in the legend are the numbers of Table 2. The three curves of
Approach B lie above those of Approach A over almost the whole range, and the seed rule is a two-point curve because
it gives every pair one of only two probabilities [`src/make_figures.py`; NOTES 2026-12-18].

**Final predictor of the team.** Our answer to the task is **the plain mean of the probabilities of M1
(`m1_features_gbm`) and M3 (`m3_complementarity_cnn`)**, fitted on the 6512 train rows (5836 of them after its
stopping set), threshold 0.5 when a hard decision is needed.

**What was pre-registered and what was not.** Each member's own main model was frozen in `NOTES.md` before the test
run: `xgb_AB_tuned` on 2026-12-11, the mean of M1 and M3 on 2026-12-14. The choice **between the two approaches** was
**not** pre-registered: it is written down here for the first time, on 2026-12-18, after the test numbers were known
[NOTES 2026-12-18, final check]. What it rests on is the site-grouped CV inside train, which
was known long before the test file was downloaded: 0.8675 ROC-AUC for the mean of M1 and M3 against 0.7938 for
`xgb_AB_tuned`, the best model of Approach A — a gap of about 0.07, roughly eight times the fold-to-fold sd of either
number, and large enough that the *weakest* of the five Approach B folds (0.8584) is still above the *strongest*
Approach A fold (0.8015), so the ordering does not depend on how the folds are paired up
(`results/petros_site_grouped_cv/combination_cv_folds.csv`, `results/tuning/cv_scores.csv`). No model, feature,
setting or threshold was changed after the test numbers were seen; what the test run could still influence is only
*which of two already frozen models we name as the team's answer*, and on that point the reader should judge the CV
gap above, not our word. The test set then **confirms** that ordering rather than creating it (0.8866 against 0.8283,
paired bootstrap interval of the difference [0.038, 0.079]), which is exactly the role a test set should have
[NOTES 2026-12-11, 2026-12-14, 2026-12-18; Tables 1-3; `results/test_confidence/paired_differences.csv`].

**The simpler alternative, and why we did not take it.** `m1_features_gbm` alone — one LightGBM on 72 hand-made
features, with no second model and no neural network to train — reaches 0.8788 on the test set against 0.8866 for
the mean, and that difference (+0.0078) does not exclude 0 once whole miRNAs are resampled: **on the test set the
two are of comparable quality, and M1 is the cheaper and simpler predictor of the two.** What decided the mean is
not the test set but the site-grouped CV inside train, where it was better than M1 in **5 of 5 folds** (by 0.0075
to 0.0169 ROC-AUC, mean 0.8675 against 0.8570) and better than M3 in 5 of 5 as well — the same fold-by-fold
consistency that Petros's own out-of-fold runs found before the test file was downloaded. Anyone who prefers one
model to two can take M1 alone and lose little; we report the mean because the evidence we had before the test run
pointed to it [`results/petros_site_grouped_cv/combination_cv_folds.csv`;
`results/test_confidence/mirna_cluster/ref_m1/paired_tests.csv`; docs/report_petros.md, E8].

## 7. Data structure and limitations (both approaches)

- **Sites repeat.** The 6512 train rows have 3598 different sites (the full official train file of 8140 rows has
  3933); 75.2% of the rows share their site with another row, and 98.8% share their miRNA [NOTES 2026-12-11, leakage
  check; NOTES 2026-12-18, descriptive check].
- **Rows with the same site tend to have the opposite label.** The label share of the other rows with the same site,
  used as a predictor, gives a leave-one-out ROC-AUC of 0.109 (0.484 with shuffled labels); for the miRNA 0.347 (0.499)
  [NOTES 2026-12-11, leakage check].
- **The random validation split shares most sites with train.** 75.4% of the validation rows have a site that is
  *identical* to a train site, 77.6% by the "similar site" rule of `src/grouped_cv.py`. Rows with a site in train are
  39-41% positive, rows with a new site 84%; the yes/no "site is in train" alone would give a validation ROC-AUC of
  0.667 (identical) or 0.650 (similar) [results/validation_seen_sites/slices.csv; NOTES 2026-12-11, leakage check and
  validation_seen_sites]. *Why Petros's part reports 0.647 / 0.632 for the same indicator
  (`results/petros_site_grouped_cv/validation_slices.csv`, docs/report_petros.md Table 3):* it is measured against the
  rows his models actually fit, which exclude their 10% stopping set, so fewer validation sites count as "seen"
  (1091 instead of 1227 identical). Same quantity, two reference sets; both say the indicator alone is worth about
  0.63-0.67.
- **Why.** According to the miRBench paper (Bioinformatics 2025, doi 10.1093/bioinformatics/btaf233), negative sites
  are drawn from target clusters of other miRNA families, and the official test set is the sites of chromosome 1. That
  the same site is a positive for one miRNA and a negative for others is our inference, consistent with the numbers
  above [NOTES 2026-12-10, `rf_ABC`; docs/report_vasilis.md, Section 4].
- **Consequence for both approaches.** Any model that can recognise a site (site composition, k-mers of the site, a
  sequence model) can gain on the random validation split for a reason that does not carry over to new sites. The
  site-grouped CV removes this cue: no identical or similar site is in the fitting part [NOTES 2026-12-11, leakage
  check and grouped CV].
- **What has been checked.** The models of Approach A lose nothing under site-grouped or miRNA-grouped CV [NOTES
  2026-12-11, grouped CV]. Approach B trains with early stopping on whole similar-site groups; under site-grouped CV its
  ROC-AUC changes by -0.002 (M1) and +0.003 (M3) compared with the usual folds, so no sign of memorised sites
  [NOTES 2026-12-14, site-grouped results].
- **The official test set shares miRNAs with train, but not sites.** Checked after the test run, so that it could not
  influence any model, against the full official train file (8140 rows, 3933 different sites, 435 miRNAs): of the 1018
  test rows **none (0.00%)** has a site identical to a train site and **5 (0.49%)**
  have a site *similar* to a train site by the rule of `src/grouped_cv.py` (identity > 0.90, shift <= 5 nt, overlap
  >= 45 nt), while **1016 (99.80%)** have a miRNA that train also contains. The 5 similar-site rows are 60% positive
  against 48.57% for the rest — far too few rows to mean anything; the rows with a known miRNA are 48.62% positive,
  and only 2 rows have a new miRNA. Compared with the 6512 fitted rows alone the numbers are 0 identical sites, 3
  similar sites (0.29%) and 1007 known miRNAs (98.92%). Test has 485 different sites and 202 different miRNAs
  [NOTES 2026-12-18, descriptive check]. The test set therefore behaves like the site-grouped CV (new sites) and not
  like the random validation split (75.4% of its rows had a site seen in train), which is why the site-grouped CV is
  the right comparison for Section 6.
- **Not checked:** whether a sequence model uses the "familiar site -> negative" cue [NOTES 2026-12-11,
  validation_seen_sites]; whether the few similar test sites are the same genomic locus, and how the negatives of the
  test set were made [NOTES 2026-12-18].

## 8. How to reproduce

Full instructions are in the [README](README.md) ("Reproduce"). In short: Python 3.12 and
`pip install -r requirements.txt`; `python -m pytest`; `data.get_split()` downloads the train file and makes the shared
split; each model writes `validation_predictions.csv` and `validation_answers.csv`, and `src/evaluate.py` scores them;
the scripts of Approach A (`src.seed_table`, `src.run_trees`, `src.leakage_check`, `src.grouped_cv`,
`src.group_b_parts`, `src.group_c_checks`, `src.validation_seen_sites`, `src.tune_trees`) are listed there in order;
the one-time test run is `python -m src.final_test --confirm`, to be run once, after the models are frozen and with
both members informed [README]. The figures of this report are redrawn from the saved result files with
`python -m src.make_figures`, and the bootstrap intervals of Section 6 with `python -m src.test_confidence`; both read
only files that are already in `results/` and fit nothing [`src/make_figures.py`, `src/test_confidence.py`].

For Approach B, `src/final_test.py` trains M1 and M3 itself, so the one test run above reproduces them. The separate
out-of-fold runs are `python -m mirtar.train --model m1_features_gbm --oof 5 --cv split site` and the same for
`m3_complementarity_cnn` (settings in `configs/models.yaml`, independent evaluator in `mirna_eval/`) [NOTES
2026-12-14]. The `scripts/` and `hpc/` paths of Petros's logs in `docs/` belong to his own repository
`pkogios/mirna-target` and are **not** part of this repository, where the joint `src/final_test.py` does that work;
[docs/report_petros.md](docs/report_petros.md) says the same since its update of 2026-12-21.

## 9. Contributions

From the commits on `main` and `NOTES.md`.

| Work | Who | Source |
|---|---|---|
| Repository structure, collaboration workflow, PR template, agent rules | Vasilis | commits 3351d80, 33955fb, b50037e, 10a2d40; NOTES 2026-11-11 |
| Shared data loader and split, shared evaluator, their tests and README | Vasilis | commits 59fdac3, 9254f71, 57a0392; NOTES 2026-12-09 |
| Approach A: features (groups A, B, C), baselines, logistic regression and random forest experiments | Vasilis | commits 7908de5 to 20b9d07; NOTES 2026-12-10 |
| Leakage check, grouped CV, group B parts, group C checks, validation report by seen / new site | Vasilis | commits c97b3d5 to 06b6bd0; NOTES 2026-12-11 |
| Tuning of random forest and XGBoost, choice and freezing of the final model | Vasilis | commits 9e054d3, 7943b98, a4b27ac; NOTES 2026-12-11 |
| Test-set loader and one-time final test script (protocol fixed before any run) | Vasilis | commits be04d49, fd14a57, 42c14ac, fad69c9; NOTES 2026-12-11 |
| Report section of Approach A; log of the independent read-only review | Vasilis | commit 247390f; NOTES 2026-12-11 |
| Approach B development before the move to this repo | Petros | his repository pkogios/mirna-target (NOTES 2026-12-14) |
| Approach B: `mirtar/` (M1 LightGBM, M2 cross-attention, M3 pair-grid CNN, training, ensembles, site-grouped checks) | Petros | commit b8f39a1; NOTES 2026-12-14 |
| Independent evaluator `mirna_eval/` with a bootstrap over whole miRNAs | Petros | commit 9a1b0a6; NOTES 2026-12-14 |
| Tests of the models and the evaluator; test that the split equals `data.get_split()` | Petros | commit 31b1c80; NOTES 2026-12-14 |
| New requirements, NOTES entry, fixes after the review of PR 11 | Petros | commits 853b373, 43faaa9; NOTES 2026-12-14 |
| Site-grouped CV of M1, M3 and their mean, pre-test NOTES entry, report section of Approach B | Petros | NOTES 2026-12-14; docs/report_petros.md |
| Joint report (skeleton and Approach A parts), `src/final_test.py` extended to the models of both members, and the one test run of 2026-12-18 with its NOTES entries and Sections 6-7 | Vasilis | commits 6408eaf, ce62b9c, 5dc5dc9, 140ed55, 20a9580, abc9b87, bbd3529, 9467f98; NOTES 2026-12-16, 2026-12-17, 2026-12-18 |
| Report section of Approach B, the check that both site-grouped CVs use the same folds, the Approach B cells of Table 1, and the review of the joint test script | Petros | commits 2dd19d3, 8aa754d; review of PR 15, which asked for the wording fix that Vasilis then committed as 8c87e88; NOTES 2026-12-15, 2026-12-17 |
| Independent read-only review of the final report (14 findings) and the fixes it asked for, including `src/test_confidence.py` | Vasilis | NOTES 2026-12-18, review fixes |

## 10. Conclusion

**What we learned.** First, *there is a lot of signal beyond the canonical seed*. The seed rule alone reaches
ROC-AUC 0.6379 on the test set, and 84.8% of the train rows have no canonical match at all (Figure 1); adding
non-canonical seeds and one ungapped alignment score raises the same logistic regression from 0.628 to 0.789 in CV,
and the richer pair descriptions of Approach B gain another 0.06 on the test set. The ordering
rule < the ten A+B features < the pair descriptions of Approach B held in the site-grouped CV, on validation and on
the test set alike [Sections 3, 5, 6].

**What that 0.06 is not.** It is tempting to read it as "a learned representation beats hand-made features", and the
numbers do not support that. The best single model of Approach B on the test set is **M1 (0.8788), which is itself a
hand-made feature model** — 72 features with LightGBM — and it is above the pair-grid CNN M3 (0.8667); their
difference has the bootstrap interval [−0.003, 0.028], so even that ordering is within noise. The likeliest reading
is that M1's features simply describe a pair more richly than our ten A+B columns (pairing searched in every seed
register, pairing along the best diagonal, the longest Watson-Crick stretch), not that the grid representation is
what wins. **We did not test this:** nobody ran M1's features against A+B in the same model, or A+B inside M1, and
Petros's own part lists the same explanation as untested [docs/report_petros.md, Section 4 and Limitations;
`results/test_confidence/paired_differences.csv`].

Second, *the structure of the data decides what a score means*. The same site appears in many rows with opposite
labels, 75.4% of the random validation rows share a site with train, and the single yes/no "site seen in train" would
already give about 0.65-0.67 on validation. A model that recognises sites can therefore look good for a reason that
does not survive on new sites [Section 7].

Third, and following from the second, *the site-grouped CV was the right measure*. It was the one estimate built for
"new sites, known miRNAs", and the official test set turned out to be exactly that: not one test row shares a site
with train, while 98.9% share their miRNA with the rows the models were fitted on (99.8% with the full train file).
No model fell when it moved from the grouped CV to the test set, while the random validation split kept flattering
the wrong things. Fixing the choice rule and each member's main model in `NOTES.md` before the test run is what makes
the test numbers an estimate rather than a selection — with the one exception named in Section 6, that the choice
between the two approaches was written down only afterwards [Sections 6, 7].

**With more time we would:**
- **Finish the error bars.** Section 6 now has both a bootstrap over the test rows and one over whole miRNAs, which
  settle the 0.0007 between `xgb_AB_tuned` and `logreg_AB` (noise), the 0.058 between the two approaches (not noise)
  and the 0.0078 of our main model over M1 alone (noise once miRNAs are resampled). What is still missing is a
  bootstrap over miRNAs **and** sites together, and intervals for the CV and validation numbers, which have none.
- **Test on negatives made a different way.** Every row we ever trained or tested on has miRBench's synthetic
  negatives, so part of what all six models learned may be "real site vs. generated site". Negatives drawn differently,
  or a second dataset, would show how much of the 0.8866 is really about binding.
- **Combine the two approaches instead of comparing them.** M1 and M3 already gain from being averaged (0.8788 and
  0.8667 alone, 0.8866 together), and the two approaches describe a pair in different ways, so a mean over all of
  them, or the group A+B features handed to M1, is the first thing worth trying — fitted and chosen on the
  site-grouped CV, without touching the test set again. How much the two approaches actually disagree on single rows
  was never measured, and that measurement would come first.
