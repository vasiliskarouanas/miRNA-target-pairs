# Prediction of miRNA–target-site pairs: joint report

*Authors: Vasilis Karouanas, Petros Kogios. SKELETON / DRAFT. Every statement has a source in square brackets: a file
of the repository or a dated entry of `NOTES.md`.*

## 1. Task and data

- **Task.** Predict whether a miRNA binds a 50-nt target site, on the Hejret 2023 dataset (miRBench
  `AGO2_CLASH_Hejret2023`, [Zenodo 20540907](https://zenodo.org/records/20540907)). Group project for ML Course 2026
  (Exercise 10); the starting point is the course example, a 2D CNN (`exercise_10.ipynb`) [README].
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
  - **the test set is touched once, together, after the models are frozen**, and never used for tuning;
  - **validation is for reporting only**: nothing is selected on it;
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
same numbers are in `results/grouped_cv/summary.csv`, scheme `site`), and the validation cells come from
`results/<model>/validation_metrics.json` [NOTES 2026-12-11, tuning].

## 6. Test results

The official test set was evaluated **once**, on 2026-12-18, after both members had frozen their models (entries of
2026-12-11 and 2026-12-14) and after Petros had been informed: one run of `python -m src.final_test --confirm`, which
fits all six models on the same 6512 train rows and scores every one of them with the shared `src/evaluate.py
--allow-test`. The md5 of the downloaded file matched the md5 in `src/data.py`, the check "no (`noncodingRNA`, `gene`)
pair of the test table is also in train" passed, and no miRNA was shorter than 8 nt. The whole run took 454 s with
torch threads fixed at 4. **Nothing was changed after the results** [NOTES 2026-12-18].

The test table has **1018 rows, 495 of them label 1 (48.62%)** — the same counts the miRBench paper reports for this
test set (paper as read by Vasilis) [NOTES 2026-12-18].

**Table 2.** All six models on the official test set (1018 rows, threshold 0.5), numbers exactly as they came out.
Source: `results/<model>/test_metrics.json`.

| Model | Approach | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Log loss |
|---|---|---|---|---|---|---|---|---|
| mean of `m1_features_gbm` and `m3_complementarity_cnn` (main) | B | **0.8866** | **0.8929** | 0.8055 | 0.8100 | 0.7838 | 0.7967 | **0.4249** |
| `m1_features_gbm` (reference) | B | 0.8788 | 0.8861 | **0.8114** | 0.8330 | 0.7657 | **0.7979** | 0.4314 |
| `m3_complementarity_cnn` (reference) | B | 0.8667 | 0.8745 | 0.7760 | 0.7730 | 0.7636 | 0.7683 | 0.4558 |
| `xgb_AB_tuned` (final, Approach A) | A | 0.8283 | 0.8406 | 0.7475 | 0.7975 | 0.6444 | 0.7128 | 0.5070 |
| `logreg_AB` (reference) | A | 0.8276 | 0.8373 | 0.7505 | 0.7849 | 0.6707 | 0.7233 | 0.5088 |
| `rule_A_canonical` (reference) | A | 0.6379 | 0.6189 | 0.6473 | **0.9359** | 0.2949 | 0.4485 | 0.6092 |

**Table 3.** The same ROC-AUC next to the two earlier measures (PR-AUC in brackets). The CV column is **not the same
quantity** for the two approaches — see the note under Table 1.

| Model | Site-grouped CV (mean ± sd of the 5 folds) | Validation | Test |
|---|---|---|---|
| mean of M1 and M3 (main, B) | 0.8675 ± 0.0086 (0.8857) | 0.8762 (0.8867) exploratory | 0.8866 (0.8929) |
| `m1_features_gbm` (B) | 0.8570 ± 0.0104 (0.8760) | 0.8674 (0.8804) exploratory | 0.8788 (0.8861) |
| `m3_complementarity_cnn` (B) | 0.8554 ± 0.0083 (0.8725) | 0.8585 (0.8706) exploratory | 0.8667 (0.8745) |
| `xgb_AB_tuned` (final, A) | 0.7938 ± 0.0074 (0.8272 ± 0.0064) | 0.7835 (0.8127) | 0.8283 (0.8406) |
| `logreg_AB` (A) | 0.7886 ± 0.0055 (0.8227 ± 0.0033) | 0.7836 (0.8143) | 0.8276 (0.8373) |
| `rule_A_canonical` (A) | 0.6267 ± 0.0091 (0.6176 ± 0.0121) | 0.6358 (0.6286) | 0.6379 (0.6189) |

Scoring all 6512 out-of-fold predictions of Approach B at once, instead of averaging the 5 folds, gives ROC-AUC
0.8671 / 0.8569 / 0.8540 and the full set of metrics (`results/petros_site_grouped_cv/summary.csv`); for Approach A
only the per-fold ROC-AUC and PR-AUC exist (`results/tuning/cv_scores.csv`, `results/grouped_cv/summary.csv`), which
is why the CV column has no accuracy, precision, recall or log loss for either approach [NOTES 2026-12-14,
2026-12-11].

**The ranking is the same in all three measures.** Site-grouped CV, validation and test all put the mean of M1 and M3
first, then M1, then M3, then `xgb_AB_tuned` and `logreg_AB` almost on top of each other, and the canonical-seed rule
far below. This is the most robust conclusion of the project: it does not depend on which of the three estimates one
trusts. On the test set the pair-grid models of Approach B are about 0.06 ROC-AUC above the feature models of
Approach A (0.8866 vs 0.8283), and their log loss is clearly better (0.4249 vs 0.5070), so they are better calibrated
at threshold 0.5 as well. Approach A keeps one property the others do not: the seed rule has precision 0.9359 at
recall 0.2949, i.e. a canonical seed match is still almost a guarantee of a true pair, it just misses 70% of them.

**Every model scored higher on the test set than in its site-grouped CV** (`xgb_AB_tuned` 0.8283 vs 0.7938, the mean of
M1 and M3 0.8866 vs 0.8675; only `rule_A_canonical` is roughly flat, 0.6379 vs 0.6267). Two explanations, neither of
which we tested: (i) the models evaluated here are fitted on all 6512 train rows, while a CV model is fitted on only
4/5 of them and predicts the held-out fifth, which systematically favours the final models; (ii) the test set has only
1018 rows, so the uncertainty of a test ROC-AUC is roughly ±0.025 — a rough order of magnitude for a sample of this
size, **not a computed confidence interval**, and the test rows are not independent (sites and miRNAs repeat), which
would widen it further. Differences of this size between the CV and the test column therefore say little; the ranking,
which is stable across all three, says much more. Against the random validation split the picture is less uniform:
Approach A gains clearly (0.7835 → 0.8283) while Approach B gains less (0.8762 → 0.8866), but Petros's validation
numbers are exploratory (see the note under Table 1), so that comparison should not be pushed.

**The pre-registered choice inside Approach A made no practical difference.** The rule fixed before the tuning run
picked `xgb_AB_tuned` over `logreg_AB` because it was +0.0052 better in site-grouped CV, just above the 0.005
threshold [NOTES 2026-12-11]. On the test set the same two models differ by +0.0007 ROC-AUC (0.8283 vs 0.8276), and
`logreg_AB` is in fact slightly better on accuracy, recall and F1. The rule was worth having because it was fixed in
advance, but a lightly tuned XGBoost bought nothing over plain logistic regression on the same ten features — which
repeats the main finding of Approach A, that the features matter and the model family hardly does.

**No drop on new sites.** The official test set is the sites of chromosome 1, and our own check (Section 7) confirms
that not one test row has a site identical to a train site, while 99.8% have a miRNA that train also contains. The
test numbers are therefore an estimate for *known miRNAs on new sites*, which is exactly what the site-grouped CV was
built to imitate — and no model fell when it moved from one to the other. Two things this does **not** show: it says
nothing about unseen miRNAs (only 2 test rows have one), and both approaches were only ever trained and tested on
negatives generated the same way, so a part of what all six models learned may be the difference between real sites
and miRBench's synthetic negatives rather than binding itself [NOTES 2026-12-18; Section 7].

## 7. Data structure and limitations (both approaches)

- **Sites repeat.** Train has 3598 different sites; 75.2% of the rows share their site with another row, and 98.8%
  share their miRNA [NOTES 2026-12-11, leakage check].
- **Rows with the same site tend to have the opposite label.** The label share of the other rows with the same site,
  used as a predictor, gives a leave-one-out ROC-AUC of 0.109 (0.484 with shuffled labels); for the miRNA 0.347 (0.499)
  [NOTES 2026-12-11, leakage check].
- **The random validation split shares most sites with train.** 75.4% of the validation rows have a site that also
  occurs in train. Rows with a site in train are 39-41% positive, rows with a new site 84%; the yes/no "site is in
  train" alone would give a validation ROC-AUC of about 0.65-0.67 [NOTES 2026-12-11, leakage check and
  validation_seen_sites].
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
the one-time test run is `python -m src.final_test --confirm`, to be run only together, after the models are frozen
[README]. The commands for Approach B
(`python -m mirtar.train --model m1_features_gbm --oof 5 --cv split site`, the same for `m3_complementarity_cnn`; settings
in `configs/models.yaml`; evaluator `mirna_eval/`) are in [docs/report_petros.md](docs/report_petros.md) and NOTES 2026-12-14.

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
| New requirements, NOTES entry, fixes after review | Petros | commits 853b373, 43faaa9; NOTES 2026-12-14 |
| Site-grouped CV of M1, M3 and their mean, pre-test NOTES entry, report section of Approach B | Petros | NOTES 2026-12-14; docs/report_petros.md |
| Joint test run, comparison and this report | Both | *to be done* |
