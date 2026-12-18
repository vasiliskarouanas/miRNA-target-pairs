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

*To be filled after the joint test run.*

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
- **Not checked:** whether the official test set shares sites or miRNAs with train [NOTES 2026-12-11, leakage check];
  whether a sequence model uses the "familiar site -> negative" cue [NOTES 2026-12-11, validation_seen_sites].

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
