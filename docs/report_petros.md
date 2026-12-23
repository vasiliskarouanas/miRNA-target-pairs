# Pairing-based models for miRNA-target prediction: gradient boosting on features, a cross-attention network and a base-pair-grid CNN

*Author: Petros Kogios. Individual part of the group report. Every number has a source in square brackets:
an experiment (E1-E9) of `docs/petros_experiments.md`, a decision (D1-D13) of `docs/petros_decisions.md`, or a file under
`results/`. CV = 5-fold cross-validation inside the 6,512 training rows. All scores are ROC-AUC on the 1,628
validation rows unless stated. The official test set was used once, on 2026-12-18, in the joint run (Section 5).*

## 1. Approach

The inputs are only the miRNA sequence (`noncodingRNA`) and the 50-nt target site (`gene`); `Nunique` and all other
columns are never read [README, D5]. The three models differ in how much biology they are told in advance [D1]:

| | Model | What it sees | Idea |
|---|---|---|---|
| M1 | `m1_features_gbm` | 72 hand-made features | Seed matches (8mer, 7mer-m8, 7mer-A1, 6mer, offset 6mer, searched in every register where they fit, D12), pairing beyond the seed, longest Watson-Crick stretch anywhere, composition; LightGBM. Interpretable. |
| M3 | `m3_complementarity_cnn` | grid of pair types | The target is reversed so that a duplex lies on a diagonal (D2). Each cell is G:C, A:U, G:U wobble or mismatch (D3), plus a channel with the miRNA position. Small residual CNN (32 channels, dilations 1-2-1). It is not told where the seed is. |
| M2 | `m2_cross_attention` | two token sequences | miRNA and target attend to each other; attention is biased by a small convolution over the pair-type grid. |

**Main model: the plain mean of the M1 and M3 probabilities** (`ensemble_mean_m1m3`), with no fitted weights.
M1, M2 and M3 alone are reference models. The choice was suggested by validation scores and then re-checked
inside the training part (Section 3, [D13, E6, E8]). It was named before the test run [NOTES 2026-12-14].

Two design choices come from the data. First, the 20% validation split is the one of the course example
(same rows), and we also report a `group` split where no miRNA seed family (nt 2-8) is on both sides, because
188 families occur on both sides of the required split [D5]. Second, models that see only one sequence
(`mirna_only`, `target_only`, `kmer_logistic`) are run to look for a shortcut in the synthetic negatives [D6].

## 2. Evaluation

- **Independent evaluator** `mirna_eval`: it reads only `sample_id,probability` and `sample_id,label`, imports
  nothing from the models and rejects incomplete, duplicated or out-of-range files [D4]. It gives ROC-AUC, average
  precision, log loss, Brier score, calibration and thresholded metrics. Confidence intervals and paired tests resample
  **whole miRNAs**, because 93% of validation rows share their miRNA with another validation row [E8, E6].
- **Nothing is chosen on validation by the models.** Early stopping uses an inner 10% stopping set made of whole
  groups of similar sites, so it does not reward recognising sites [D10]. Ensemble weights are not fitted (plain mean;
  the stack is a reference) [D8]. No hyperparameter search was run: all settings are first guesses [D13].
- **What validation *was* used for**, stated in [D13]: looking at scores while redesigning M2, suggesting the mean
  of M1 and M3, and the thresholds of the validation reports. So validation scores are not a clean estimate of the
  final score. For the final test the threshold is fixed at 0.5 and the main model is named before the run [D7, D9].
- **Does a model gain from recognising target sites?** The same site is a positive for one miRNA and a negative for
  others, so a model that recognises sites could win on a random validation split and lose on new sites. We check
  with 5-fold out-of-fold predictions inside the training part, once with the usual folds and once with site-grouped
  folds (Vasilis's rule and code, copied into `mirtar/sites.py`). The rule, fixed before the run: a drop of more than
  0.02 means site memorisation [D11, E8]. This is a practical rule, not a statistical test.
- **Tests and reviews.** The automated tests of my part (evaluator, features at both ends of the target, training,
  prediction, the guard that refuses official test samples without `--allow-test`) are in `tests/`; the whole suite of
  this repository had 530 passing tests when the joint test run was prepared [`tests/`; NOTES 2026-12-16]. The code went through three rounds of independent review; the issues found
  (early stopping on validation, a missed seed register, edge cases in the bootstrap) were fixed and the affected
  results re-run [E7, D10, D12].

## 3. Results

**Table 1.** Validation ROC-AUC, model seed 0, 95% interval from the miRNA cluster bootstrap [E2-E6, `results/<split>/comparison`].

| Model | stratified | group |
|---|---|---|
| **mean of M1 and M3 (main)** | **0.8725** [0.852, 0.890] | 0.8534 [0.810, 0.889] |
| stack of M1 and M3 (reference) | 0.8728 | 0.8535 |
| M1 | 0.8675 [0.848, 0.884] | 0.8482 [0.804, 0.883] |
| M3 | 0.8596 [0.837, 0.879] | 0.8374 [0.793, 0.876] |
| course example CNN (our re-implementation) | 0.8012 [0.779, 0.824] | 0.7535 |
| M2 | 0.7546 [0.725, 0.780] | not run |
| `seed_rule` (nothing learned) | 0.7377 | 0.7592 |
| M1, composition features only | 0.7113 | 0.6996 |
| `mirna_only` / `target_only` / `kmer_logistic` | 0.438 / 0.476 / 0.451 | 0.500 / 0.351 / - |

These numbers and intervals come from my own repository, with its own library versions, and they are exploratory
(validation was used for design choices, Section 2). The numbers that this repository reproduces are those of the dry
run of `src/final_test.py` (6,512 train rows, 4 torch threads, model seed 0): ROC-AUC 0.8762 for the mean of M1 and
M3, 0.8674 for M1 and 0.8585 for M3; PR-AUC 0.8867 / 0.8804 / 0.8706
[`results/petros_dryrun_validation/`; NOTES 2026-12-17]. `REPORT.md` uses these. The differences to the table above
are at most 0.004 and inside the seed noise [E9].

**What the results say**

- **The pairing models beat the example and the seed rule clearly.** Only 22% of training positives have a canonical
  6-mer seed match, which is why a seed rule is precise but misses most positives [E2]. M1 and M3 reach 0.87 and 0.86;
  the example network gets 0.80.
- **No sign of a shortcut in a single sequence.** `mirna_only` and `target_only` are at or below chance. The negatives
  reuse targets that are positives for other miRNAs (82% of validation negatives), so a model that memorises "this
  target binds" is wrong on purpose [E1].
- **The mean is clearly better than M3, but only marginally better than M1.** On validation: mean minus M3 +0.013
  [0.008, 0.019], p <= 0.002; mean minus M1 +0.005 [-0.001, 0.010], p = 0.09 (group: +0.005, p = 0.18). The gap to M1
  cannot be told apart from noise. The paired tests are descriptive (the main model was named after seeing scores;
  44 p-values without correction) [E6, D13].
- **The case for the mean rests on cross-validation inside the training part.** Out-of-fold ROC-AUC: M1 0.855,
  M3 0.858, mean 0.868, and the mean beats both in all 5 folds, with usual and with site-grouped folds (by 0.003-0.021
  per fold). These out-of-fold numbers also served for the choice, so they are not an independent estimate [E8].
- **No evidence that M1 or M3 gain from recognising sites.** Drop from usual to site-grouped folds: M1 -0.002,
  M3 0.003, mean 0.000 (rule: 0.02). On validation, rows with a site seen in fitting score 0.866 (mean) against 0.888
  for new sites. The yes/no "new site" alone gives 0.632, so a model using it would be visible on seen sites [E8].
  This points the same way twice but does not rule out a shortcut: five folds with sd about 0.01 can hardly see a drop
  below 0.02.
- **What drives M1.** Dropping the `seed_` and `site_` feature groups changes nothing (0.866 against 0.867); the
  pairing along the best diagonal and the longest Watson-Crick stretch carry the score (SHAP by group: glob 1.70,
  composition 0.58, seed 0.34). This is not a seed-free model and does not show that seeds are unimportant [E3].
  Saliency of M3 peaks at miRNA positions 6-7 although the seed position is never given; it describes one trained
  network and is not a test of what it knows [E4].
- **Seed noise is small.** Five M1 seeds: 0.8658 (sd 0.0011); three M3 seeds: 0.8591 (sd 0.0023); the mean of three
  seeds: 0.8716 (sd 0.0018). Seed 0, used in the tables, is the best of the five M1 seeds [E9].
- **Early stopping on validation had flattered the neural models** by 0.01-0.02 (M3 0.871 before, 0.860 after) [E7].

**Table 2.** Site-grouped out-of-fold predictions on the 6,512 training rows, scored with the shared `src/evaluate.py`
(threshold 0.5) [`results/petros_site_grouped_cv/summary.csv`]. Every row is predicted by a model that did not see its
site (similar sites are in the same fold). The mean is the average of the two out-of-fold probabilities.

| Model | ROC-AUC | PR-AUC | Accuracy | F1 |
|---|---|---|---|---|
| M1 | 0.857 | 0.876 | 0.779 | 0.768 |
| M3 | 0.854 | 0.871 | 0.780 | 0.773 |
| **mean of M1 and M3** | **0.867** | **0.885** | **0.792** | **0.784** |

**Table 3.** Validation ROC-AUC by whether the row's site (similar sites) also occurs in the rows the models were fitted
on [`results/petros_site_grouped_cv/validation_slices.csv`]. A report only: the new-site slice is small and its rows
are not independent.

| Model | seen site (1,122 rows, 41% positive) | new site (506 rows, 71% positive) |
|---|---|---|
| M1 | 0.864 | 0.877 |
| M3 | 0.850 | 0.884 |
| mean of M1 and M3 | 0.866 | 0.888 |

The models do not score worse on new sites. The share of positives differs a lot between the two slices (the yes/no
"new site" alone gives ROC-AUC 0.632), so the two columns are not a clean comparison.

## 4. Limitations

- **The main model is not clearly better than M1 alone.** The advantage on validation is within noise; the argument
  for the mean is the cross-validation inside train, which was also used to choose it [E6, E8].
- **M2 is weak (0.755) and we do not know why.** Its stopping loss is lowest at epoch 10 and rises afterwards while
  the training loss still falls. Optimisation, capacity and early overfitting are all possible. Two redesigns did not
  help. It has one seed, no `group` run, no out-of-fold predictions and no saved model [E5].
- **No hyperparameter search and no refit on train + validation.** All settings are first guesses, and the final
  models see 10% fewer rows because of the stopping set [D10, D13]. Scores could probably be raised, and the
  advantage of the mean over M1 might change with tuned models.
- **Seeds and clusters.** M3 on `group` and M2 have one seed only. The bootstrap resamples miRNAs, not miRNAs and
  sites together [E9, E8].
- **The synthetic negatives.** Whatever the models learn is learned against negatives built from other miRNA
  families' targets; performance on real unbound sites is not measured. The official test set shares practically no
  site with train (0 of 1,018 rows have the same site, 5 a similar one), but 99.8% of its rows have a miRNA that is
  also in train [NOTES 2026-12-18].
- **Our M1 scores 0.87 on the shared validation split while Vasilis's best model scores 0.78; on the test set the
  gap is smaller but remains (0.8788 against 0.8283).** Both use the same split and the same three input columns.
  Site memorisation does not explain the gap (Tables 2 and 3), and the test set, which shares no site with train,
  shows a gap as well. A possible
  reason is the richer pairing features of M1 (best diagonal, pairing beyond the seed), but this was not tested.
- `hpc/` (SLURM template) was never run.

## 5. Test results

The official test set was evaluated **once**, on 2026-12-18, in the joint run of `python -m src.final_test --confirm`,
which Vasilis ran on his computer. Every model was fitted only on the 6,512 train rows (M1 and M3 keep 676 of them back
as the stopping set), with threshold 0.5 and model seed 0, and nothing was changed after the results [NOTES 2026-12-18].
My models were fixed before the run [NOTES 2026-12-14]. They were trained again inside `src/final_test.py` and not
loaded from saved files; the dry run showed that this is reproducible bit by bit [NOTES 2026-12-17]. The test set has
1,018 rows, 48.6% of them positive.

**Table 4.** Test scores of my models, and `xgb_AB_tuned` of Vasilis for comparison. The 95% interval of ROC-AUC resamples
whole miRNAs (202 clusters) [point estimates: `results/<model>/test_metrics.json`; intervals:
`results/test_confidence/mirna_cluster/`; NOTES 2026-12-18].

| Model | ROC-AUC [95%] | PR-AUC | Accuracy | F1 | Log loss |
|---|---|---|---|---|---|
| **mean of M1 and M3 (main)** | **0.8866** [0.859, 0.909] | **0.8929** | 0.8055 | 0.7967 | **0.4249** |
| M1 | 0.8788 [0.853, 0.901] | 0.8861 | **0.8114** | **0.7979** | 0.4314 |
| M3 | 0.8667 [0.835, 0.893] | 0.8745 | 0.7760 | 0.7683 | 0.4558 |
| `xgb_AB_tuned` (Vasilis) | 0.8283 [0.795, 0.856] | 0.8406 | 0.7475 | 0.7128 | 0.5070 |

**What the test says**

- **The ranking is the same as in the site-grouped CV and on validation:** the mean of M1 and M3, then M1, then M3.
  The mean is about 0.058 ROC-AUC above `xgb_AB_tuned` (+0.0584 [0.039, 0.079], p = 0.0002, resampling miRNAs).
- **The test does not decide between the mean and M1.** Mean minus M1 is +0.0078 [-0.0005, +0.0154], p = 0.06, and M1 on
  its own has the better accuracy and F1. The case for the mean is the cross-validation inside train, where it beats M1
  and M3 in 5 of 5 folds [E8]; M1 alone is a simpler alternative of comparable quality.
- **It does not say which representation is better either.** M1 minus M3 is +0.0121 [-0.0028, +0.0304], p = 0.12.
- **The test set looks like the site-grouped CV, not like the random validation split:** no row has the same site as a
  train row [NOTES 2026-12-18]. So the worry that M1 and M3 only recognise sites does not apply to these numbers, and
  all scores are higher than the site-grouped CV (0.8866 against 0.8675 for the mean). Two untested reasons are that the
  final models are fitted on more rows than a CV model and that 1,018 rows give an uncertainty of about 0.02.
- **What is not pre-registered:** the main model of my part was named before the run; the choice of the mean of M1 and M3
  as the final predictor of the team, over `xgb_AB_tuned`, was not fixed in advance (`REPORT.md`, Section 6).
- The intervals resample miRNAs, not miRNAs and sites together. They were computed with `mirna_eval`, which gives
  exactly the same point estimates as `src/evaluate.py` [NOTES 2026-12-18].

## 6. Contribution

*Petros Kogios (this part):* the three models and their feature, pairing and splitting code; the independent
evaluator; the shortcut checks and the site-memorisation check; the ensemble; the tests; the experiment log and decision
log. Reviewed by independent AI reviewers over three rounds; their findings were fixed by me
and are listed in `docs/petros_experiments.md` (E7) and `docs/petros_decisions.md` (D10-D13).

*Vasilis Karouanas:* see Section 9 of `REPORT.md`. He also ran the official test run and computed the intervals over
miRNAs with my evaluator.

*Where the code is:* the code, evaluator and tests of my part are in this repository (PR 10 and 11, approved and merged
by Vasilis). The full history, experiments and decisions of my part are also in the public repository
`pkogios/mirna-target`. In this repository I added the site-grouped out-of-fold results (`results/petros_site_grouped_cv/`)
and copies of the experiment and decision logs (`docs/petros_*.md`).

## References

- Bartel DP (2009). MicroRNAs: target recognition and regulatory functions. *Cell* 136:215-233.
- Grimson A, Farh KK, Johnston WK, Garrett-Engele P, Lim LP, Bartel DP (2007). MicroRNA targeting specificity in
  mammals: determinants beyond seed pairing. *Mol Cell* 27:91-105.
- Helwak A, Kudla G, Dudnakova T, Tollervey D (2013). Mapping the human miRNA interactome by CLASH reveals frequent
  noncanonical binding. *Cell* 153:654-665.
- AGO2 CLASH data of Hejret et al. (2023), as distributed in the miRBench benchmark (*Bioinformatics* 2025,
  doi 10.1093/bioinformatics/btaf233).
