# Feature-based models: seed and pairing features with logistic regression, random forest and XGBoost

*Author: Vasilis Karouanas. Final version, after the one run on the official test set (2026-12-18) and the
independent review of the report on the same day. Every number has a source in square brackets: a file under
`results/` or a dated entry of `NOTES.md`. CV = 5-fold cross-validation inside the 6512 train rows;
"site-grouped CV" is defined in Section 2. The numbers here are the same numbers as in
[REPORT.md](../REPORT.md); where the joint report rounds differently, this file gives the longer form.*

## 1. Approach

The inputs are only the miRNA sequence (`noncodingRNA`) and the 50-nt target site (`gene`); `Nunique` and all
other columns are never used [README]. From each pair we compute hand-made features in three groups [NOTES 2026-12-10]:

- **A, canonical seed (5 flags).** Whether the site contains an exact canonical seed match of type 8mer, 7mer-m8,
  7mer-A1, 6mer or offset 6mer, anywhere in the 50 nt. These are the canonical seed match types (Bartel 2009); the
  order of their label-1 share in train follows the known order of site efficacy (Grimson et al. 2007; Table 2), which
  also confirms the reverse-complement direction.
- **B, non-canonical seed and pairing beyond the seed (5 columns).** `seed_1mm` / `seed_gu`: a 7-nt window facing
  miRNA nt 8-2 with exactly one mismatch / exactly one G-U wobble and six Watson-Crick pairs. `align_score`: the best
  total pair score (G-C 3, A-U 2, G-U 1, mismatch 0) of the whole miRNA slid along the site **without gaps**, plus
  the seed part (nt 2-8, `align_seed_score`) and the 3' supplementary part (nt 13-16, `align_supp_score`) of that
  placement. The idea is that real interactions can use imperfect seeds and extra pairing outside the seed, in
  particular 3' supplementary pairing around nt 13-16 (Grimson et al. 2007), and that non-canonical interactions are
  frequent in CLASH data (Helwak et al. 2013). Group A cannot see these: in train, 84.8% of all pairs and 72% of the positives (2357 of 3267) have no canonical seed
  match [results/seed_table_train.csv].
- **C, site composition (3 columns, diagnostic only).** GC share, A share and the longest single-letter run of the
  site. C describes the site alone, not the pairing, so it has no direct pairing meaning; it was kept only as a
  diagnostic for site memorization (Section 4). **The main feature set is A+B (10 columns)** [NOTES 2026-12-10, `rf_ABC`].

**Models** [NOTES 2026-12-10, 2026-12-11]: (1) `rule_A_canonical`: probability = label-1 share in train among pairs with
/ without any canonical seed match; (2) logistic regression with sklearn defaults on A (`logreg_A_canonical`) and on A+B
(`logreg_AB`, the 3 score columns standardized per fold); (3) random forest (500 trees, sklearn defaults) on A, A+B,
A+B+C; (4) a lightly tuned random forest and XGBoost on A+B (`rf_AB_tuned`, `xgb_AB_tuned`; random search, 10 and 20
configurations, seed 42).

## 2. Evaluation

- **One shared split and evaluator** with Petros [NOTES 2026-12-09]: 20% of the official train file per label,
  `random_state=42`, as in the course notebook: 8140 rows -> 6512 train / 1628 validation. The evaluator gives 8 metrics
  at threshold 0.5; ROC-AUC and PR-AUC are the main ones. Sanity check: constant and random predictions give
  ROC-AUC 0.5000 and 0.4963.
- **All choices with 5-fold CV inside train** (seed 42, the same folds for every model). Comparisons are paired by fold
  (mean difference, sd of the 5 differences, folds in which a model is better).
- **Validation only for reporting**: each model is fitted once on all train rows and reported once on validation;
  nothing is selected on it (in the tuning a test flips the validation labels and gets the same choice)
  [NOTES 2026-12-11, tuning].
- **Site-grouped CV.** Because sites repeat (Section 4), we also run CV where similar sites form one group
  (StratifiedGroupKFold): two sites are similar if they overlap by at least 45 nt with a shift of at most 5 nt and more
  than 90% equal letters, passed on along chains. The 90% follows the miRBench paper as we read it; the shift and
  overlap limits are our own choices. We also ran identical-site and identical-miRNA grouping. The splits do what they
  say: with site grouping, 0 held-out rows have an identical or similar site in the fitting part, against 4301 / 4402 of
  6512 in the normal CV [results/grouped_cv/overlap.csv]. **The tuning and the final choice used only the site-grouped
  CV**, with a rule fixed before the run: take the best site-grouped CV ROC-AUC, but keep `logreg_AB` if the gain is
  below 0.005 [NOTES 2026-12-11].

## 3. Results

**Table 1.** Main models. CV = mean +- sd over 5 folds; validation = one report on 1628 rows.

| Model | Features | CV ROC-AUC (normal) | CV ROC-AUC (site-grouped) | Val ROC-AUC | Val PR-AUC | Val log loss |
|---|---|---|---|---|---|---|
| `rule_A_canonical` | A | 0.6266 +- 0.0135 | 0.6267 +- 0.0091 | 0.6358 | 0.6286 | 0.612 |
| `logreg_A_canonical` | A | 0.6282 +- 0.0135 | 0.6283 +- 0.0088 | 0.6367 | 0.6365 | 0.611 |
| `logreg_AB` | A+B | 0.7885 +- 0.0135 | 0.7886 +- 0.0055 | 0.7836 | 0.8143 | 0.549 |
| `rf_AB_tuned` | A+B | - | 0.7919 +- 0.0068 | 0.7834 | 0.8109 | 0.549 |
| `xgb_AB_tuned` (final) | A+B | - | 0.7938 +- 0.0074 | 0.7835 | 0.8127 | 0.544 |

Sources: normal CV from `results/<model>/cv_scores.csv` and `results/grouped_cv/summary.csv`; site-grouped CV from
`results/grouped_cv/summary.csv`, `results/group_b_parts/summary.csv` (row "A", the same logistic regression as
`logreg_A_canonical`) and `results/tuning/final_table.csv`; validation from `results/<model>/validation_metrics.json`.
The tuned models were only run with the site-grouped CV.

**Table 2.** Strongest canonical seed match per pair, train only [results/seed_table_train.csv].

| Seed match | Pairs | Share of label 1 |
|---|---|---|
| 8mer | 233 | 99.6% |
| 7mer-m8 | 282 | 97.2% |
| 7mer-A1 | 100 | 90.0% |
| 6mer | 158 | 83.5% |
| offset 6mer | 219 | 83.1% |
| none | 5520 | 42.7% |
| all | 6512 | 50.2% |

**Main conclusion: the features matter more than the model.**

- Adding group B to the same logistic regression raises validation ROC-AUC from 0.64 to 0.78 and CV ROC-AUC from 0.628
  to 0.789 (+0.160, better in 5 of 5 folds) [Table 1; NOTES 2026-12-10, `logreg_AB`]. Most of this comes from
  `align_score` (+0.156 over A); the non-canonical seed flags add +0.039; both hold in the site-grouped CV
  [results/group_b_parts/summary.csv, paired_vs_A.csv].
- On the same A features a random forest is the same as the logistic regression (paired difference -0.0001)
  [results/leakage_check/paired_cv_differences.csv].
- The canonical-seed rule is very precise but finds few positives (validation precision 0.937, recall 0.291)
  [results/rule_A_canonical/validation_metrics.json].
- The default forest on A+B was 0.046 below `logreg_AB` in site-grouped CV (0 of 5 folds better) with validation log loss
  0.944; tuning (shallow trees, larger leaves) closed the gap [results/tuning/final_table.csv].
- **The three best models are practically equivalent.** In site-grouped CV `xgb_AB_tuned` is +0.0052 over `logreg_AB`
  (sd 0.0057, 4 of 5 folds) and `rf_AB_tuned` +0.0032 (sd 0.0042, 4 of 5); on validation their ROC-AUC is 0.7834-0.7836
  [results/tuning/final_table.csv]. By the pre-registered rule `xgb_AB_tuned` is the final model
  [results/tuning/choice.json], but only just (0.0052 against the 0.005 threshold).

## 4. Data structure and leakage

**Sites repeat, and their labels are structured.** Train has 3598 different sites; 75.2% of the rows share their site
with another row [results/leakage_check/identity.csv]. Using the label share of the other rows with the same site as a
predictor gives a leave-one-out ROC-AUC of 0.109 (0.484 with shuffled labels): rows with the same site tend to have the
**opposite** label. In validation, rows whose site also occurs in train are only 39-41% positive, while rows with a new
site are 84% positive (exact / similar definition; 1227 / 1263 vs 401 / 365 rows)
[results/validation_seen_sites/slices.csv]. The yes/no "site is in train" alone would give a validation ROC-AUC of
0.667 with the exact definition and 0.650 with the similar one (computed by hand from the counts of that file:
(sensitivity + specificity) / 2) [NOTES 2026-12-11, validation_seen_sites]. Petros's part reports 0.647 / 0.632 for
the same indicator, because he measures it against the rows his models actually fit, which exclude their 10% stopping
set [docs/report_petros.md, Table 3; REPORT.md, Section 7].

**What the miRBench paper says and what we infer.** According to the miRBench paper (Bioinformatics 2025, doi
10.1093/bioinformatics/btaf233), negative sites are drawn from target clusters of other miRNA families, each family
keeps the same share in both classes, and the official test set is the sites of chromosome 1. That the same site is
then a positive for one miRNA and a negative for others is **our inference**, consistent with the numbers above
[NOTES 2026-12-10, `rf_ABC`; 2026-12-11, leakage check]. A consequence: the random validation split shares about three
quarters of its sites with train, so a model that can recognise sites could gain on validation for a reason that does
not carry over to new sites.

**Group C alone is memorization.** A forest on C alone scores *below* chance in normal CV (ROC-AUC 0.3985; shuffled
labels 0.4902), and goes to chance when no similar site is in the fitting part (site-grouped 0.5074; shuffled 0.4831)
[results/group_c_checks/c_alone.csv]. So C names the site, and the site predicts the opposite label; the composition of
a new site says nothing on its own.

**The main results hold under grouped CV.** `rule_A_canonical`, `logreg_AB`, `rf_AB` and `rf_ABC` lose nothing when
held-out rows have new sites or new miRNAs: the largest change from the normal CV is 0.0053, inside the fold sd, and
the order of the models is the same in all four schemes [results/grouped_cv/summary.csv]. In validation neither
`logreg_AB` nor `rf_ABC` scores higher on rows with a seen site than on new sites (it is the other way round)
[results/validation_seen_sites/slices.csv].

**Leakage check script.** `src/leakage_check.py` measures this on train only, with shuffled-label controls and
tests on hand-made tables where the expected value is exactly 0, 1 or about 0.5; it reproduces the earlier throwaway
numbers exactly [NOTES 2026-12-11, leakage check].

**Independent read-only review.** A separate read-only review of the code and the repository found no test-set file on
disk or in git, only the 3 allowed columns read, 0 shared pairs and 0 shared `sample_id` between train and validation,
no leakage across folds (fitting, scaler, rule), no code that selects anything on validation, and no feature built from
labels. Its only finding was the repetition of sites, which was already known (above) [NOTES 2026-12-11, independent
review].

## 5. Limitations

- **Ungapped alignment.** `align_score` slides the miRNA without gaps, so bulged pairings are missed. It also gives
  G-C more than A-U; `align_score` correlates with site GC in both classes (positives: Pearson 0.254, Spearman 0.267;
  negatives: Pearson 0.327, Spearman 0.315),
  and adding `site_gc` to `logreg_AB` gives +0.004 ROC-AUC (5 of 5 folds) with a negative coefficient
  [results/group_c_checks/gc_correlation.csv, logreg_gc_paired.csv, logreg_gc_coefficients.csv]. This fits a GC bias
  but does not prove it. Why `align_score` works (real pairing beyond the seed, or how the negatives were made) was not
  tested.
- **Unexplained gain of C in the forest.** `rf_ABC` is +0.039 over `rf_AB` even in site-grouped CV (5 of 5 folds)
  [results/grouped_cv/paired_differences.csv], so it is not site memorization; the GC correction explains at most about
  a tenth of it [NOTES 2026-12-11, group C checks]. The rest is unexplained.
- **Marginal win of XGBoost.** +0.0052 over `logreg_AB` is smaller than the sd of the paired differences (0.0057), it is
  the best of 20 configurations chosen on the same folds (optimistic, no nested CV), and on validation it is not better
  in ROC-AUC or PR-AUC [results/tuning/final_table.csv]. With other folds the choice could have gone to `logreg_AB`.
- **One seed and one set of folds** (seed 42) for everything [NOTES 2026-12-11, tuning].
- **Our site similarity** may differ from the paper's 90% criterion (tool and gaps not checked); miRNAs were grouped by
  identical sequence, not by family [NOTES 2026-12-11, grouped CV].
- Whether the official test set shares sites or miRNAs with train was not checked before the test run; it was checked
  afterwards (Section 6).
- **No confidence interval was computed for any CV or validation number here.** Only the test numbers have one
  (Section 6), and even that one resamples rows, not whole miRNAs [`src/test_confidence.py`].

## 6. Test results

The protocol was fixed in advance [NOTES 2026-12-11, test-loader]: `xgb_AB_tuned` as the main model, `logreg_AB` and
`rule_A_canonical` as references, each fitted only on the 6512 train rows, the test set run once. It was run once, on
2026-12-18, inside the joint run of `python -m src.final_test --confirm` on my computer, with Petros informed
beforehand and both members' models frozen; nothing was changed afterwards [NOTES 2026-12-18].

**Table 3.** My three models on the official test set (1018 rows, 495 label 1, threshold 0.5), numbers exactly as
they came out [`results/<model>/test_metrics.json`].

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Log loss |
|---|---|---|---|---|---|---|---|
| `xgb_AB_tuned` (final) | 0.8283 | 0.8406 | 0.7475 | 0.7975 | 0.6444 | 0.7128 | 0.5070 |
| `logreg_AB` (reference) | 0.8276 | 0.8373 | 0.7505 | 0.7849 | 0.6707 | 0.7233 | 0.5088 |
| `rule_A_canonical` (reference) | 0.6379 | 0.6189 | 0.6473 | 0.9359 | 0.2949 | 0.4485 | 0.6092 |

**Table 4.** The same ROC-AUC next to the two earlier measures (PR-AUC in brackets).

| Model | Site-grouped CV (mean ± sd of 5 folds) | Validation | Test |
|---|---|---|---|
| `xgb_AB_tuned` | 0.7938 ± 0.0074 (0.8272 ± 0.0064) | 0.7835 (0.8127) | 0.8283 (0.8406) |
| `logreg_AB` | 0.7886 ± 0.0055 (0.8227 ± 0.0033) | 0.7836 (0.8143) | 0.8276 (0.8373) |
| `rule_A_canonical` | 0.6267 ± 0.0091 (0.6176 ± 0.0121) | 0.6358 (0.6286) | 0.6379 (0.6189) |

**What the test run says about my part.**

- **The pre-registered choice made no practical difference.** The rule picked `xgb_AB_tuned` over `logreg_AB` on
  +0.0052 in site-grouped CV; on the test set the two differ by +0.0007 ROC-AUC, with a paired bootstrap interval
  of [-0.0076, 0.0090] around that difference ([-0.0083, 0.0089] when whole miRNAs are resampled, p = 0.86), so they
  are indistinguishable here. `logreg_AB` is in fact slightly
  better on accuracy, recall and F1. This is exactly the limitation written down in Section 5 before the test run,
  and it is the clearest confirmation of the main finding of this part: **the features matter, the model family
  hardly does** [`results/test_confidence/paired_differences.csv`; REPORT.md, Section 6].
- **The seed rule keeps its one property.** Precision 0.9359 at recall 0.2949: a canonical seed match is still
  almost a guarantee of a true pair, it just misses 70% of them.
- **Both feature models score higher on the test set than in their site-grouped CV** (+0.035 and +0.039). Two
  untested explanations: a final model is fitted on all 6512 rows while a CV model sees 4/5 of them, and a single
  test ROC-AUC on 1018 rows carries about ±0.025 over rows and ±0.031 over whole miRNAs (intervals [0.8022, 0.8528]
  and [0.795, 0.856] for `xgb_AB_tuned`), which is of the same size as the difference
  [`results/test_confidence/scores.csv`, `results/test_confidence/mirna_cluster/ref_xgb/comparison.csv`].
- **My part is clearly below Petros's** (0.8283 against 0.8866 for the mean of M1 and M3; interval of the difference
  [0.038, 0.079], so not noise). The likeliest reason is that his M1 describes a pair with richer hand-made features
  than my ten A+B columns, not that a learned representation beats hand-made features — his M1 (hand-made features)
  is above his M3 (CNN) on the test set. This was not tested; see REPORT.md, Section 10.
- **New sites, known miRNAs.** The check made after the test run: no test row has a site identical to a train site,
  5 of 1018 have a similar one, and 98.92% have a miRNA that the 6512 fitted rows also contain (99.80% against the
  full train file). So the test set is the situation the site-grouped CV was built for, and `rule_A_canonical`,
  `logreg_AB` and `xgb_AB_tuned` did not fall when they moved from one to the other [NOTES 2026-12-18, descriptive
  check].
- **Still open:** everything in Section 5 stays open. The test run did not test why `align_score` works, did not
  explain the gain of group C in the forest, and used the same single seed and the same folds as everything else.

## References

- Bartel DP (2009). MicroRNAs: target recognition and regulatory functions. *Cell* 136:215-233.
- Grimson A, Farh KK, Johnston WK, Garrett-Engele P, Lim LP, Bartel DP (2007). MicroRNA targeting specificity in
  mammals: determinants beyond seed pairing. *Mol Cell* 27:91-105.
- Helwak A, Kudla G, Dudnakova T, Tollervey D (2013). Mapping the human miRNA interactome by CLASH reveals frequent
  noncanonical binding. *Cell* 153:654-665.
- miRBench paper: *Bioinformatics* 2025, doi 10.1093/bioinformatics/btaf233.
