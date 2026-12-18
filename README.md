# miRNA-target-pairs

Prediction of miRNA–target-site binding pairs on the Hejret 2023 dataset
(miRBench `AGO2_CLASH_Hejret2023`, [Zenodo 20540907](https://zenodo.org/records/20540907)).
Group project for ML Course 2026 (Exercise 10), by two students.

Starting point: the course example (2D CNN),
[exercise_10.ipynb](https://github.com/palexiou/ML_Course_2026/blob/main/exercise_10.ipynb).
Our goal is to compare **different representations and models** (Random Forest / XGBoost, 1D CNN, 2D CNN variants)
with one shared evaluation system.

## Data
- Inputs: `noncodingRNA` (miRNA), `gene` (50-nt target site). Label: `label` (1 = observed pair, 0 = synthetic negative).
- **Never use other columns (especially `Nunique`) – it leaks the label.**
- 20% of the official training file is the validation set: `groupby('label').sample(frac=0.20, random_state=42)`,
  exactly as in the course notebook ("stratified by label, seed 42" means this). It is made once, in `src/data.py`
  (`get_split()`): 8140 rows -> 6512 train / 1628 validation.
- The official test file is used **once**, at the very end, after the models are frozen. Only `data.load_test()`
  downloads it (md5 checked against the Zenodo record), and only `src/final_test.py` calls that.

## Repository layout
```
src/         python scripts (data loading, models, evaluation)
tests/       pytest tests for src/data.py and src/evaluate.py
notebooks/   short notebooks for exploration / result plots
results/     predictions + answers CSVs and metrics per model
data/        downloaded data (not committed)
docs/        report material
NOTES.md     decision / experiment log (both members write here)
WORKFLOW.md  how we collaborate with git
REPORT.md    final report (written at the end)
```

## Prediction / answer file format (shared by all models)
- `results/<model>/validation_predictions.csv`: `sample_id,probability` (probability of class 1, between 0 and 1)
- `results/<model>/validation_answers.csv`: `sample_id,label`
- same for `test_*`. `sample_id` = `train_<row>` / `test_<row>`, where `<row>` is the 0-based row of the original
  file (the header is not counted).
- The evaluator reads only these columns: **extra columns are ignored**. The rows can be in any order, they are
  matched by `sample_id`.
- Any other problem is an error, nothing is fixed silently: missing columns, duplicate or non-matching `sample_id`,
  empty probability or outside [0, 1], label not 0/1, only one class.

## Reproduce
Python 3.12. Run every command from the repository root.

### 1. Environment
Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Tests
Same command on all systems:
```bash
python -m pytest
```
The tests of the real split run only if the train file is already in `data/` (it is downloaded in step 3).
Without it they are skipped, the other tests run offline.

### 3. Shared split and answers file
Run this from the repository root (in a notebook started there, or in a script run as `python -m src.<script>`):
```python
from src import data

train, validation = data.get_split()   # first call downloads the train file to data/ and checks its md5
print(len(train), len(validation))     # 6512 1628
data.write_validation_answers(validation, "results/my_model/validation_answers.csv")
```
`train` and `validation` have the columns `sample_id, noncodingRNA, gene, label`. Every model must use this split.

Each model then writes its own predictions, one row per validation row:
```python
import pandas as pd

# probabilities = probability of class 1 for each row of `validation`, in the same order
pd.DataFrame({"sample_id": validation["sample_id"], "probability": probabilities}).to_csv(
    "results/my_model/validation_predictions.csv", index=False)
```

### 4. Evaluate any model
Windows (PowerShell):
```powershell
python src\evaluate.py --predictions results\my_model\validation_predictions.csv --answers results\my_model\validation_answers.csv
```
Linux / macOS:
```bash
python src/evaluate.py --predictions results/my_model/validation_predictions.csv --answers results/my_model/validation_answers.csv
```
It prints a table with the 8 metrics of the notebook (threshold 0.5): **ROC-AUC** and **PR-AUC (average precision)**
first, they are the main metrics for comparing models, then accuracy, balanced accuracy, precision, recall, F1 and
log loss. It also saves them next to the predictions file: `<prefix>_predictions.csv` -> `<prefix>_metrics.json`
(here `results/my_model/validation_metrics.json`). A predictions file with another name needs `--out <file.json>`.

### 5. Seed table and baselines
Both use only the shared split from `src/data.py`. Run them from the repository root, like the steps above.

- `python -m src.seed_table` counts, on the **train set only**, how many pairs have each type of strongest canonical
  seed match (8mer, 7mer-m8, 7mer-A1, 6mer, offset 6mer, none) and the share of label 1. It writes
  `results/seed_table_train.csv`. The validation table is not used.
- `python -m src.run_trees --model <name>` runs one baseline or tree model on a group of features. Group A = the 5 canonical
  seed match flags (`src/features.py`), B = non-canonical seeds and the best ungapped alignment of the miRNA on the site
  (`src/pairing.py`), C = composition of the site (`src/composition.py`, a diagnostic only, see `NOTES.md`):
  - `rule` (A): probability of label 1 = share of label 1 in train among the pairs with / without a canonical seed match.
  - `logreg` (A): logistic regression on the 5 canonical seed match flags (sklearn defaults, nothing tuned).
  - `logreg_ab` (A+B): the same logistic regression, with the 3 score columns standardized.
  - `rf_a`, `rf_ab`, `rf_abc` (A, A+B, A+B+C): random forest, 500 trees, seed 42, every other setting is the sklearn default.

  It prints the 5-fold CV inside train (seed 42), saves the scores of the folds in `results/<folder>/cv_scores.csv`
  (folders: `rule_A_canonical`, `logreg_A_canonical`, `logreg_AB`, `rf_A`, `rf_AB`, `rf_ABC`)
  and writes `validation_predictions.csv` and `validation_answers.csv` in the same folder. Then run the evaluator on them (step 4).
- `python -m src.leakage_check` is a check on the **train set only** (the validation table is not used): how well the
  label share of the other rows with the same site (or miRNA) predicts the label of a row, group C alone, and the paired
  CV differences of the experiments above. It writes three small tables in `results/leakage_check/` and reads the
  `cv_scores.csv` of the experiments, so run those first.
- `python -m src.grouped_cv` is the grouped CV on the **train set only**: `rule_A_canonical`, `logreg_AB`, `rf_AB` and
  `rf_ABC` with the normal CV next to the CV where whole groups are held out: `site` (similar sites are one group:
  shifted by at most 5 nt, overlap of at least 45 nt, more than 90% equal letters), `site_exact` (identical sites, a check)
  and `mirna` (identical miRNA). It writes `results/grouped_cv/` (scores per fold, a summary, paired differences, the
  size of the groups and a check that the held-out rows really have no site / miRNA of their group in the fitting part)
  and checks that the normal CV equals the saved `cv_scores.csv`, so run the `run_trees` experiments first.
- `python -m src.group_b_parts` (train only) shows which part of group B does the work: the same logistic regression on
  A, A + the non-canonical seed flags, A + `align_score`, A + the 3 alignment scores, A + B, and `align_score` alone,
  in the normal and in the site-grouped CV. It writes `results/group_b_parts/`.
- `python -m src.group_c_checks` (train only): group C alone in the normal and the site-grouped CV (real and shuffled
  labels), the correlation of `align_score` with the GC share of the site in each class, and `logreg_AB` with and
  without `site_gc`. It writes `results/group_c_checks/`.
- `python -m src.validation_seen_sites` is a one-time **report** (nothing is fitted, tuned or selected): the saved
  validation predictions of `logreg_AB` and `rf_ABC` split into rows whose site is also in train and rows with a new
  site. It reads the saved `results/logreg_AB/` and `results/rf_ABC/` and writes `results/validation_seen_sites/`.
- `python -m src.tune_trees` is the light tuning of the random forest and XGBoost on A+B and the choice of the final
  model (the protocol and the rule were written in `NOTES.md` before it was run). Random search with seed 42 (20 XGBoost
  configs, 10 forest configs), chosen ONLY by the mean ROC-AUC of the site-grouped CV inside train (the folds of
  `grouped_cv`). The best config of each model is fitted once on all train rows and evaluated once on validation with the
  shared evaluator (`results/rf_AB_tuned/`, `results/xgb_AB_tuned/`). It writes `results/tuning/` (every config of the
  search, the CV of the 4 candidates `logreg_AB`, `rf_AB`, `rf_AB_tuned`, `xgb_AB_tuned`, the final table and
  `choice.json` with the best settings and the chosen model). It needs the results of `run_trees --model logreg_ab`,
  `--model rf_ab` and of `grouped_cv` (it checks that it gets exactly their site-grouped scores). About 2-3 minutes.
  **Final model (frozen 2026-12-11): `xgb_AB_tuned`**, XGBoost on A+B with the settings in `results/tuning/choice.json`;
  its gain over `logreg_AB` is very small (see the last entry of `NOTES.md`).

Windows (PowerShell):
```powershell
python -m src.seed_table

python -m src.run_trees --model rule
python src\evaluate.py --predictions results\rule_A_canonical\validation_predictions.csv --answers results\rule_A_canonical\validation_answers.csv

python -m src.run_trees --model logreg
python src\evaluate.py --predictions results\logreg_A_canonical\validation_predictions.csv --answers results\logreg_A_canonical\validation_answers.csv

python -m src.run_trees --model logreg_ab
python src\evaluate.py --predictions results\logreg_AB\validation_predictions.csv --answers results\logreg_AB\validation_answers.csv

python -m src.leakage_check

python -m src.run_trees --model rf_ab
python -m src.run_trees --model rf_abc
python -m src.grouped_cv
python -m src.group_b_parts
python -m src.group_c_checks
python -m src.validation_seen_sites
python -m src.tune_trees
```
Linux / macOS:
```bash
python -m src.seed_table

python -m src.run_trees --model rule
python src/evaluate.py --predictions results/rule_A_canonical/validation_predictions.csv --answers results/rule_A_canonical/validation_answers.csv

python -m src.run_trees --model logreg
python src/evaluate.py --predictions results/logreg_A_canonical/validation_predictions.csv --answers results/logreg_A_canonical/validation_answers.csv

python -m src.run_trees --model logreg_ab
python src/evaluate.py --predictions results/logreg_AB/validation_predictions.csv --answers results/logreg_AB/validation_answers.csv

python -m src.leakage_check

python -m src.run_trees --model rf_ab
python -m src.run_trees --model rf_abc
python -m src.grouped_cv
python -m src.group_b_parts
python -m src.group_c_checks
python -m src.validation_seen_sites
python -m src.tune_trees
```

### The test set is not evaluated before the models are frozen
The evaluator refuses `sample_id` starting with `test_` unless `--allow-test` is given. Do not use that flag, and do
not call `data.load_test()`, until both of us agree that the models are frozen (WORKFLOW.md, point 7).

### 6. Final evaluation on the official test set (ONCE, together)
The protocol was written in `NOTES.md` before any run, by each member for their own models: main models
`xgb_AB_tuned` (Vasilis; settings in `results/tuning/choice.json`) and `petros_mean_m1_m3` (Petros; the plain mean
of M1 and M3, no fitted weights), references `logreg_AB`, `rule_A_canonical`, `m1_features_gbm` and
`m3_complementarity_cnn`. All six are fitted only on the 6512 train rows of `get_split()` (not on the validation
rows); M1 and M3 are trained by `final_test.py` itself, with the settings of `configs/models.yaml`, model seed 0 and
their 10% stopping set of whole site groups (`mirtar.splits.early_stopping_split`, 5836 rows fitted).
```bash
python -m src.final_test --confirm
```
Same command on all systems (`torch.set_num_threads(4)` is fixed in the code, so M3 does not depend on how many
cores the machine has). Without `--confirm` it does nothing, and it refuses to run again if a
`results/<model>/test_predictions.csv` of these models already exists. It downloads the test file with
`data.load_test()` (md5 checked; same validity checks as train; `sample_id` = `test_<row>`; it stops if any
(miRNA, site) pair of the test file is also in the official train file), refuses miRNAs shorter than 8 nt before
anything is fitted, fits and predicts every model before writing anything (so a failure halfway cannot leave a
half-written `results/`), writes `results/<model>/test_predictions.csv` and `test_answers.csv` for the six models,
and runs the shared evaluator with `--allow-test` on each, which prints the table and writes
`results/<model>/test_metrics.json`. At the end it prints ROC-AUC, PR-AUC and log loss of the six models side by
side. The one real run of 2026-12-18 took 454 s (about 7.6 minutes) for all six models on a 12-core machine,
almost all of it the M3 training; expect roughly 8-15 minutes.

### 7. Confidence intervals of the test numbers
```bash
python -m src.test_confidence
```
A percentile bootstrap over the 1018 test rows (10000 rounds, seed 42, the same drawn rows for every model, so the
differences between models are paired). It fits nothing and reads no data file: only the saved
`results/<model>/test_predictions.csv` and `test_answers.csv` of the one test run, through the checks of the shared
evaluator. It writes `results/test_confidence/scores.csv` and `paired_differences.csv`. The rows are not independent
(sites and miRNAs repeat), so these intervals are a lower bound on the uncertainty.

The wider intervals that resample **whole miRNAs** come from Petros's independent evaluator. They need a metadata CSV
with `sample_id,noncodingRNA` for the test rows, which is built from the official test file and **not** committed
(`data/` is not in git), so build it first and then run:
```bash
python -m mirna_eval compare --answers results/petros_mean_m1_m3/test_answers.csv \
  --predictions mean_m1_m3=results/petros_mean_m1_m3/test_predictions.csv \
    m1_features_gbm=results/m1_features_gbm/test_predictions.csv \
    m3_complementarity_cnn=results/m3_complementarity_cnn/test_predictions.csv \
    xgb_AB_tuned=results/xgb_AB_tuned/test_predictions.csv \
    logreg_AB=results/logreg_AB/test_predictions.csv \
    rule_A_canonical=results/rule_A_canonical/test_predictions.csv \
  --reference xgb_AB_tuned --metadata <metadata.csv> --cluster-by noncodingRNA \
  --n-boot 10000 --seed 42 --no-plots --allow-test --out results/test_confidence/mirna_cluster/ref_xgb
```
No model is fitted and no prediction is made again: the metadata is only used to group the saved predictions.

### 8. Figures of the report
```bash
python -m src.make_figures
```
Redraws the two figures of `REPORT.md` into `results/figures/`: the ROC and precision-recall curves of the six models
on the official test set (from the saved `results/<model>/test_predictions.csv` and `test_answers.csv`, read through
the same checks as the shared evaluator) and the share of label 1 per canonical seed match type (from
`results/seed_table_train.csv`). It fits nothing and reads no data file, so it can never change a result.

## Team
| Member | GitHub | Main responsibility |
|---|---|---|
| Vasilis Karouanas | @vasiliskarouanas | Tree-based / feature-based models (RF, XGBoost) + one sequence model |
| Petros | @pkogios | 2D pairing-matrix CNN with cross-attention |
