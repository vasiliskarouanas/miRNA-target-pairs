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
- The official test file is used **once**, at the very end, after the models are frozen. `src/data.py` does not download it.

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

### The test set is not evaluated before the models are frozen
`src/data.py` has no test loader, and the evaluator refuses `sample_id` starting with `test_` unless `--allow-test`
is given. Do not use that flag until both of us agree that the models are frozen (WORKFLOW.md, point 7).

## Team
| Member | GitHub | Main responsibility |
|---|---|---|
| Vasilis Karouanas | @vasiliskarouanas | Tree-based / feature-based models (RF, XGBoost) + one sequence model |
| Petros | @pkogios | 2D pairing-matrix CNN with cross-attention |
