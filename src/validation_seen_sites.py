"""One report of the validation scores, split by whether the SITE of the row also occurs in TRAIN.

This is a report, nothing more. Fixed on 2026-12-11 by Vasilis BEFORE any of these numbers was seen:
  - models: logreg_AB and rf_ABC (the second one can memorise sites, the first one has no feature that
    names the site, so it is the control)
  - "the site occurs in train" is defined in two ways: `similar` (the definition of the grouped CV in
    src/grouped_cv.py: shift <= 5, overlap >= 45, more than 90% equal letters) and `exact` (identical 50 nt)
  - slices: all rows, rows whose site is in train, rows with a new site
Nothing is fitted again, tuned or selected: the saved predictions of results/<model>/ are used (the
validation labels only enter the metrics), and no decision is based on the numbers. It is done once; no other
model or definition is added after seeing the result. The official test set is not touched.

The rows are not independent (the same site and the same miRNA repeat), so the numbers of the small slice are
rough: a difference of a few hundredths in ROC-AUC between the slices is within the noise.

Run from the repository root, after `python -m src.run_trees --model logreg_ab` and `--model rf_abc`:
    python -m src.validation_seen_sites
Writes results/validation_seen_sites/slices.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, evaluate, grouped_cv

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_NAME = "validation_seen_sites"

MODELS = ["logreg_AB", "rf_ABC"]          # results folders; decided before the numbers were seen
DEFINITIONS = ["similar", "exact"]
SLICES = ["all rows", "site in train", "new site"]
COLUMNS = ["model", "definition", "slice", "rows", "positives", "share_positive", "roc_auc", "pr_auc"]


def site_in_train(validation_sites, train_sites, definition):
    """True/False for each validation row: its site also occurs in the train table (by `definition`)."""
    validation_sites = pd.Series(validation_sites)
    if definition == "exact":
        return validation_sites.isin(set(train_sites))
    if definition == "similar":
        different_validation = np.array(sorted(set(validation_sites)))
        different_train = np.array(sorted(set(train_sites)))
        seen = grouped_cv.similar_sites(different_validation, different_train).any(axis=1)
        return validation_sites.map(dict(zip(different_validation, seen))).astype(bool)
    raise ValueError(f"unknown definition {definition!r}, the definitions are {DEFINITIONS}")


def slice_row(table, mask, model, definition, name):
    """One line: the size of the slice and its ROC-AUC and PR-AUC."""
    part = table[mask]
    if part["label"].nunique() != 2:
        raise ValueError(f"{model}, {definition}, {name}: the slice has only one class (rows: {len(part)})")
    metrics = evaluate.calculate_metrics(part["label"], part["probability"])
    return {"model": model, "definition": definition, "slice": name, "rows": len(part),
            "positives": int(part["label"].sum()), "share_positive": float(part["label"].mean()),
            "roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"]}


def slices_table(table, seen_by_definition, model):
    """`table`: sample_id, label, probability (one model). `seen_by_definition`: definition -> True/False per row."""
    rows = []
    for definition, seen in seen_by_definition.items():
        masks = {"all rows": pd.Series(True, index=table.index), "site in train": seen, "new site": ~seen}
        for name in SLICES:
            rows.append(slice_row(table, masks[name], model, definition, name))
    return pd.DataFrame(rows, columns=COLUMNS)


def run(train, validation, results_dir=RESULTS_DIR, models=MODELS):
    """The slices of every model, written to <results_dir>/validation_seen_sites/slices.csv."""
    seen = {definition: site_in_train(validation["gene"], train["gene"], definition) for definition in DEFINITIONS}
    parts = []
    for model in models:
        folder = Path(results_dir) / model
        saved = evaluate.load_and_check(folder / "validation_predictions.csv", folder / "validation_answers.csv")
        table = validation[["sample_id", "gene"]].merge(saved, on="sample_id", how="left", validate="one_to_one")
        if table["probability"].isna().any() or len(saved) != len(validation):
            raise ValueError(f"{model}: the saved predictions are not for exactly the validation rows")
        parts.append(slices_table(table, {definition: seen[definition].reset_index(drop=True)
                                          for definition in DEFINITIONS}, model))
    result = pd.concat(parts, ignore_index=True)
    out_dir = Path(results_dir) / OUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "slices.csv", index=False)
    return result


def main():
    train, validation = data.get_split()
    result = run(train, validation, RESULTS_DIR)
    print(f"validation rows: {len(validation)}   (saved predictions only, nothing is fitted again)\n")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved in: {RESULTS_DIR / OUT_NAME}")


if __name__ == "__main__":
    main()
