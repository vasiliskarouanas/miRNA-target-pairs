"""Baselines (and later the tree models) on the shared split.

Run from the repository root, one model at a time:
    python -m src.run_trees --model rule
    python -m src.run_trees --model logreg

Models:
    rule    "the pair has a canonical seed match" -> the probability of label 1
            is the share of label 1 in TRAIN among the pairs with / without a
            match.
    logreg  logistic regression on the 5 canonical seed match flags (group A,
            canonical only), sklearn defaults (C=1, L2), nothing is tuned.

What it does, for the chosen model:
    1. 5-fold stratified CV inside TRAIN only (seed 42): ROC-AUC and PR-AUC of
       each fold -> results/<name>/cv_scores.csv
    2. fit on the whole TRAIN, predict the validation rows once ->
       results/<name>/validation_predictions.csv (sample_id,probability) and
       validation_answers.csv (sample_id,label).
Then evaluate with the shared evaluator (the commands are printed at the end).
The validation labels are only written to the answers file, never used to
fit or to choose anything.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src import data, evaluate, features

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = data.SEED
N_FOLDS = 5


def seed_flags_table(table):
    """The 5 canonical seed match flags (0/1) of each pair, columns in SEED_TYPES order."""
    rows = [features.seed_match_flags(mirna, site)
            for mirna, site in zip(table["noncodingRNA"], table["gene"])]
    return pd.DataFrame(rows, index=table.index, columns=features.SEED_TYPES)


class SeedRule:
    """Probability of label 1 = share of label 1 in the training pairs with / without a seed match."""

    def fit(self, flags, labels):
        has_match = flags.any(axis=1)
        if has_match.all() or not has_match.any():
            raise ValueError("the rule needs training pairs both with and without a seed match")
        self.p_match = float(labels[has_match].mean())
        self.p_no_match = float(labels[~has_match].mean())
        return self

    def predict(self, flags):
        return np.where(flags.any(axis=1), self.p_match, self.p_no_match)


class SeedLogistic:
    """Logistic regression on the seed match flags (sklearn defaults, nothing tuned)."""

    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, random_state=SEED)

    def fit(self, flags, labels):
        self.model.fit(flags, labels)
        self.coefficients = pd.Series(self.model.coef_[0], index=flags.columns)
        self.intercept = float(self.model.intercept_[0])
        return self

    def predict(self, flags):
        return self.model.predict_proba(flags)[:, 1]


# name on the command line -> (results folder, class)
MODELS = {
    "rule": ("rule_A_canonical", SeedRule),
    "logreg": ("logreg_A_canonical", SeedLogistic),
}


def cross_validate(model_class, flags, labels):
    """5-fold stratified CV (seed 42) on the given table. One row per fold: ROC-AUC, PR-AUC."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for number, (fit_rows, held_rows) in enumerate(folds.split(flags, labels), start=1):
        model = model_class().fit(flags.iloc[fit_rows], labels.iloc[fit_rows])
        held_labels = labels.iloc[held_rows]
        metrics = evaluate.calculate_metrics(held_labels, model.predict(flags.iloc[held_rows]))
        rows.append({"fold": number, "roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"]})
    return pd.DataFrame(rows)


def run(model_name, train, validation, results_dir=RESULTS_DIR):
    """CV on train, fit on train, write the validation predictions and answers.

    Returns (folder, cv table, fitted model).
    """
    folder_name, model_class = MODELS[model_name]
    out_dir = Path(results_dir) / folder_name

    train_flags = seed_flags_table(train)
    validation_flags = seed_flags_table(validation)

    cv = cross_validate(model_class, train_flags, train["label"])
    model = model_class().fit(train_flags, train["label"])
    probabilities = model.predict(validation_flags)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": validation["sample_id"], "probability": probabilities}).to_csv(
        out_dir / "validation_predictions.csv", index=False)
    data.write_validation_answers(validation, out_dir / "validation_answers.csv")
    cv.to_csv(out_dir / "cv_scores.csv", index=False)
    return out_dir, cv, model


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a baseline on the shared split.")
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    args = parser.parse_args(argv)

    train, validation = data.get_split()
    out_dir, cv, model = run(args.model, train, validation)

    print(f"model: {args.model}   train rows: {len(train)}   validation rows: {len(validation)}")
    print(f"CV ({N_FOLDS}-fold, train only)  ROC-AUC {cv['roc_auc'].mean():.4f} +- {cv['roc_auc'].std():.4f}"
          f"   PR-AUC {cv['pr_auc'].mean():.4f} +- {cv['pr_auc'].std():.4f}   (sd with ddof=1)")
    if isinstance(model, SeedRule):
        print(f"probability of label 1: with a seed match {model.p_match:.4f}, without {model.p_no_match:.4f}")
    else:
        print("coefficients:", {name: round(float(value), 4) for name, value in model.coefficients.items()},
              "intercept:", round(model.intercept, 4))
    print(f"\nSaved in: {out_dir}\nNow evaluate:")
    print(f"  python src/evaluate.py --predictions results/{out_dir.name}/validation_predictions.csv "
          f"--answers results/{out_dir.name}/validation_answers.csv")


if __name__ == "__main__":
    main()
