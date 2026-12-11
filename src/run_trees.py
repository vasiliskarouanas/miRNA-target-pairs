"""Baselines and the first tree models on the shared split.

Run from the repository root, one model at a time:
    python -m src.run_trees --model rule
    python -m src.run_trees --model logreg
    python -m src.run_trees --model logreg_ab
    python -m src.run_trees --model rf_a        (also rf_ab, rf_abc)

Feature groups (the columns of each group, in this order):
    A  the 5 canonical seed match flags (src/features.py): 8mer, 7mer_m8,
       7mer_a1, 6mer, offset_6mer
    B  pairing (src/pairing.py): seed_1mm, seed_gu (a seed window with exactly one
       mismatch / one G-U wobble), align_score (best total pair score of the
       ungapped sliding alignment), align_seed_score (nt 2-8 at that placement),
       align_supp_score (nt 13-16 at that placement). The start of the placement
       is NOT a feature.
    C  composition of the site (src/composition.py): site_gc, site_a,
       site_longest_run

Models (name on the command line -> results folder, groups):
    rule       rule_A_canonical    A    "the pair has a canonical seed match" -> the
                                        probability of label 1 is the share of label 1
                                        in TRAIN among the pairs with / without a match.
    logreg     logreg_A_canonical  A    logistic regression, sklearn defaults (C=1, L2),
                                        nothing is tuned.
    logreg_ab  logreg_AB           A+B  the same; the 3 score columns of B are
                                        standardized, the 0/1 flags are not.
    rf_a       rf_A                A    random forest, 500 trees, all the rest sklearn
    rf_ab      rf_AB               A+B  default (random_state 42), nothing is tuned.
    rf_abc     rf_ABC              A+B+C

What it does, for the chosen model:
    1. 5-fold stratified CV inside TRAIN only (seed 42, the same folds for every
       model): ROC-AUC and PR-AUC of each fold -> results/<name>/cv_scores.csv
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src import composition, data, evaluate, features, pairing

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = data.SEED
N_FOLDS = 5
N_TREES = 500

# the three numbers of group B that are not 0/1 (they go up to about 50)
SCORE_COLUMNS = ["align_score", "align_seed_score", "align_supp_score"]
FEATURE_GROUPS = {
    "A": features.SEED_TYPES,
    "B": pairing.NONCANONICAL_TYPES + SCORE_COLUMNS,
    "C": composition.COMPOSITION_FEATURES,
}


def feature_table(table, groups="A"):
    """The features of each pair: same index as `table`, the columns of the chosen groups (e.g. "AB") in order."""
    unknown = sorted(set(groups) - set(FEATURE_GROUPS))
    if unknown:
        raise ValueError(f"unknown feature groups {unknown}, the groups are {sorted(FEATURE_GROUPS)}")
    columns = [name for group in groups for name in FEATURE_GROUPS[group]]
    rows = []
    for mirna, site in zip(table["noncodingRNA"], table["gene"]):
        row = {}
        if "A" in groups:
            row.update(features.seed_match_flags(mirna, site))
        if "B" in groups:
            row.update(pairing.noncanonical_seed_flags(mirna, site))
            best = pairing.best_alignment(mirna, site)
            row.update(align_score=best["score"], align_seed_score=best["seed_score"],
                       align_supp_score=best["supp_score"])
        if "C" in groups:
            row.update(composition.site_composition(site))
        rows.append(row)
    return pd.DataFrame(rows, index=table.index, columns=columns)


def seed_flags_table(table):
    """The 5 canonical seed match flags (0/1) of each pair, columns in SEED_TYPES order (group A)."""
    return feature_table(table, "A")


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


class Logistic:
    """Logistic regression on the feature columns (sklearn defaults, nothing tuned).

    The score columns of group B are standardized with the mean and sd of the rows
    it is fitted on (so a CV fold never sees the mean of its held-out rows). The 0/1
    flags and the other columns are not changed. On the 5 flags alone nothing is
    standardized, so that is exactly the baseline of PR 1. The coefficients of the
    score columns are per standard deviation.
    """

    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, random_state=SEED)
        self.scaler = None

    def _scaled(self, x):
        if self.scaler is None:
            return x
        x = x.astype(float)
        columns = list(self.scaler.feature_names_in_)
        x[columns] = self.scaler.transform(x[columns])
        return x

    def fit(self, x, labels):
        columns = [name for name in SCORE_COLUMNS if name in x.columns]
        self.scaler = StandardScaler().fit(x[columns]) if columns else None
        self.model.fit(self._scaled(x), labels)
        self.coefficients = pd.Series(self.model.coef_[0], index=x.columns)
        self.intercept = float(self.model.intercept_[0])
        return self

    def predict(self, x):
        return self.model.predict_proba(self._scaled(x))[:, 1]


class Forest:
    """Random forest with 500 trees and seed 42; every other setting is the sklearn default."""

    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=N_TREES, random_state=SEED)

    def fit(self, x, labels):
        self.model.fit(x, labels)
        return self

    def predict(self, x):
        return self.model.predict_proba(x)[:, 1]


# name on the command line -> (results folder, class, feature groups)
MODELS = {
    "rule": ("rule_A_canonical", SeedRule, "A"),
    "logreg": ("logreg_A_canonical", Logistic, "A"),
    "logreg_ab": ("logreg_AB", Logistic, "AB"),
    "rf_a": ("rf_A", Forest, "A"),
    "rf_ab": ("rf_AB", Forest, "AB"),
    "rf_abc": ("rf_ABC", Forest, "ABC"),
}


def make_folds():
    """The 5 stratified folds (seed 42). They depend only on the labels, so every model gets the same ones."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def cross_validate(model_class, x, labels, splits=None):
    """CV on the given table. One row per fold: ROC-AUC, PR-AUC.

    `splits` = a list of (fit_rows, held_rows), positions in `x` (src/grouped_cv.py makes the grouped ones).
    The default is the 5 stratified folds (seed 42) that every model uses.
    """
    if splits is None:
        splits = make_folds().split(x, labels)
    rows = []
    for number, (fit_rows, held_rows) in enumerate(splits, start=1):
        model = model_class().fit(x.iloc[fit_rows], labels.iloc[fit_rows])
        held_labels = labels.iloc[held_rows]
        metrics = evaluate.calculate_metrics(held_labels, model.predict(x.iloc[held_rows]))
        rows.append({"fold": number, "roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"]})
    return pd.DataFrame(rows)


def run(model_name, train, validation, results_dir=RESULTS_DIR):
    """CV on train, fit on train, write the validation predictions and answers.

    Returns (folder, cv table, fitted model).
    """
    folder_name, model_class, groups = MODELS[model_name]
    out_dir = Path(results_dir) / folder_name

    train_x = feature_table(train, groups)
    validation_x = feature_table(validation, groups)

    cv = cross_validate(model_class, train_x, train["label"])
    model = model_class().fit(train_x, train["label"])
    probabilities = model.predict(validation_x)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": validation["sample_id"], "probability": probabilities}).to_csv(
        out_dir / "validation_predictions.csv", index=False)
    data.write_validation_answers(validation, out_dir / "validation_answers.csv")
    cv.to_csv(out_dir / "cv_scores.csv", index=False)
    return out_dir, cv, model


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a baseline or a tree model on the shared split.")
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    args = parser.parse_args(argv)

    train, validation = data.get_split()
    out_dir, cv, model = run(args.model, train, validation)

    groups = MODELS[args.model][2]
    n_columns = sum(len(FEATURE_GROUPS[group]) for group in groups)
    print(f"model: {args.model}   feature groups: {'+'.join(groups)} ({n_columns} columns)   "
          f"train rows: {len(train)}   validation rows: {len(validation)}")
    print(f"CV ({N_FOLDS}-fold, train only)  ROC-AUC {cv['roc_auc'].mean():.4f} +- {cv['roc_auc'].std():.4f}"
          f"   PR-AUC {cv['pr_auc'].mean():.4f} +- {cv['pr_auc'].std():.4f}   (sd with ddof=1)")
    if isinstance(model, SeedRule):
        print(f"probability of label 1: with a seed match {model.p_match:.4f}, without {model.p_no_match:.4f}")
    elif isinstance(model, Logistic):
        print("coefficients:", {name: round(float(value), 4) for name, value in model.coefficients.items()},
              "intercept:", round(model.intercept, 4))
    print(f"\nSaved in: {out_dir}\nNow evaluate:")
    print(f"  python src/evaluate.py --predictions results/{out_dir.name}/validation_predictions.csv "
          f"--answers results/{out_dir.name}/validation_answers.csv")


if __name__ == "__main__":
    main()
