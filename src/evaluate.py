"""Evaluator shared by all models.

It takes two CSV files from ANY model and prints/saves the same 8 metrics as
the course notebook (threshold 0.5):

    predictions.csv: sample_id,probability
    answers.csv:     sample_id,label

Usage:
    python src/evaluate.py --predictions results/<model>/validation_predictions.csv \
                           --answers results/<model>/validation_answers.csv

The metrics are also saved as JSON next to the predictions file, with the name
taken from it: <prefix>_predictions.csv -> <prefix>_metrics.json
(validation_predictions.csv -> validation_metrics.json). A predictions file with
another name needs --out.

Extra columns in the two files are ignored. The rows can be in any order.

The official test set is refused (sample_id starting with "test_") unless
--allow-test is given. Use that flag only when the team decides to evaluate the
frozen final model on the test set.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLD = 0.5

# key in the result -> name shown on screen. ROC-AUC and PR-AUC come first:
# they are the main metrics we use to compare models.
METRIC_NAMES = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC (average precision)",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "log_loss": "Log loss",
}
MAIN_METRICS = ["roc_auc", "pr_auc"]


def calculate_metrics(labels, probabilities, threshold=THRESHOLD):
    """The 8 metrics of the course notebook. A probability >= threshold means class 1."""
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr_auc": average_precision_score(labels, probabilities),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "log_loss": log_loss(labels, probabilities),
    }
    return {name: float(value) for name, value in metrics.items()}


def read_table(path, value_column):
    """Read a CSV that must have the columns sample_id and value_column."""
    table = pd.read_csv(path, dtype={"sample_id": str})
    missing = [c for c in ["sample_id", value_column] if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return table[["sample_id", value_column]].copy()


def load_and_check(predictions_path, answers_path, allow_test=False):
    """Read both files, check them, and return one table: sample_id, label, probability.

    Any problem is a ValueError. We never fix data silently.
    """
    predictions = read_table(predictions_path, "probability")
    answers = read_table(answers_path, "label")
    files = [("predictions", predictions), ("answers", answers)]

    for name, table in files:
        if table["sample_id"].isna().any():
            raise ValueError(f"the {name} file has an empty sample_id")

    if not allow_test:
        for name, table in files:
            if table["sample_id"].str.startswith("test_").any():
                raise ValueError(
                    f"the {name} file has sample_id starting with test_ (official test set). "
                    "It is refused: use --allow-test only when the team evaluates the final model."
                )

    for name, table in files:
        duplicated = table.loc[table["sample_id"].duplicated(), "sample_id"]
        if len(duplicated) > 0:
            raise ValueError(
                f"the {name} file has duplicate sample_id: {len(duplicated)} repeated "
                f"(e.g. {list(duplicated.head(3))})"
            )

    only_in_answers = sorted(set(answers["sample_id"]) - set(predictions["sample_id"]))
    only_in_predictions = sorted(set(predictions["sample_id"]) - set(answers["sample_id"]))
    problems = []
    if only_in_answers:
        problems.append(f"{len(only_in_answers)} are in the answers but not in the "
                        f"predictions (e.g. {only_in_answers[:3]})")
    if only_in_predictions:
        problems.append(f"{len(only_in_predictions)} are in the predictions but not in the "
                        f"answers (e.g. {only_in_predictions[:3]})")
    if problems:
        raise ValueError("sample_id do not match: " + "; ".join(problems))

    probability = pd.to_numeric(predictions["probability"], errors="coerce")
    if probability.isna().any():
        raise ValueError(f"{probability.isna().sum()} probability values are empty or not a number")
    if not probability.between(0, 1).all():
        raise ValueError("probability must be between 0 and 1")
    predictions["probability"] = probability

    label = answers["label"]
    if label.dtype == bool:
        label = label.astype(int)
    if not label.isin([0, 1]).all():
        raise ValueError("label is not 0 or 1 in some rows")
    answers["label"] = label.astype(int)
    if len(answers) == 0:
        raise ValueError("the files have no rows")
    if answers["label"].nunique() != 2:
        raise ValueError("the answers have only one class: ROC-AUC and PR-AUC are not defined")

    # The files may have the rows in any order: we match by sample_id.
    return answers.merge(predictions, on="sample_id")


def evaluate(predictions_path, answers_path, allow_test=False):
    """Return {"n_samples": ..., "threshold": ..., "metrics": {8 metrics}}."""
    table = load_and_check(predictions_path, answers_path, allow_test)
    return {
        "n_samples": len(table),
        "threshold": THRESHOLD,
        "metrics": calculate_metrics(table["label"], table["probability"]),
    }


def format_table(result):
    """Text table for the screen: the two main metrics first."""
    metrics = result["metrics"]
    lines = [f"Samples: {result['n_samples']}", "", "Main metrics (used to compare models)"]
    for key in MAIN_METRICS:
        lines.append(f"  {METRIC_NAMES[key]:<28}{metrics[key]:.4f}")
    lines.append(f"Other metrics (threshold {result['threshold']})")
    for key in metrics:
        if key not in MAIN_METRICS:
            lines.append(f"  {METRIC_NAMES[key]:<28}{metrics[key]:.4f}")
    return "\n".join(lines)


def default_out_path(predictions_path):
    """<prefix>_predictions.csv -> <prefix>_metrics.json, in the same folder."""
    path = Path(predictions_path)
    suffix = "_predictions.csv"
    if not path.name.endswith(suffix) or path.name == suffix:
        raise ValueError(
            f"cannot choose a name for the metrics file from '{path.name}': "
            f"the predictions file name must be <prefix>{suffix}. Use --out to give the name."
        )
    return path.with_name(path.name[:-len(suffix)] + "_metrics.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate predictions of any model.")
    parser.add_argument("--predictions", required=True, help="CSV with columns sample_id,probability")
    parser.add_argument("--answers", required=True, help="CSV with columns sample_id,label")
    parser.add_argument("--out", help="where to save the metrics JSON (default: next to the "
                                      "predictions file, <prefix>_predictions.csv -> <prefix>_metrics.json)")
    parser.add_argument("--allow-test", action="store_true",
                        help="accept test_ sample_id (official test set). Only for the final evaluation.")
    args = parser.parse_args(argv)

    try:
        out = Path(args.out) if args.out else default_out_path(args.predictions)
        result = evaluate(args.predictions, args.answers, args.allow_test)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(format_table(result))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
