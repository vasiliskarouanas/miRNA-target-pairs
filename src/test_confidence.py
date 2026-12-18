"""Bootstrap confidence intervals for the test-set scores, from files that are already in results/.

Why this exists: Section 6 of REPORT.md used to carry a rough guess ("about +-0.025") for the
uncertainty of a test ROC-AUC, with no source and no computation. The independent review of
2026-12-18 asked for a real number, so this script computes one.

What it does: a percentile bootstrap over the 1018 TEST ROWS. In each round the rows are drawn with
replacement (the same drawn rows for every model, so the paired differences are paired), the metric
is computed on that sample, and the 2.5% and 97.5% percentiles of the rounds are the interval.

What it does NOT do, and what that costs:
  - No model is fitted, loaded or re-run: it reads only the saved `results/<model>/test_predictions.csv`
    and `test_answers.csv` of the one official test run, through `src.evaluate.load_and_check`
    (allow_test=True), so running it can never change a result and it never touches the test file.
  - The bootstrap resamples ROWS, not whole miRNAs or sites. The test rows are not independent (sites
    and miRNAs repeat: 1018 rows, 485 different sites, 202 different miRNAs), so these intervals are
    too NARROW. Petros's `mirna_eval` can resample whole miRNAs; doing that here would need the
    sequences of the test file, which we do not load again. The intervals are therefore a lower bound
    on the uncertainty, not the final word.
  - It only describes the numbers that already exist. No model, setting or choice depends on it.

Run from the repository root, after the one test run:
    python -m src.test_confidence
Writes results/test_confidence/scores.csv (one interval per model and metric) and
results/test_confidence/paired_differences.csv (one interval per pair of models).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import evaluate, final_test

RESULTS_DIR = final_test.RESULTS_DIR
OUT_NAME = "test_confidence"

ROUNDS = 10000          # bootstrap rounds
SEED = 42               # the seed of the whole project
INTERVAL = 95           # percent

METRICS = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}

# the six frozen models, in the order of Table 2 of REPORT.md
MODELS = [final_test.PETROS_MAIN, "m1_features_gbm", "m3_complementarity_cnn",
          final_test.MAIN_MODEL, "logreg_AB", "rule_A_canonical"]

# the differences the report talks about: (first, second) -> reported as first minus second
PAIRS = [
    (final_test.PETROS_MAIN, final_test.MAIN_MODEL),      # the two approaches: the main comparison
    (final_test.MAIN_MODEL, "logreg_AB"),                 # the pre-registered choice inside Approach A
    (final_test.PETROS_MAIN, "m1_features_gbm"),          # does the mean beat M1 alone?
    ("m1_features_gbm", "m3_complementarity_cnn"),        # hand-made features against the pair grid
]

SCORE_COLUMNS = ["model", "metric", "estimate", "ci_low", "ci_high", "half_width", "rounds"]
PAIR_COLUMNS = ["first", "second", "metric", "difference", "ci_low", "ci_high", "rounds"]


def load_probabilities(results_dir=RESULTS_DIR, models=MODELS):
    """Return (labels, {model: probabilities}) for the saved test files, all in the same row order.

    Every model is read with the checks of the shared evaluator and must cover exactly the same
    sample_id as the first model; otherwise the paired differences would compare different rows.
    """
    labels = None
    sample_ids = None
    probabilities = {}
    for model in models:
        folder = Path(results_dir) / model
        table = evaluate.load_and_check(folder / "test_predictions.csv",
                                        folder / "test_answers.csv", allow_test=True)
        table = table.sort_values("sample_id", ignore_index=True)
        if sample_ids is None:
            sample_ids, labels = table["sample_id"], table["label"].to_numpy()
        elif not table["sample_id"].equals(sample_ids):
            raise ValueError(f"{model}: its test rows are not the same rows as {models[0]}")
        elif not np.array_equal(table["label"].to_numpy(), labels):
            raise ValueError(f"{model}: its test answers differ from those of {models[0]}")
        probabilities[model] = table["probability"].to_numpy()
    return labels, probabilities


def bootstrap_indices(n_rows, labels, rounds=ROUNDS, seed=SEED):
    """`rounds` draws of `n_rows` row numbers with replacement, every draw with both classes in it.

    A draw with only one class has no ROC-AUC, so it is drawn again. The same draws are used for
    every model and every metric, which is what makes the differences paired.
    """
    generator = np.random.default_rng(seed)
    draws = []
    while len(draws) < rounds:
        drawn = generator.integers(0, n_rows, n_rows)
        if len(np.unique(labels[drawn])) == 2:
            draws.append(drawn)
    return np.array(draws)


def interval(values, percent=INTERVAL):
    """The percentile interval of a list of bootstrap values."""
    low, high = np.percentile(values, [(100 - percent) / 2, 100 - (100 - percent) / 2])
    return float(low), float(high)


def scores_table(labels, probabilities, draws, percent=INTERVAL):
    """One line per model and metric: the score on the real rows and its bootstrap interval."""
    rows = []
    for model, probability in probabilities.items():
        for metric, score_of in METRICS.items():
            values = [score_of(labels[drawn], probability[drawn]) for drawn in draws]
            low, high = interval(values, percent)
            rows.append({"model": model, "metric": metric,
                         "estimate": float(score_of(labels, probability)),
                         "ci_low": low, "ci_high": high, "half_width": (high - low) / 2,
                         "rounds": len(draws)})
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def paired_table(labels, probabilities, draws, pairs=PAIRS, percent=INTERVAL):
    """One line per pair of models: first minus second, with its bootstrap interval.

    The two models of a pair are scored on exactly the same drawn rows, so the interval is for the
    DIFFERENCE and is much narrower than the difference of the two separate intervals.
    """
    rows = []
    for first, second in pairs:
        for metric, score_of in METRICS.items():
            values = [score_of(labels[drawn], probabilities[first][drawn])
                      - score_of(labels[drawn], probabilities[second][drawn]) for drawn in draws]
            low, high = interval(values, percent)
            rows.append({"first": first, "second": second, "metric": metric,
                         "difference": float(score_of(labels, probabilities[first])
                                             - score_of(labels, probabilities[second])),
                         "ci_low": low, "ci_high": high, "rounds": len(draws)})
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def run(results_dir=RESULTS_DIR, models=MODELS, pairs=PAIRS, rounds=ROUNDS, seed=SEED):
    """Both tables, written to <results_dir>/test_confidence/."""
    labels, probabilities = load_probabilities(results_dir, models)
    draws = bootstrap_indices(len(labels), labels, rounds, seed)
    scores = scores_table(labels, probabilities, draws)
    differences = paired_table(labels, probabilities, draws, pairs)
    out_dir = Path(results_dir) / OUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / "scores.csv", index=False)
    differences.to_csv(out_dir / "paired_differences.csv", index=False)
    return scores, differences


def main():
    scores, differences = run()
    print(f"Percentile bootstrap over the test ROWS: {ROUNDS} rounds, seed {SEED}, {INTERVAL}% interval.")
    print("Nothing is fitted; the saved predictions of the one test run are read.")
    print("The rows are not independent (sites and miRNAs repeat), so these intervals are too narrow.\n")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print()
    print(differences.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved in: {RESULTS_DIR / OUT_NAME}")


if __name__ == "__main__":
    main()
