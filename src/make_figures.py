"""The figures of REPORT.md, drawn ONLY from files that are already in results/.

No model is fitted, loaded or re-run here, and no data file is read: the curves come from the
predictions and answers that `src/final_test.py` wrote during the one official test run, and the
bars come from `results/seed_table_train.csv` written by `src/seed_table.py`. Running this script
can therefore never change a result.

The prediction and answer files are read through `src.evaluate.load_and_check`, the same checks as
the shared evaluator (`allow_test=True`, because these are the official test rows), so a figure can
only be drawn from files that the evaluator itself would accept.

Run from the repository root:
    python -m src.make_figures
Writes results/figures/test_curves.png and results/figures/seed_match_train.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # no window, so it also runs in tests and over ssh
import matplotlib.pyplot as plt       # noqa: E402  (after the backend is fixed)
import pandas as pd       # noqa: E402
from sklearn.metrics import (       # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src import evaluate, final_test       # noqa: E402

RESULTS_DIR = final_test.RESULTS_DIR
FIGURES_DIR = RESULTS_DIR / "figures"
CURVES_NAME = "test_curves.png"
SEED_TABLE = "seed_table_train.csv"
SEED_NAME = "seed_match_train.png"

# the six frozen models, in the order of Table 2 of REPORT.md: Approach B first, then Approach A
CURVE_MODELS = [
    (final_test.PETROS_MAIN, "mean of M1 and M3 (B, main)", "B"),
    ("m1_features_gbm", "M1 features + LightGBM (B)", "B"),
    ("m3_complementarity_cnn", "M3 pair-grid CNN (B)", "B"),
    (final_test.MAIN_MODEL, "xgb_AB_tuned (A, final)", "A"),
    ("logreg_AB", "logreg_AB (A)", "A"),
    ("rule_A_canonical", "rule_A_canonical (A)", "A"),
]
# Approach B solid, Approach A dashed, so the two approaches stay apart also in black and white
STYLE = {"B": "-", "A": "--"}
COLORS = ["#1b6ca8", "#3f9b4f", "#7b5ea7", "#d1495b", "#e08a1e", "#6d6d6d"]

# the row of results/seed_table_train.csv that is the total, not a seed match type
TOTAL_ROW = "ALL_train"
SEED_ORDER = ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer", "none"]


def load_pairs(folder, results_dir=RESULTS_DIR, split="test"):
    """Return the table sample_id, label, probability of one model, with the evaluator's own checks."""
    model_dir = Path(results_dir) / folder
    predictions = model_dir / f"{split}_predictions.csv"
    answers = model_dir / f"{split}_answers.csv"
    missing = [str(path) for path in (predictions, answers) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{folder}: no {split} results to draw, missing {missing}. "
                                "The figures are drawn from saved files only; nothing is re-run here.")
    return evaluate.load_and_check(predictions, answers, allow_test=(split == "test"))


def curves_of(table):
    """The ROC and the precision-recall curve of one model, with the two areas."""
    labels, probabilities = table["label"].to_numpy(), table["probability"].to_numpy()
    false_positive, true_positive, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    return {
        "roc": (false_positive, true_positive),
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr": (recall, precision),
        # average precision, the same number as the evaluator's pr_auc (auc() of the curve differs)
        "pr_auc": average_precision_score(labels, probabilities),
        "positive_share": float(labels.mean()),
    }


def test_curves_figure(results_dir=RESULTS_DIR, out_path=None, models=CURVE_MODELS):
    """Two panels, ROC and precision-recall, of every model on the official test set."""
    out_path = Path(out_path) if out_path else Path(results_dir) / "figures" / CURVES_NAME
    tables = {folder: load_pairs(folder, results_dir) for folder, _label, _group in models}
    drawn = {folder: curves_of(table) for folder, table in tables.items()}
    shares = {result["positive_share"] for result in drawn.values()}
    counts = {len(table) for table in tables.values()}
    if len(shares) != 1 or len(counts) != 1:
        raise ValueError(f"the models were not scored on the same answers: row counts {sorted(counts)}, "
                         f"positive shares {sorted(shares)}")
    positive_share, rows = shares.pop(), counts.pop()

    figure, (roc_axes, pr_axes) = plt.subplots(1, 2, figsize=(12, 5.2))
    for (folder, label, group), color in zip(models, COLORS):
        result = drawn[folder]
        false_positive, true_positive = result["roc"]
        roc_axes.plot(false_positive, true_positive, STYLE[group], color=color, linewidth=1.8,
                      label=f"{label} — {result['roc_auc']:.4f}")
        recall, precision = result["pr"]
        pr_axes.plot(recall, precision, STYLE[group], color=color, linewidth=1.8,
                     label=f"{label} — {result['pr_auc']:.4f}")

    roc_axes.plot([0, 1], [0, 1], ":", color="black", linewidth=1, label="random — 0.5000")
    roc_axes.set_xlabel("false positive rate")
    roc_axes.set_ylabel("true positive rate (recall)")
    roc_axes.set_title("ROC curves (legend: ROC-AUC)")
    pr_axes.axhline(positive_share, linestyle=":", color="black", linewidth=1,
                    label=f"random — {positive_share:.4f}")
    pr_axes.set_xlabel("recall")
    pr_axes.set_ylabel("precision")
    pr_axes.set_title("Precision-recall curves (legend: PR-AUC)")
    for axes in (roc_axes, pr_axes):
        axes.set_xlim(-0.01, 1.01)
        axes.set_ylim(-0.01, 1.01)
        axes.grid(alpha=0.25, linewidth=0.6)
        axes.legend(loc="lower left" if axes is pr_axes else "lower right", fontsize=8, framealpha=0.95)
    figure.suptitle(f"The six frozen models on the official test set ({rows} rows, "
                    f"{positive_share:.1%} label 1); solid = Approach B, dashed = Approach A")
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return out_path


def seed_match_figure(results_dir=RESULTS_DIR, out_path=None):
    """Bars: the share of label 1 per strongest canonical seed match type, on the 6512 train rows."""
    results_dir = Path(results_dir)
    out_path = Path(out_path) if out_path else results_dir / "figures" / SEED_NAME
    table = pd.read_csv(results_dir / SEED_TABLE)
    missing = [c for c in ["strongest_seed_match", "pairs", "share_label_1"] if c not in table.columns]
    if missing:
        raise ValueError(f"{results_dir / SEED_TABLE}: missing columns {missing}")
    total = table[table["strongest_seed_match"] == TOTAL_ROW]
    bars = table[table["strongest_seed_match"] != TOTAL_ROW].copy()
    order = {name: number for number, name in enumerate(SEED_ORDER)}
    bars = bars.sort_values("strongest_seed_match", key=lambda column: column.map(order).fillna(len(order)))

    figure, axes = plt.subplots(figsize=(7.5, 4.6))
    positions = range(len(bars))
    axes.bar(positions, bars["share_label_1"], color="#1b6ca8", width=0.62)
    for position, (share, pairs) in enumerate(zip(bars["share_label_1"], bars["pairs"])):
        axes.text(position, share + 0.02, f"{share:.1%}\nn={pairs}", ha="center", fontsize=8)
    if len(total) == 1:
        axes.axhline(float(total["share_label_1"].iloc[0]), linestyle=":", color="black", linewidth=1,
                     label=f"all train rows — {float(total['share_label_1'].iloc[0]):.1%}")
        axes.legend(fontsize=8)
    axes.set_xticks(list(positions))
    axes.set_xticklabels(bars["strongest_seed_match"], rotation=20, ha="right")
    axes.set_ylim(0, 1.15)
    axes.set_ylabel("share of label 1")
    axes.set_xlabel("strongest canonical seed match in the pair")
    axes.set_title("Train rows (6512): the stronger the canonical seed match, the more positives")
    axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the figures of REPORT.md from the saved results.")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="where results/ lives")
    args = parser.parse_args(argv)
    for path in (test_curves_figure(args.results_dir), seed_match_figure(args.results_dir)):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
