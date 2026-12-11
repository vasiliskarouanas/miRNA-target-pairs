"""Which part of feature group B does the work? TRAIN only (the validation table is not used).

The same logistic regression (run_trees.Logistic: sklearn defaults, the 3 score columns standardized with the
rows of each fold) on different column sets, and the same folds as every other experiment:
    A                         the 5 canonical seed match flags
    A + seed_1mm + seed_gu    + the two non-canonical seed flags
    A + align_score           + the best total pair score of the whole miRNA slid over the site
    A + 3 alignment scores    + align_score, align_seed_score, align_supp_score
    A + B                     all 10 columns (the logreg_AB model)
    align_score alone
Two CV schemes (src/grouped_cv.py): `normal` (the stratified folds of every other experiment, this reproduces the
numbers that NOTES.md quoted from a throwaway script) and `site` (similar sites are kept together).

Also: among the pairs WITHOUT any canonical seed match, the share of label 1 for seed_1mm = 1, for seed_gu = 1
and for all of them.

Run from the repository root:
    python -m src.group_b_parts
Writes into results/group_b_parts/:
    cv_scores.csv  summary.csv  paired_vs_A.csv (each set minus A, same folds)  no_canonical_match.csv
"""
from pathlib import Path

import pandas as pd

from src import data, grouped_cv, leakage_check, run_trees

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_NAME = "group_b_parts"

A = run_trees.FEATURE_GROUPS["A"]
B = run_trees.FEATURE_GROUPS["B"]
SCHEMES = ["normal", "site"]
COLUMN_SETS = {
    "A": A,
    "A + seed_1mm + seed_gu": A + ["seed_1mm", "seed_gu"],
    "A + align_score": A + ["align_score"],
    "A + 3 alignment scores": A + run_trees.SCORE_COLUMNS,
    "A + B": A + B,
    "align_score alone": ["align_score"],
}
REFERENCE = "A"

SCORE_COLUMNS = ["column_set", "scheme", "fold", "n_held", "roc_auc", "pr_auc"]
SUMMARY_COLUMNS = ["column_set", "scheme", "roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd"]
PAIRED_COLUMNS = ["scheme", "column_set", "reference", "mean_difference", "sd_difference",
                  "folds_better", "folds"]
SHARE_COLUMNS = ["what", "pairs", "share_label_1"]


def no_canonical_match_table(x, labels):
    """Among the pairs with none of the 5 canonical flags: how many pairs, and the share of label 1.

    `x` has the columns of group A and seed_1mm, seed_gu (0/1); `labels` is 0/1 with the same index.
    """
    without = ~(x[A] == 1).any(axis=1)
    rows = [("no canonical match, all", without),
            ("no canonical match and seed_1mm = 1", without & (x["seed_1mm"] == 1)),
            ("no canonical match and seed_gu = 1", without & (x["seed_gu"] == 1))]
    return pd.DataFrame(
        [{"what": what, "pairs": int(mask.sum()), "share_label_1": float(labels[mask].mean())}
         for what, mask in rows], columns=SHARE_COLUMNS)


def paired_vs_reference(scores, reference=REFERENCE):
    """Each column set minus the reference (A), fold by fold, ROC-AUC; same folds so the differences are paired."""
    rows = []
    for scheme in scores["scheme"].unique():
        base = scores[(scores["column_set"] == reference) & (scores["scheme"] == scheme)].sort_values("fold")
        for name in scores["column_set"].unique():
            if name == reference:
                continue
            other = scores[(scores["column_set"] == name) & (scores["scheme"] == scheme)].sort_values("fold")
            difference = leakage_check.paired_difference(other["roc_auc"], base["roc_auc"])
            rows.append({"scheme": scheme, "column_set": name, "reference": reference,
                         "mean_difference": difference["mean_difference"],
                         "sd_difference": difference["sd_difference"],
                         "folds_better": difference["folds_first_better"], "folds": difference["folds"]})
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def run(train, results_dir=RESULTS_DIR, column_sets=COLUMN_SETS, schemes=SCHEMES):
    """The CV of every column set in every scheme on the TRAIN table; writes the four tables and returns them."""
    train = train.reset_index(drop=True)
    labels = train["label"]
    x = run_trees.feature_table(train, "AB")
    parts = []
    for scheme in schemes:
        splits = grouped_cv.make_splits(scheme, train)
        for name, columns in column_sets.items():
            cv = run_trees.cross_validate(run_trees.Logistic, x[columns], labels, splits)
            cv["column_set"] = name
            cv["scheme"] = scheme
            cv["n_held"] = [len(held) for _fit, held in splits]
            parts.append(cv[SCORE_COLUMNS])
    scores = pd.concat(parts, ignore_index=True)

    summary = (scores.groupby(["column_set", "scheme"], sort=False)
               .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
                    pr_auc_mean=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"))
               .reset_index()[SUMMARY_COLUMNS])
    tables = {
        "cv_scores": scores,
        "summary": summary,
        "paired_vs_A": paired_vs_reference(scores),
        "no_canonical_match": no_canonical_match_table(x, labels),
    }
    out_dir = Path(results_dir) / OUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    return tables


def main():
    train, _validation = data.get_split()
    del _validation  # the validation table is not used anywhere in this script
    tables = run(train, RESULTS_DIR)
    print(f"train rows: {len(train)} (validation not used)\n")
    for name in ("summary", "paired_vs_A", "no_canonical_match"):
        print(f"== {name}")
        print(tables[name].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print()
    print(f"Saved in: {RESULTS_DIR / OUT_NAME}")


if __name__ == "__main__":
    main()
