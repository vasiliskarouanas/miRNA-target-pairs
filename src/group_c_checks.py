"""Two checks on group C (composition of the site), TRAIN only (the validation table is not used).

1. Group C alone: random forest (500 trees, the run_trees settings) on the 3 columns of C, in the normal and in
   the site-grouped CV (src/grouped_cv.py), with the real labels and with shuffled labels (seed 42, a control).
   In the normal CV C alone was below chance (0.3985, leakage check). If it goes to about 0.5 when no identical
   or similar site is in the fitting part, that part was site memorization.

2. A HYPOTHESIS of Vasilis (2026-12-11), not a fact: `align_score` favours GC-rich sites (a G-C pair scores 3,
   an A-U pair 2), and group C helps because it corrects this. Two looks at it:
   (a) the correlation of `align_score` with `site_gc`, separately in the positives, in the negatives and in all
       rows (Pearson and Spearman), and the mean of both columns in each class;
   (b) logistic regression on A+B + `site_gc` against the same on A+B (= logreg_AB), in the normal and in the
       site-grouped CV, paired fold by fold, and the coefficients of a fit on the whole train table.
   If the hypothesis is right one expects: `align_score` goes up with `site_gc` in both classes, adding `site_gc`
   to A+B helps in the folds, and `site_gc` gets a NEGATIVE coefficient next to `align_score`.

Run from the repository root:
    python -m src.group_c_checks
Writes into results/group_c_checks/:
    c_alone.csv  gc_correlation.csv  logreg_gc_scores.csv  logreg_gc_paired.csv  logreg_gc_coefficients.csv
"""
from pathlib import Path

import pandas as pd

from src import data, grouped_cv, leakage_check, run_trees

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_NAME = "group_c_checks"

SCHEMES = ["normal", "site"]
C = run_trees.FEATURE_GROUPS["C"]
AB = run_trees.FEATURE_GROUPS["A"] + run_trees.FEATURE_GROUPS["B"]
GC_SETS = {"A + B": AB, "A + B + site_gc": AB + ["site_gc"]}

C_ALONE_COLUMNS = ["labels", "scheme", "roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd"]
CORRELATION_COLUMNS = ["rows_of", "rows", "pearson", "spearman", "mean_align_score", "mean_site_gc"]
SCORE_COLUMNS = ["column_set", "scheme", "fold", "roc_auc", "pr_auc"]
PAIRED_COLUMNS = ["scheme", "metric", "mean_difference", "sd_difference", "folds_better", "folds"]
COEFFICIENT_COLUMNS = ["feature", "coefficient", "sd_of_feature", "coefficient_per_sd"]


def summary_row(cv, **keys):
    return {**keys, "roc_auc_mean": float(cv["roc_auc"].mean()), "roc_auc_sd": float(cv["roc_auc"].std()),
            "pr_auc_mean": float(cv["pr_auc"].mean()), "pr_auc_sd": float(cv["pr_auc"].std())}


def c_alone(train, features, schemes=SCHEMES):
    """Random forest on group C only, real and shuffled labels, in each scheme. One line per (labels, scheme)."""
    rows = []
    for name, labels in [("real", train["label"]), ("shuffled", leakage_check.shuffled(train["label"]))]:
        table = train.assign(label=labels)
        for scheme in schemes:
            splits = grouped_cv.make_splits(scheme, table)
            cv = run_trees.cross_validate(run_trees.Forest, features[C], labels, splits)
            rows.append(summary_row(cv, labels=name, scheme=scheme))
    return pd.DataFrame(rows, columns=C_ALONE_COLUMNS)


def gc_correlation(features, labels):
    """Correlation of align_score with site_gc in the positives, the negatives and all rows."""
    rows = []
    for name, mask in [("label 1", labels == 1), ("label 0", labels == 0), ("all", labels == labels)]:
        align, gc = features.loc[mask, "align_score"], features.loc[mask, "site_gc"]
        rows.append({"rows_of": name, "rows": int(mask.sum()),
                     "pearson": float(align.corr(gc)), "spearman": float(align.corr(gc, method="spearman")),
                     "mean_align_score": float(align.mean()), "mean_site_gc": float(gc.mean())})
    return pd.DataFrame(rows, columns=CORRELATION_COLUMNS)


def logreg_gc_scores(train, features, schemes=SCHEMES):
    """Logistic regression on A+B and on A+B + site_gc, the same folds for both, in each scheme."""
    labels = train["label"]
    parts = []
    for scheme in schemes:
        splits = grouped_cv.make_splits(scheme, train)
        for name, columns in GC_SETS.items():
            cv = run_trees.cross_validate(run_trees.Logistic, features[columns], labels, splits)
            cv["column_set"] = name
            cv["scheme"] = scheme
            parts.append(cv[SCORE_COLUMNS])
    return pd.concat(parts, ignore_index=True)


def logreg_gc_paired(scores):
    """(A+B + site_gc) minus (A+B), fold by fold, in each scheme, for ROC-AUC and PR-AUC."""
    rows = []
    for scheme in scores["scheme"].unique():
        with_gc = scores[(scores["scheme"] == scheme) & (scores["column_set"] == "A + B + site_gc")].sort_values("fold")
        without = scores[(scores["scheme"] == scheme) & (scores["column_set"] == "A + B")].sort_values("fold")
        for metric in ("roc_auc", "pr_auc"):
            difference = leakage_check.paired_difference(with_gc[metric], without[metric])
            rows.append({"scheme": scheme, "metric": metric,
                         "mean_difference": difference["mean_difference"],
                         "sd_difference": difference["sd_difference"],
                         "folds_better": difference["folds_first_better"], "folds": difference["folds"]})
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def logreg_gc_coefficients(features, labels):
    """Coefficients of the logistic regression on A+B + site_gc fitted on the whole TRAIN table.

    run_trees.Logistic standardizes only the 3 score columns of B, so their coefficients are already per sd;
    the others (the 0/1 flags and site_gc, a fraction 0-1) are per unit, and `coefficient_per_sd` multiplies
    them by the sd of the column, so that all can be compared.
    """
    columns = GC_SETS["A + B + site_gc"]
    model = run_trees.Logistic().fit(features[columns], labels)
    rows = []
    for name in columns:
        coefficient = float(model.coefficients[name])
        if name in run_trees.SCORE_COLUMNS:
            sd, per_sd = 1.0, coefficient
        else:
            sd = float(features[name].std(ddof=0))
            per_sd = coefficient * sd
        rows.append({"feature": name, "coefficient": coefficient, "sd_of_feature": sd, "coefficient_per_sd": per_sd})
    return pd.DataFrame(rows, columns=COEFFICIENT_COLUMNS)


def run(train, results_dir=RESULTS_DIR):
    """All the tables from the TRAIN table, written to <results_dir>/group_c_checks/, and returned."""
    train = train.reset_index(drop=True)
    features = run_trees.feature_table(train, "ABC")
    scores = logreg_gc_scores(train, features)
    tables = {
        "c_alone": c_alone(train, features),
        "gc_correlation": gc_correlation(features, train["label"]),
        "logreg_gc_scores": scores,
        "logreg_gc_paired": logreg_gc_paired(scores),
        "logreg_gc_coefficients": logreg_gc_coefficients(features, train["label"]),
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
    summary = (tables["logreg_gc_scores"].groupby(["column_set", "scheme"], sort=False)
               .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
                    pr_auc_mean=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std")).reset_index())
    for name, table in [("c_alone", tables["c_alone"]), ("gc_correlation", tables["gc_correlation"]),
                        ("logreg_gc (mean, sd of the 5 folds)", summary),
                        ("logreg_gc_paired (A+B + site_gc minus A+B)", tables["logreg_gc_paired"]),
                        ("logreg_gc_coefficients (fit on all train)", tables["logreg_gc_coefficients"])]:
        print(f"== {name}")
        print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print()
    print(f"Saved in: {RESULTS_DIR / OUT_NAME}")


if __name__ == "__main__":
    main()
