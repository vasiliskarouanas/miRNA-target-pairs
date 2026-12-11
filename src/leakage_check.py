"""Train-only check: do the sites and miRNAs repeat, and what does that say about the label?

Why: in the train table the same site and the same miRNA appear in many rows. If rows that
share a site tend to have the OPPOSITE label, a model can learn "I have seen this site" instead
of "this miRNA binds this site" (site memorization), and any feature that names the site
(e.g. the composition of the site, group C) can help for that reason alone.

Three small tables, written into results/leakage_check/ (the validation table that
data.get_split() also returns is never used):

  identity.csv              for the site and for the miRNA: how many rows share it with another
                            row, and how well the label share of the OTHER rows with the same key
                            predicts the label of a row (leave-one-out ROC-AUC). 0.5 = no relation,
                            below 0.5 = the rows with the same key tend to have the opposite label.
                            The last column is the same number with the labels shuffled (seed 42),
                            as a control: it must be close to 0.5.
  group_c_alone.csv         random forest (500 trees) on group C alone, the same 5 folds as every
                            model, with the real and with shuffled labels (control), and how many
                            different values the 3 columns of C take for how many different sites.
  paired_cv_differences.csv the CV ROC-AUC of two experiments, fold by fold (the folds are the
                            same, so the differences are paired): mean, sd, and in how many folds
                            the first one is better. Reads results/<experiment>/cv_scores.csv.

Run from the repository root:
    python -m src.leakage_check
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import data, run_trees

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_NAME = "leakage_check"
SEED = data.SEED

IDENTITY_COLUMNS = ["what", "different", "rows", "rows_sharing", "share_rows_sharing",
                    "loo_roc_auc_sharing", "loo_roc_auc_all", "null_loo_roc_auc_sharing"]
C_ALONE_COLUMNS = ["labels", "roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd",
                   "different_c_values", "different_sites"]
PAIRED_COLUMNS = ["first", "second", "mean_difference", "sd_difference", "folds_first_better", "folds"]

# (first, second): the differences that the NOTES.md entries of PR 2 quote
PAIRS = [
    ("logreg_AB", "logreg_A_canonical"),
    ("rf_A", "logreg_A_canonical"),
    ("rf_AB", "rf_A"),
    ("rf_ABC", "rf_AB"),
    ("logreg_AB", "rf_AB"),
    ("logreg_AB", "rf_ABC"),
]


def shuffled(labels, seed=SEED):
    """The same labels in a random order (a control: any relation to the site or the features is gone)."""
    return pd.Series(np.random.default_rng(seed).permutation(labels.to_numpy()), index=labels.index)


# ---------- identity of the site and of the miRNA ----------

def other_rows_label_share(keys, labels):
    """For each row: the share of label 1 among the OTHER rows with the same key (NaN if there is none)."""
    total = labels.groupby(keys).transform("sum")
    others = labels.groupby(keys).transform("size") - 1
    return (total - labels) / others.where(others > 0)


def identity_row(keys, labels, what):
    """One line of identity.csv. `keys` = the site (or the miRNA) of each row, `labels` = the 0/1 labels."""
    share = other_rows_label_share(keys, labels)
    has_others = share.notna()
    null_labels = shuffled(labels)
    null_share = other_rows_label_share(keys, null_labels)
    return {
        "what": what,
        "different": int(keys.nunique()),
        "rows": len(keys),
        "rows_sharing": int(has_others.sum()),
        "share_rows_sharing": float(has_others.mean()),
        # rows that share their key with at least one other row
        "loo_roc_auc_sharing": float(roc_auc_score(labels[has_others], share[has_others])),
        # all rows; a row with no other row gets the label share of the whole table
        "loo_roc_auc_all": float(roc_auc_score(labels, share.fillna(labels.mean()))),
        "null_loo_roc_auc_sharing": float(roc_auc_score(null_labels[has_others], null_share[has_others])),
    }


def identity_table(train):
    rows = [identity_row(train["gene"], train["label"], "site"),
            identity_row(train["noncodingRNA"], train["label"], "miRNA")]
    return pd.DataFrame(rows, columns=IDENTITY_COLUMNS)


# ---------- group C alone ----------

def group_c_alone(train):
    """Random forest on the 3 columns of group C only, 5-fold CV inside train (real and shuffled labels)."""
    x = run_trees.feature_table(train, "C")
    rows = []
    for name, labels in [("real", train["label"]), ("shuffled", shuffled(train["label"]))]:
        cv = run_trees.cross_validate(run_trees.Forest, x, labels)
        rows.append({
            "labels": name,
            "roc_auc_mean": float(cv["roc_auc"].mean()), "roc_auc_sd": float(cv["roc_auc"].std()),
            "pr_auc_mean": float(cv["pr_auc"].mean()), "pr_auc_sd": float(cv["pr_auc"].std()),
            "different_c_values": len(x.drop_duplicates()),
            "different_sites": int(train["gene"].nunique()),
        })
    return pd.DataFrame(rows, columns=C_ALONE_COLUMNS)


# ---------- paired differences of two experiments ----------

def paired_difference(scores_first, scores_second):
    """Fold-by-fold difference (first minus second): mean, sd (ddof=1) and the folds where the first is better."""
    difference = np.asarray(scores_first, dtype=float) - np.asarray(scores_second, dtype=float)
    return {
        "mean_difference": float(difference.mean()),
        "sd_difference": float(difference.std(ddof=1)),
        "folds_first_better": int((difference > 0).sum()),
        "folds": len(difference),
    }


def paired_table(results_dir=RESULTS_DIR, pairs=PAIRS):
    """The paired CV ROC-AUC differences of the experiments in results/<name>/cv_scores.csv."""
    results_dir = Path(results_dir)
    rows = []
    for first, second in pairs:
        a = pd.read_csv(results_dir / first / "cv_scores.csv")
        b = pd.read_csv(results_dir / second / "cv_scores.csv")
        if a["fold"].tolist() != b["fold"].tolist():
            raise ValueError(f"{first} and {second} are not on the same folds: {a['fold'].tolist()} and {b['fold'].tolist()}")
        rows.append({"first": first, "second": second,
                     **paired_difference(a["roc_auc"], b["roc_auc"])})
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


# ---------- everything ----------

def run(train, results_dir=RESULTS_DIR):
    """Make the three tables from the TRAIN table, write them to <results_dir>/leakage_check/, return them."""
    tables = {
        "identity": identity_table(train),
        "group_c_alone": group_c_alone(train),
        "paired_cv_differences": paired_table(results_dir),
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
    for name, table in tables.items():
        print(f"== {name}")
        print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print()
    print(f"Saved in: {RESULTS_DIR / OUT_NAME}")


if __name__ == "__main__":
    main()
