"""Grouped cross-validation inside TRAIN: do the scores survive when the held-out part has NEW sites / miRNAs?

Why: in the train table the same site (75% of the rows) and the same miRNA (99%) appear in many rows, and rows
with the same site tend to have the opposite label (NOTES.md, leakage check). In the normal CV a model can
profit from seeing the site of a held-out row in the fitting part. Here whole groups go to the same side.

Four schemes, all on the 6512 TRAIN rows (the validation table is never used here):
  normal      the 5 stratified folds (seed 42) of every other experiment
  site        sites that are SIMILAR are one group (see below); StratifiedGroupKFold, 5 folds, seed 42.
              This is the main grouped scheme.
  site_exact  only the identical 50-nt sequence is one group; the same folds method. A check: if it gives
              about the same scores as `site`, the choice of the similarity does not matter.
  mirna       the identical miRNA sequence is one group; GroupKFold, 5 folds. GroupKFold and not
              StratifiedGroupKFold because every miRNA has about 50% label 1 already, so the stratification
              gives no control over the size of the folds (held-out folds of 288 to 2200 rows at seed 42).
              GroupKFold has no randomness, so there is no seed.

Similar sites: two sites are similar when they can be laid on each other WITHOUT gaps, shifted by at most
MAX_SHIFT nt, with an overlap of at least MIN_OVERLAP nt, and MORE than IDENTITY of the overlapping positions
are the same letter. Similarity is passed on along chains (A~B and B~C: A, B, C are one group).
  IDENTITY = 0.90 is the threshold of the miRBench paper (as read by Vasilis; how the paper measures it - tool,
  gaps - was not checked, so ours may differ).  MAX_SHIFT = 5 and MIN_OVERLAP = 45 are OUR choices.

The groups are numbered by the sorted sequences, so the folds do not depend on the order of the rows.

Models: rule_A_canonical, logreg_AB, rf_AB, rf_ABC (src/run_trees.py, the same settings as before). Nothing is
tuned, nothing is selected here.

Run from the repository root:
    python -m src.grouped_cv
Writes into results/grouped_cv/:
    cv_scores.csv         model, scheme, fold, n_held (rows held out), roc_auc, pr_auc
    summary.csv           mean and sd (ddof=1) over the 5 folds, smallest and largest held-out fold
    paired_differences.csv  the same folds -> fold-by-fold differences between two models
    groups.csv            how many groups each scheme has and how big they are
    overlap.csv           the check that the schemes do what they say: how many held-out rows have an identical
                          or similar site, or the same miRNA, in the fitting part of their fold
and checks that the `normal` scheme gives exactly the numbers of results/<model>/cv_scores.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src import data, leakage_check, run_trees

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_NAME = "grouped_cv"
SEED = data.SEED
N_FOLDS = run_trees.N_FOLDS

IDENTITY = 0.90     # from the miRBench paper (as read by Vasilis; the paper's exact method was not checked)
MAX_SHIFT = 5       # ours
MIN_OVERLAP = 45    # ours

SCHEMES = ["normal", "site", "site_exact", "mirna"]
SCHEME_NAMES = {
    "normal": "normal CV (stratified)",
    "site": "grouped by site (similar sites)",
    "site_exact": "grouped by site (exact, check)",
    "mirna": "grouped by miRNA (exact)",
}
GROUPED_SCHEMES = ["site", "site_exact", "mirna"]
MODEL_NAMES = ["rule", "logreg_ab", "rf_ab", "rf_abc"]   # names on the command line of run_trees

# (first, second): the differences to look at, by results folder name
PAIRS = [
    ("logreg_AB", "rule_A_canonical"),
    ("rf_AB", "rule_A_canonical"),
    ("rf_ABC", "rf_AB"),
    ("logreg_AB", "rf_AB"),
    ("logreg_AB", "rf_ABC"),
]

SCORE_COLUMNS = ["model", "scheme", "fold", "n_held", "roc_auc", "pr_auc"]
SUMMARY_COLUMNS = ["model", "scheme", "roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd",
                   "held_min", "held_max"]
PAIRED_COLUMNS = ["scheme", "first", "second", "metric", "mean_difference", "sd_difference",
                  "folds_first_better", "folds"]
GROUP_COLUMNS = ["scheme", "groups", "rows", "singleton_groups", "rows_in_larger_groups", "largest_group_rows"]
OVERLAP_COLUMNS = ["scheme", "held_rows", "identical_site_in_fit", "similar_site_in_fit", "same_mirna_in_fit"]


# ---------- similar sites ----------

_LETTER_CODES = np.full(256, -1, dtype=np.int16)
for _code, _letter in enumerate("ACGT"):
    _LETTER_CODES[ord(_letter)] = _code


def one_hot(sequences):
    """Array (number of sequences, length, 4) of 0/1. All sequences must have the same length, only A/C/G/T."""
    sequences = list(sequences)
    if not sequences:
        raise ValueError("no sequences")
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1:
        raise ValueError(f"the sequences must all have the same length, found {sorted(lengths)}")
    length = lengths.pop()
    try:
        raw = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    except UnicodeEncodeError:
        raise ValueError("the sequences must have only the letters A, C, G, T") from None
    codes = _LETTER_CODES[raw]
    if (codes < 0).any():
        raise ValueError("the sequences must have only the letters A, C, G, T")
    codes = codes.reshape(len(sequences), length)
    table = np.zeros((len(sequences), length, 4), dtype=np.float32)
    table[np.arange(len(sequences))[:, None], np.arange(length)[None, :], codes] = 1
    return table


def similar_sites(sites_a, sites_b, max_shift=MAX_SHIFT, min_overlap=MIN_OVERLAP, identity=IDENTITY):
    """Table of True/False: [i, j] = site i of `sites_a` is similar to site j of `sites_b`.

    Similar = laid on each other without gaps, shifted by 0 to `max_shift` nt (either way), an overlap of at
    least `min_overlap` nt, and MORE than `identity` of the overlapping positions are the same letter.
    A site is always similar to itself and to its identical copies.
    """
    a, b = one_hot(sites_a), one_hot(sites_b)
    length = a.shape[1]
    if b.shape[1] != length:
        raise ValueError(f"the two lists have different site lengths: {length} and {b.shape[1]}")
    if min_overlap > length:
        raise ValueError(f"min_overlap {min_overlap} is longer than the sites ({length} nt)")
    result = np.zeros((len(a), len(b)), dtype=bool)
    for shift in range(max_shift + 1):
        overlap = length - shift
        if overlap < min_overlap:
            break
        # more than identity * overlap equal letters (the 1e-9 keeps 45.0000000001 from counting as more than 45)
        needed = np.floor(identity * overlap + 1e-9) + 1
        placements = [(slice(shift, None), slice(0, overlap))]            # a moved `shift` nt to the left of b
        if shift:
            placements.append((slice(0, overlap), slice(shift, None)))    # and the other way round
        for a_part, b_part in placements:
            equal_letters = a[:, a_part, :].reshape(len(a), -1) @ b[:, b_part, :].reshape(len(b), -1).T
            result |= equal_letters >= needed
    return result


def site_group_ids(sites, max_shift=MAX_SHIFT, min_overlap=MIN_OVERLAP, identity=IDENTITY):
    """Group number of each row: similar sites (also through a chain) are one group.

    The groups are numbered by the first of their sites in sorted order, so the numbers do not depend on the
    order of the rows.
    """
    sites = pd.Series(sites)
    different = np.array(sorted(set(sites)))
    similar = similar_sites(different, different, max_shift, min_overlap, identity)
    _count, component = connected_components(csr_matrix(similar), directed=False)
    first_site = pd.Series(np.arange(len(different))).groupby(component).transform("min").to_numpy()
    number = np.unique(first_site, return_inverse=True)[1]
    return sites.map(dict(zip(different, number))).astype(int)


def exact_group_ids(values):
    """Group number of each row = the rank of its value among the sorted different values."""
    values = pd.Series(values)
    rank = {value: number for number, value in enumerate(sorted(set(values)))}
    return values.map(rank).astype(int)


# ---------- the schemes ----------

def group_ids(scheme, table):
    """Group number of each row of the TRAIN table for a grouped scheme."""
    if scheme == "site":
        return site_group_ids(table["gene"])
    if scheme == "site_exact":
        return exact_group_ids(table["gene"])
    if scheme == "mirna":
        return exact_group_ids(table["noncodingRNA"])
    raise ValueError(f"{scheme!r} is not a grouped scheme, the grouped schemes are {GROUPED_SCHEMES}")


def make_splits(scheme, table):
    """The 5 (fit_rows, held_rows) of one scheme on the TRAIN table (positions of the rows, in table order)."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}, the schemes are {SCHEMES}")
    labels = table["label"].to_numpy()
    placeholder = np.zeros(len(table))
    if scheme == "normal":
        return list(run_trees.make_folds().split(placeholder, labels))
    groups = group_ids(scheme, table).to_numpy()
    if scheme == "mirna":
        return list(GroupKFold(n_splits=N_FOLDS).split(placeholder, labels, groups))
    return list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                .split(placeholder, labels, groups))


def overlap_table(table, splits_by_scheme):
    """Do the splits do what they say? For each scheme, over all 5 folds: how many held-out rows have, in the
    FITTING part of their fold, an identical site / a similar site / the same miRNA.

    A grouped scheme must give 0 for the thing it groups by (`site`: 0 identical and 0 similar; `site_exact`:
    0 identical; `mirna`: 0 for the same miRNA).
    """
    rows = []
    for scheme, splits in splits_by_scheme.items():
        counts = {"identical": 0, "similar": 0, "mirna": 0, "held": 0}
        for fit, held in splits:
            fit_sites = np.array(sorted(set(table["gene"].iloc[fit])))
            held_row_sites = table["gene"].iloc[held]
            held_sites = np.array(sorted(set(held_row_sites)))
            identical = dict(zip(held_sites, np.isin(held_sites, fit_sites)))
            similar = dict(zip(held_sites, similar_sites(held_sites, fit_sites).any(axis=1)))
            counts["identical"] += int(held_row_sites.map(identical).sum())
            counts["similar"] += int(held_row_sites.map(similar).sum())
            counts["mirna"] += int(table["noncodingRNA"].iloc[held].isin(set(table["noncodingRNA"].iloc[fit])).sum())
            counts["held"] += len(held)
        rows.append({"scheme": scheme, "held_rows": counts["held"],
                     "identical_site_in_fit": counts["identical"], "similar_site_in_fit": counts["similar"],
                     "same_mirna_in_fit": counts["mirna"]})
    return pd.DataFrame(rows, columns=OVERLAP_COLUMNS)


def describe_groups(ids):
    """How many groups, and how big (in rows)."""
    sizes = pd.Series(ids).value_counts()
    return {"groups": len(sizes), "rows": int(sizes.sum()),
            "singleton_groups": int((sizes == 1).sum()),
            "rows_in_larger_groups": int(sizes[sizes > 1].sum()),
            "largest_group_rows": int(sizes.max())}


# ---------- running the models ----------

def columns_of(groups):
    """The feature columns of the groups (e.g. "AB"), in order."""
    return [name for group in groups for name in run_trees.FEATURE_GROUPS[group]]


def summary_table(scores):
    rows = []
    for (model, scheme), part in scores.groupby(["model", "scheme"], sort=False):
        rows.append({
            "model": model, "scheme": scheme,
            "roc_auc_mean": float(part["roc_auc"].mean()), "roc_auc_sd": float(part["roc_auc"].std()),
            "pr_auc_mean": float(part["pr_auc"].mean()), "pr_auc_sd": float(part["pr_auc"].std()),
            "held_min": int(part["n_held"].min()), "held_max": int(part["n_held"].max()),
        })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def paired_table(scores, pairs=PAIRS):
    """Fold-by-fold differences (first minus second) inside each scheme: the folds are the same, so they are paired."""
    rows = []
    for scheme in scores["scheme"].unique():
        for first, second in pairs:
            parts = {name: scores[(scores["model"] == name) & (scores["scheme"] == scheme)].sort_values("fold")
                     for name in (first, second)}
            if parts[first].empty or parts[second].empty:
                continue
            for metric in ("roc_auc", "pr_auc"):
                rows.append({"scheme": scheme, "first": first, "second": second, "metric": metric,
                             **leakage_check.paired_difference(parts[first][metric], parts[second][metric])})
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def run(train, results_dir=RESULTS_DIR, model_names=MODEL_NAMES, schemes=SCHEMES):
    """Run the models in every scheme on the TRAIN table, write the five tables, return them."""
    train = train.reset_index(drop=True)
    labels = train["label"]
    full_features = run_trees.feature_table(train, "ABC")   # every model takes its own columns from this
    splits = {scheme: make_splits(scheme, train) for scheme in schemes}

    parts = []
    for name in model_names:
        folder, model_class, groups = run_trees.MODELS[name]
        x = full_features[columns_of(groups)]
        for scheme in schemes:
            cv = run_trees.cross_validate(model_class, x, labels, splits[scheme])
            cv["model"] = folder
            cv["scheme"] = scheme
            cv["n_held"] = [len(held) for _fit, held in splits[scheme]]
            parts.append(cv[SCORE_COLUMNS])
    scores = pd.concat(parts, ignore_index=True)

    group_rows = [{"scheme": scheme, **describe_groups(group_ids(scheme, train))}
                  for scheme in schemes if scheme in GROUPED_SCHEMES]
    tables = {
        "cv_scores": scores,
        "summary": summary_table(scores),
        "paired_differences": paired_table(scores),
        "groups": pd.DataFrame(group_rows, columns=GROUP_COLUMNS),
        "overlap": overlap_table(train, splits),
    }
    out_dir = Path(results_dir) / OUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    return tables


def compare_with_saved(scores, results_dir=RESULTS_DIR):
    """Does the `normal` scheme give exactly the scores of results/<model>/cv_scores.csv? Return the problems (empty = OK)."""
    problems = []
    for model in scores["model"].unique():
        path = Path(results_dir) / model / "cv_scores.csv"
        if not path.exists():
            problems.append(f"{model}: {path} does not exist")
            continue
        saved = pd.read_csv(path).sort_values("fold")
        now = scores[(scores["model"] == model) & (scores["scheme"] == "normal")].sort_values("fold")
        if len(saved) != len(now) or not (
                np.allclose(saved["roc_auc"], now["roc_auc"], rtol=0, atol=1e-9)
                and np.allclose(saved["pr_auc"], now["pr_auc"], rtol=0, atol=1e-9)):
            problems.append(f"{model}: the normal CV is not the same as {path}")
    return problems


# ---------- printing ----------

def format_model_tables(tables):
    """One small table per model: the schemes side by side, ROC-AUC and PR-AUC (mean +- sd over the 5 folds)."""
    summary = tables["summary"]
    lines = []
    for model in summary["model"].unique():
        lines.append(f"== {model}")
        lines.append(f"{'scheme':36s} {'ROC-AUC':>17s} {'PR-AUC':>17s}   held-out rows per fold")
        for _, row in summary[summary["model"] == model].iterrows():
            held = f"{row['held_min']}" if row["held_min"] == row["held_max"] else f"{row['held_min']}-{row['held_max']}"
            lines.append(f"{SCHEME_NAMES[row['scheme']]:36s} {row['roc_auc_mean']:.4f} +- {row['roc_auc_sd']:.4f} "
                         f"{row['pr_auc_mean']:.4f} +- {row['pr_auc_sd']:.4f}   {held}")
        lines.append("")
    return "\n".join(lines)


def main():
    train, _validation = data.get_split()
    del _validation  # the validation table is not used anywhere in this script
    tables = run(train, RESULTS_DIR)
    print(f"train rows: {len(train)} (validation not used)\n")
    print("== groups")
    print(tables["groups"].to_string(index=False))
    print("\n== overlap (held-out rows that have ... in the fitting part of their fold)")
    print(tables["overlap"].to_string(index=False))
    print()
    print(format_model_tables(tables))
    print("== paired differences (first minus second, same folds)")
    print(tables["paired_differences"].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    problems = compare_with_saved(tables["cv_scores"], RESULTS_DIR)
    print()
    if problems:
        print("NORMAL CV DOES NOT MATCH THE SAVED SCORES:")
        for problem in problems:
            print("  ", problem)
        print(f"\nSaved in: {RESULTS_DIR / OUT_NAME}")
        sys.exit(1)
    print("check: the normal CV gives exactly the scores saved in results/<model>/cv_scores.csv")
    print(f"\nSaved in: {RESULTS_DIR / OUT_NAME}")


if __name__ == "__main__":
    main()
