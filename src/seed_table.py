"""Biology check on the TRAIN set only.

For each strongest canonical seed match type: how many pairs have it and what
share of them has label 1. Writes results/seed_table_train.csv and prints the
table. The validation table that data.get_split() also returns is never used.

Run from the repository root:
    python -m src.seed_table
"""
from pathlib import Path

import pandas as pd

from src import data, features

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_FILE = RESULTS_DIR / "seed_table_train.csv"

COLUMNS = ["strongest_seed_match", "pairs", "share_of_all_pairs", "label_1", "label_0", "share_label_1"]


def build_table(train):
    """One row per strongest seed match type (+ "none"), then a row ALL_train."""
    strongest = pd.Series(
        [features.strongest_seed_match(mirna, site)[0]
         for mirna, site in zip(train["noncodingRNA"], train["gene"])],
        index=train.index,
    )

    def row(name, selected):
        labels = train.loc[selected, "label"]
        return {
            "strongest_seed_match": name,
            "pairs": len(labels),
            "share_of_all_pairs": len(labels) / len(train),
            "label_1": int((labels == 1).sum()),
            "label_0": int((labels == 0).sum()),
            "share_label_1": labels.mean() if len(labels) > 0 else float("nan"),
        }

    rows = [row(name, strongest == name) for name in features.SEED_TYPES + ["none"]]
    rows.append(row("ALL_train", strongest.notna()))
    return pd.DataFrame(rows, columns=COLUMNS)


def format_table(table):
    """Markdown table for the screen."""
    lines = ["| strongest seed match | pairs | share of all pairs | label 1 | label 0 | share label 1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['strongest_seed_match']} | {r['pairs']} | {r['share_of_all_pairs']:.1%} | "
                     f"{r['label_1']} | {r['label_0']} | {r['share_label_1']:.1%} |")
    return "\n".join(lines)


def main():
    train, _validation = data.get_split()
    del _validation  # the validation table is not used anywhere in this script
    table = build_table(train)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_FILE, index=False)
    print(f"train rows: {len(train)} (validation not used)\n")
    print(format_table(table))
    print(f"\nSaved: {OUT_FILE}")


if __name__ == "__main__":
    main()
