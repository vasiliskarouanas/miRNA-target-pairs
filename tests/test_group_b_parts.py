"""Tests for src/group_b_parts.py: small hand-made tables, all offline."""
import pandas as pd
import pytest

from src import group_b_parts, run_trees

A_COLUMNS = ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer"]   # written by hand, as in test_run_trees.py


def test_column_sets_are_written_down_here_and_in_the_script():
    expected = {
        "A": A_COLUMNS,
        "A + seed_1mm + seed_gu": A_COLUMNS + ["seed_1mm", "seed_gu"],
        "A + align_score": A_COLUMNS + ["align_score"],
        "A + 3 alignment scores": A_COLUMNS + ["align_score", "align_seed_score", "align_supp_score"],
        "A + B": A_COLUMNS + ["seed_1mm", "seed_gu", "align_score", "align_seed_score", "align_supp_score"],
        "align_score alone": ["align_score"],
    }
    assert group_b_parts.COLUMN_SETS == expected
    assert list(group_b_parts.COLUMN_SETS) == list(expected)      # and in this order
    assert group_b_parts.SCHEMES == ["normal", "site"]


def test_no_canonical_match_table_by_hand():
    zero = [0, 0, 0, 0, 0]
    rows = [
        # canonical flags,  seed_1mm, seed_gu, label
        (zero, 0, 0, 1),                 # 0: no canonical match
        (zero, 1, 0, 1),                 # 1: no match, seed_1mm
        (zero, 1, 0, 0),                 # 2: no match, seed_1mm
        (zero, 1, 0, 1),                 # 3: no match, seed_1mm
        (zero, 0, 1, 1),                 # 4: no match, seed_gu
        (zero, 0, 1, 0),                 # 5: no match, seed_gu
        ([0, 0, 0, 1, 0], 1, 0, 0),      # 6: a 6mer, so it is left out of every line
        ([1, 1, 1, 1, 1], 0, 1, 1),      # 7: an 8mer, left out
    ]
    x = pd.DataFrame([flags + [mm, gu] for flags, mm, gu, _ in rows], columns=A_COLUMNS + ["seed_1mm", "seed_gu"])
    labels = pd.Series([row[3] for row in rows])
    table = group_b_parts.no_canonical_match_table(x, labels)
    # no canonical match: rows 0-5, labels 1,1,0,1,1,0 -> 4 of 6; with seed_1mm: rows 1-3 -> 2 of 3; with seed_gu: rows 4, 5 -> 1 of 2
    assert table["what"].tolist() == ["no canonical match, all", "no canonical match and seed_1mm = 1",
                                      "no canonical match and seed_gu = 1"]
    assert table["pairs"].tolist() == [6, 3, 2]
    assert table["share_label_1"].tolist() == pytest.approx([4 / 6, 2 / 3, 1 / 2])


def test_paired_vs_reference_by_hand():
    rows = []
    for name, values in {"A": [0.60, 0.70, 0.80], "A + B": [0.70, 0.90, 0.80]}.items():
        for fold, value in enumerate(values, start=1):
            rows.append({"column_set": name, "scheme": "normal", "fold": fold, "n_held": 10,
                         "roc_auc": value, "pr_auc": value})
    paired = group_b_parts.paired_vs_reference(pd.DataFrame(rows))
    # differences 0.1, 0.2, 0.0: mean 0.1, sd 0.1 (ddof=1), better in 2 of 3 folds
    assert len(paired) == 1
    row = paired.iloc[0]
    assert (row["scheme"], row["column_set"], row["reference"]) == ("normal", "A + B", "A")
    assert row["mean_difference"] == pytest.approx(0.1) and row["sd_difference"] == pytest.approx(0.1)
    assert (row["folds_better"], row["folds"]) == (2, 3)


def test_run_gives_what_run_trees_gives_for_the_same_columns(grouped_table, tmp_path):
    tables = group_b_parts.run(grouped_table, tmp_path)
    out_dir = tmp_path / "group_b_parts"
    for name in ("cv_scores", "summary", "paired_vs_A", "no_canonical_match"):
        assert (out_dir / f"{name}.csv").exists()

    scores = tables["cv_scores"]
    assert len(scores) == 6 * 2 * 5                                   # 6 column sets, 2 schemes, 5 folds
    labels = grouped_table["label"]
    for name, groups in [("A", "A"), ("A + B", "AB")]:
        direct = run_trees.cross_validate(run_trees.Logistic, run_trees.feature_table(grouped_table, groups), labels)
        mine = scores[(scores["column_set"] == name) & (scores["scheme"] == "normal")].reset_index(drop=True)
        assert mine["roc_auc"].tolist() == direct["roc_auc"].tolist()
        assert mine["pr_auc"].tolist() == direct["pr_auc"].tolist()

    # the `site` scheme holds out whole groups of similar sites: 5 folds that together are all 98 rows
    in_site_scheme = scores[(scores["column_set"] == "A") & (scores["scheme"] == "site")]
    assert in_site_scheme["n_held"].sum() == 98

    assert list(tables["summary"].columns) == group_b_parts.SUMMARY_COLUMNS and len(tables["summary"]) == 12
    assert len(tables["paired_vs_A"]) == 5 * 2                        # 5 column sets against A, in 2 schemes
    assert tables["no_canonical_match"]["pairs"].iloc[0] > 0
