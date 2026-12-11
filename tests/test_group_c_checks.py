"""Tests for src/group_c_checks.py: small hand-made tables, all offline."""
import pandas as pd
import pytest

from src import group_c_checks, run_trees


@pytest.fixture
def few_trees(monkeypatch):
    """The plumbing tests do not need 500 trees (the real setting is checked in test_run_trees.py)."""
    monkeypatch.setattr(run_trees, "N_TREES", 20)


def test_the_column_sets():
    a = ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer"]
    b = ["seed_1mm", "seed_gu", "align_score", "align_seed_score", "align_supp_score"]
    assert group_c_checks.C == ["site_gc", "site_a", "site_longest_run"]
    assert group_c_checks.GC_SETS == {"A + B": a + b, "A + B + site_gc": a + b + ["site_gc"]}
    assert group_c_checks.SCHEMES == ["normal", "site"]


def test_gc_correlation_by_hand():
    features = pd.DataFrame({"align_score": [1, 2, 3, 1, 2, 3],
                             "site_gc": [0.1, 0.2, 0.3, 0.3, 0.2, 0.1]})
    labels = pd.Series([1, 1, 1, 0, 0, 0])
    table = group_c_checks.gc_correlation(features, labels).set_index("rows_of")
    # label 1: both go up together -> +1; label 0: one goes up, the other down -> -1
    # all: deviations of align -1, 0, 1, -1, 0, 1 and of gc -0.1, 0, 0.1, 0.1, 0, -0.1 -> the products add up to 0
    assert table["rows"].tolist() == [3, 3, 6]
    assert table["pearson"].tolist() == pytest.approx([1.0, -1.0, 0.0], abs=1e-12)
    assert table["spearman"].tolist() == pytest.approx([1.0, -1.0, 0.0], abs=1e-12)
    assert table["mean_align_score"].tolist() == pytest.approx([2.0, 2.0, 2.0])
    assert table["mean_site_gc"].tolist() == pytest.approx([0.2, 0.2, 0.2])


def test_logreg_gc_paired_by_hand():
    rows = []
    for name, values in {"A + B": [0.60, 0.70, 0.80], "A + B + site_gc": [0.70, 0.90, 0.80]}.items():
        for fold, value in enumerate(values, start=1):
            rows.append({"column_set": name, "scheme": "site", "fold": fold, "roc_auc": value, "pr_auc": value})
    paired = group_c_checks.logreg_gc_paired(pd.DataFrame(rows))
    # differences 0.1, 0.2, 0.0: mean 0.1, sd 0.1 (ddof=1), better in 2 of 3 folds
    assert paired["metric"].tolist() == ["roc_auc", "pr_auc"]
    row = paired.iloc[0]
    assert row["scheme"] == "site"
    assert row["mean_difference"] == pytest.approx(0.1) and row["sd_difference"] == pytest.approx(0.1)
    assert (row["folds_better"], row["folds"]) == (2, 3)


def test_coefficients_per_sd():
    features = pd.DataFrame({name: [0, 1, 0, 1, 0, 1, 0, 1] for name in run_trees.FEATURE_GROUPS["A"]})
    features = features.assign(seed_1mm=[0, 0, 1, 1, 0, 0, 1, 1], seed_gu=[0, 1, 1, 0, 0, 1, 1, 0],
                               align_score=[10, 30, 12, 35, 14, 33, 11, 31],
                               align_seed_score=[2, 8, 3, 9, 2, 7, 3, 8], align_supp_score=[1, 4, 2, 5, 1, 4, 2, 3],
                               site_gc=[0.3, 0.5, 0.4, 0.6, 0.3, 0.5, 0.4, 0.7])
    labels = pd.Series([0, 1, 0, 1, 0, 1, 1, 0])
    table = group_c_checks.logreg_gc_coefficients(features, labels).set_index("feature")
    assert list(table.index) == group_c_checks.GC_SETS["A + B + site_gc"]
    # the score columns are standardized by run_trees.Logistic: already per sd
    assert table.loc["align_score", "sd_of_feature"] == 1.0
    assert table.loc["align_score", "coefficient_per_sd"] == table.loc["align_score", "coefficient"]
    # site_gc is not: per sd = coefficient x sd (ddof 0) of the column
    sd = features["site_gc"].std(ddof=0)
    assert table.loc["site_gc", "sd_of_feature"] == pytest.approx(sd)
    assert table.loc["site_gc", "coefficient_per_sd"] == pytest.approx(table.loc["site_gc", "coefficient"] * sd)


def test_run_writes_the_tables_and_the_reference_is_logreg_ab(grouped_table, tmp_path, few_trees):
    tables = group_c_checks.run(grouped_table, tmp_path)
    for name in tables:
        assert (tmp_path / "group_c_checks" / f"{name}.csv").exists()

    c_alone = tables["c_alone"]
    assert list(zip(c_alone["labels"], c_alone["scheme"])) == [
        ("real", "normal"), ("real", "site"), ("shuffled", "normal"), ("shuffled", "site")]
    assert c_alone[["roc_auc_mean", "pr_auc_mean"]].notna().all().all()

    # "A + B" in the normal folds is exactly logreg_AB of run_trees
    scores = tables["logreg_gc_scores"]
    mine = scores[(scores["column_set"] == "A + B") & (scores["scheme"] == "normal")].reset_index(drop=True)
    direct = run_trees.cross_validate(run_trees.Logistic, run_trees.feature_table(grouped_table, "AB"),
                                      grouped_table["label"])
    assert mine["roc_auc"].tolist() == direct["roc_auc"].tolist()
    assert len(scores) == 2 * 2 * 5
    assert len(tables["logreg_gc_paired"]) == 2 * 2
    assert "site_gc" in set(tables["logreg_gc_coefficients"]["feature"])


def test_c_alone_in_the_normal_folds_is_the_leakage_check_number(grouped_table, few_trees):
    # the same forest, columns and folds as leakage_check.group_c_alone: the same numbers
    from src import leakage_check
    features = run_trees.feature_table(grouped_table, "ABC")
    mine = group_c_checks.c_alone(grouped_table, features, schemes=["normal"]).set_index("labels")
    theirs = leakage_check.group_c_alone(grouped_table).set_index("labels")
    for labels in ("real", "shuffled"):
        assert mine.loc[labels, "roc_auc_mean"] == pytest.approx(theirs.loc[labels, "roc_auc_mean"], abs=0)
