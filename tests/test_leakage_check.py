"""Tests for src/leakage_check.py: small hand-made tables, all offline.

The expected values were worked out by hand (the working is in the comments).
"""
import math

import numpy as np
import pandas as pd
import pytest

from src import data, leakage_check, run_trees

LET7A = "TGAGGTAGTAGGTTGTATAGTT"
MIR92A = "TATTGCACTTGTCCCGGCCTGT"


@pytest.fixture
def few_trees(monkeypatch):
    """The plumbing tests do not need 500 trees (the real setting is checked in test_run_trees.py)."""
    monkeypatch.setattr(run_trees, "N_TREES", 20)


def series(values):
    return pd.Series(values)


# ---------- the label share of the OTHER rows with the same key ----------

def test_other_rows_label_share_by_hand():
    keys = series(["S1", "S1", "S1", "S2", "S2", "S3"])
    labels = series([1, 1, 0, 0, 1, 1])
    share = leakage_check.other_rows_label_share(keys, labels)
    # row 0 (S1): the others are rows 1, 2 with labels 1, 0 -> 0.5; row 1: rows 0, 2 -> 1, 0 -> 0.5
    # row 2 (S1): rows 0, 1 -> 1, 1 -> 1.0; row 3 (S2): the only other row is row 4 -> 1.0
    # row 4 (S2): the only other row is row 3 -> 0.0; row 5 (S3) has no other row -> nothing (NaN)
    assert share.iloc[:5].tolist() == [0.5, 0.5, 1.0, 1.0, 0.0]
    assert math.isnan(share.iloc[5])


def test_other_rows_label_share_does_not_count_the_row_itself():
    # two rows with the same key and opposite labels: each one sees only the other
    share = leakage_check.other_rows_label_share(series(["S", "S"]), series([1, 0]))
    assert share.tolist() == [0.0, 1.0]


# ---------- one line of the identity table ----------

# 7 rows. S1: labels 1, 0, 0; S2: labels 1, 1, 0; S3: one row (label 1), so it has no other row.
KEYS_7 = series(["S1", "S1", "S1", "S2", "S2", "S2", "S3"])
LABELS_7 = series([1, 0, 0, 1, 1, 0, 1])


def test_identity_row_counts():
    row = leakage_check.identity_row(KEYS_7, LABELS_7, "site")
    assert row["what"] == "site"
    assert row["different"] == 3
    assert row["rows"] == 7
    assert row["rows_sharing"] == 6
    assert row["share_rows_sharing"] == pytest.approx(6 / 7)


def test_identity_row_leave_one_out_roc_auc_by_hand():
    row = leakage_check.identity_row(KEYS_7, LABELS_7, "site")
    # score of each row = label share of the others of its key:
    #   S1: row 0 (label 1) -> (0+0)/2 = 0, row 1 (label 0) -> (1+0)/2 = 0.5, row 2 (label 0) -> 0.5
    #   S2: row 3 (label 1) -> (1+0)/2 = 0.5, row 4 (label 1) -> 0.5, row 5 (label 0) -> (1+1)/2 = 1
    # the 6 rows that share: positives 0, 0.5, 0.5; negatives 0.5, 0.5, 1 -> of the 9 pairs
    #   positive 0 wins 0, positive 0.5 ties twice (counts 0.5 each) -> 1 win, the other positive 0.5 -> 1 win
    #   AUC = (0 + 1 + 1) / 9 = 2/9
    assert row["loo_roc_auc_sharing"] == pytest.approx(2 / 9)
    # on all 7 rows: row 6 (no other row) gets the global label share 4/7 (0.5714), its label is 1
    #   positives 0, 0.5, 0.5, 0.5714; negatives 0.5, 0.5, 1 -> wins 0 + 1 + 1 + 2 = 4 of 12 pairs
    assert row["loo_roc_auc_all"] == pytest.approx(4 / 12)


def test_identity_row_the_same_site_with_opposite_labels_is_far_below_chance():
    # every site appears twice, once with label 1 and once with label 0: knowing the label of the other
    # row tells the opposite, so the leave-one-out ROC-AUC is exactly 0
    keys = series(["A", "A", "B", "B", "C", "C"])
    labels = series([1, 0, 0, 1, 1, 0])
    assert leakage_check.identity_row(keys, labels, "site")["loo_roc_auc_sharing"] == 0.0


def test_identity_row_a_site_with_one_label_is_far_above_chance():
    # sites A and B have only label 1, sites C and D only label 0: the other rows tell the label exactly
    keys = series(["A", "A", "B", "B", "C", "C", "D", "D"])
    labels = series([1, 1, 1, 1, 0, 0, 0, 0])
    assert leakage_check.identity_row(keys, labels, "site")["loo_roc_auc_sharing"] == 1.0


def test_identity_row_without_any_relation_is_close_to_chance_with_the_real_and_the_shuffled_labels():
    # negative control: 300 sites with 4 rows each and labels drawn without looking at the site
    rng = np.random.default_rng(0)
    keys = series(np.repeat([f"S{i}" for i in range(300)], 4))
    labels = series(rng.integers(0, 2, size=len(keys)))
    row = leakage_check.identity_row(keys, labels, "site")
    assert row["loo_roc_auc_sharing"] == pytest.approx(0.5, abs=0.06)
    assert row["null_loo_roc_auc_sharing"] == pytest.approx(0.5, abs=0.06)


def test_identity_row_the_shuffled_labels_remove_the_relation():
    # the labels of the "opposite" example above, shuffled, can not stay at exactly 0 on this larger table
    keys = series(np.repeat([f"S{i}" for i in range(200)], 2))
    labels = series(np.tile([1, 0], 200))  # every site: one 1 and one 0
    row = leakage_check.identity_row(keys, labels, "site")
    assert row["loo_roc_auc_sharing"] == 0.0
    assert row["null_loo_roc_auc_sharing"] == pytest.approx(0.5, abs=0.08)


def test_identity_row_is_repeatable():
    assert leakage_check.identity_row(KEYS_7, LABELS_7, "site") == leakage_check.identity_row(KEYS_7, LABELS_7, "site")


# ---------- the identity table of a train table ----------

def make_train(n=40):
    """n pairs: 4 sites made of one letter, 2 miRNAs. Every site has both labels."""
    sites = ["A" * 50, "C" * 50, "G" * 50, "T" * 50]
    rows = [(LET7A if i % 2 == 0 else MIR92A, sites[i % 4], (i // 4) % 2) for i in range(n)]
    return pd.DataFrame(rows, columns=["noncodingRNA", "gene", "label"])


def test_identity_table_has_one_row_for_the_site_and_one_for_the_mirna():
    table = leakage_check.identity_table(make_train())
    assert table["what"].tolist() == ["site", "miRNA"]
    assert table["different"].tolist() == [4, 2]
    assert table["rows"].tolist() == [40, 40]
    assert table["rows_sharing"].tolist() == [40, 40]
    assert list(table.columns) == leakage_check.IDENTITY_COLUMNS


# ---------- group C alone ----------

def test_group_c_alone_counts_different_values_by_hand(few_trees):
    # the sites A..A, C..C, G..G, T..T have (site_gc, site_a, site_longest_run) =
    # (0, 1, 50), (1, 0, 50), (1, 0, 50), (0, 0, 50): C and G look the same, so 3 values for 4 sites
    table = leakage_check.group_c_alone(make_train())
    assert table["labels"].tolist() == ["real", "shuffled"]
    assert table["different_c_values"].tolist() == [3, 3]
    assert table["different_sites"].tolist() == [4, 4]
    assert list(table.columns) == leakage_check.C_ALONE_COLUMNS
    assert table[["roc_auc_mean", "pr_auc_mean"]].notna().all().all()


def test_group_c_alone_uses_the_same_5_folds_as_the_models(few_trees):
    # 5 folds -> the sd is taken over 5 values (ddof=1); a table with 40 pairs has 8 pairs per fold
    train = make_train()
    x = run_trees.feature_table(train, "C")
    cv = run_trees.cross_validate(run_trees.Forest, x, train["label"])
    row = leakage_check.group_c_alone(train).iloc[0]
    assert len(cv) == run_trees.N_FOLDS == 5
    assert row["roc_auc_mean"] == pytest.approx(cv["roc_auc"].mean())
    assert row["roc_auc_sd"] == pytest.approx(cv["roc_auc"].std())


# ---------- paired differences of two experiments ----------

def test_paired_difference_by_hand():
    first = [0.8, 0.7, 0.9, 0.6, 0.5]
    second = [0.7, 0.7, 0.8, 0.65, 0.4]
    # differences 0.1, 0, 0.1, -0.05, 0.1: mean 0.05; deviations 0.05, -0.05, 0.05, -0.1, 0.05;
    # sum of squares 0.02; sd with ddof=1 = sqrt(0.02 / 4) = 0.0707107; first is strictly better in 3 folds (one tie)
    result = leakage_check.paired_difference(first, second)
    assert result["mean_difference"] == pytest.approx(0.05)
    assert result["sd_difference"] == pytest.approx(math.sqrt(0.005))
    assert result["folds_first_better"] == 3
    assert result["folds"] == 5


def write_cv(results_dir, name, scores, folds=(1, 2, 3, 4, 5)):
    folder = results_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fold": list(folds), "roc_auc": scores, "pr_auc": scores}).to_csv(folder / "cv_scores.csv", index=False)


def test_paired_table_reads_the_cv_scores_of_the_results_folders(tmp_path):
    write_cv(tmp_path, "model_a", [0.8, 0.7, 0.9, 0.6, 0.5])
    write_cv(tmp_path, "model_b", [0.7, 0.7, 0.8, 0.65, 0.4])
    table = leakage_check.paired_table(tmp_path, pairs=[("model_a", "model_b")])
    assert table["first"].tolist() == ["model_a"]
    assert table["second"].tolist() == ["model_b"]
    assert table["mean_difference"].tolist() == pytest.approx([0.05])
    assert table["folds_first_better"].tolist() == [3]
    assert list(table.columns) == leakage_check.PAIRED_COLUMNS


def test_paired_table_refuses_scores_that_are_not_on_the_same_folds(tmp_path):
    write_cv(tmp_path, "model_a", [0.8, 0.7, 0.9, 0.6, 0.5])
    write_cv(tmp_path, "model_b", [0.7, 0.7, 0.8, 0.65, 0.4], folds=(1, 2, 3, 4, 6))
    with pytest.raises(ValueError, match="folds"):
        leakage_check.paired_table(tmp_path, pairs=[("model_a", "model_b")])


def test_the_default_pairs_are_experiments_of_run_trees():
    folders = {folder for folder, _model, _groups in run_trees.MODELS.values()}
    assert {name for pair in leakage_check.PAIRS for name in pair} <= folders


# ---------- the whole run ----------

def write_all_cv(results_dir):
    for number, name in enumerate(sorted({n for pair in leakage_check.PAIRS for n in pair})):
        write_cv(results_dir, name, [0.6 + 0.01 * number + 0.001 * fold for fold in range(5)])


def test_run_writes_the_three_csv_files(tmp_path, few_trees):
    write_all_cv(tmp_path)
    tables = leakage_check.run(make_train(), tmp_path)
    out_dir = tmp_path / "leakage_check"
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "group_c_alone.csv", "identity.csv", "paired_cv_differences.csv"]
    assert pd.read_csv(out_dir / "identity.csv")["what"].tolist() == ["site", "miRNA"]
    assert pd.read_csv(out_dir / "group_c_alone.csv")["labels"].tolist() == ["real", "shuffled"]
    assert len(pd.read_csv(out_dir / "paired_cv_differences.csv")) == len(leakage_check.PAIRS)
    assert set(tables) == {"identity", "group_c_alone", "paired_cv_differences"}


def test_main_never_uses_the_validation_table(tmp_path, few_trees, monkeypatch):
    # the validation table is replaced by None: any use of it would raise
    write_all_cv(tmp_path)
    monkeypatch.setattr(data, "get_split", lambda: (make_train(), None))
    monkeypatch.setattr(leakage_check, "RESULTS_DIR", tmp_path)
    leakage_check.main()
    assert (tmp_path / "leakage_check" / "identity.csv").exists()
