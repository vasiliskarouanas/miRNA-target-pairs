"""Tests for src/validation_seen_sites.py: small hand-made tables, all offline."""
import numpy as np
import pandas as pd
import pytest

from src import evaluate, validation_seen_sites

# 79 letters, as in tests/test_grouped_cv.py: sites cut at different starts are shifted copies of each other
BASE = ("GATTACAGGC" "TCATCGGTAA" "CCTGAGTCCA" "TGCTTAGCGA" "TCAAGGTCTA" "GCTTGACCGT" "ATGCAAGTCC" "GAGGTTCAC")


def site_at(start):
    return BASE[start:start + 50]


def test_the_models_and_definitions_were_fixed_before_the_numbers():
    assert validation_seen_sites.MODELS == ["logreg_AB", "rf_ABC"]
    assert validation_seen_sites.DEFINITIONS == ["similar", "exact"]
    assert validation_seen_sites.SLICES == ["all rows", "site in train", "new site"]


def test_site_in_train_exact_and_similar():
    train_sites = [site_at(0), site_at(10)]
    # starts: 0 = in train; 3 = 3 nt from the start 0 (similar, not exact); 20 = 10 nt from the start 10 (not similar)
    validation_sites = pd.Series([site_at(0), site_at(3), site_at(20), site_at(10), site_at(3)])
    exact = validation_seen_sites.site_in_train(validation_sites, train_sites, "exact")
    similar = validation_seen_sites.site_in_train(validation_sites, train_sites, "similar")
    assert exact.tolist() == [True, False, False, True, False]
    assert similar.tolist() == [True, True, False, True, True]
    with pytest.raises(ValueError):
        validation_seen_sites.site_in_train(validation_sites, train_sites, "family")


def test_the_slices_by_hand():
    #            label  probability  seen
    rows = [(1, 0.90, True), (0, 0.20, True), (1, 0.60, True), (0, 0.70, True),
            (1, 0.80, False), (0, 0.30, False), (1, 0.55, False), (0, 0.50, False)]
    table = pd.DataFrame({"label": [r[0] for r in rows], "probability": [r[1] for r in rows]})
    seen = pd.Series([r[2] for r in rows])
    result = validation_seen_sites.slices_table(table, {"exact": seen}, "m")
    assert result["slice"].tolist() == ["all rows", "site in train", "new site"]
    assert result["rows"].tolist() == [8, 4, 4] and result["positives"].tolist() == [4, 2, 2]
    assert result["share_positive"].tolist() == [0.5, 0.5, 0.5]
    # seen: positives 0.9, 0.6 against negatives 0.2, 0.7: 3 of 4 pairs are right -> 0.75
    # new: positives 0.8, 0.55 against negatives 0.3, 0.5: all 4 right -> 1.0 (and PR-AUC 1.0)
    # all: positives 0.9, 0.6, 0.8, 0.55 against 0.2, 0.7, 0.3, 0.5: 4 + 3 + 4 + 3 = 14 of 16 -> 0.875
    assert result["roc_auc"].tolist() == pytest.approx([0.875, 0.75, 1.0])
    assert result["pr_auc"].iloc[2] == pytest.approx(1.0)


def test_a_slice_with_one_class_is_an_error():
    table = pd.DataFrame({"label": [1, 0, 1], "probability": [0.9, 0.1, 0.8]})
    seen = pd.Series([True, False, True])    # "site in train" = rows 0 and 2, both label 1: no ROC-AUC
    with pytest.raises(ValueError):
        validation_seen_sites.slices_table(table, {"exact": seen}, "m")


def write_saved_model(results_dir, folder, validation, probabilities, labels=None):
    out_dir = results_dir / folder
    out_dir.mkdir(parents=True)
    pd.DataFrame({"sample_id": validation["sample_id"], "probability": probabilities}).to_csv(
        out_dir / "validation_predictions.csv", index=False)
    pd.DataFrame({"sample_id": validation["sample_id"],
                  "label": validation["label"] if labels is None else labels}).to_csv(
        out_dir / "validation_answers.csv", index=False)


def small_tables():
    train = pd.DataFrame({"gene": [site_at(0), site_at(10)]})
    validation = pd.DataFrame({
        "sample_id": [f"train_{i}" for i in range(8)],
        "gene": [site_at(0), site_at(3), site_at(0), site_at(10), site_at(20), site_at(29), site_at(20), site_at(29)],
        "label": [1, 0, 1, 0, 1, 0, 0, 1],
    })
    return train, validation


def test_run_with_saved_predictions(tmp_path):
    train, validation = small_tables()
    probabilities = [0.9, 0.2, 0.8, 0.4, 0.7, 0.3, 0.6, 0.5]
    write_saved_model(tmp_path, "m1", validation, probabilities)
    result = validation_seen_sites.run(train, validation, tmp_path, models=["m1"])
    assert (tmp_path / "validation_seen_sites" / "slices.csv").exists()
    assert len(result) == 1 * 2 * 3                                  # 1 model, 2 definitions, 3 slices
    exact = result[result["definition"] == "exact"].set_index("slice")
    similar = result[result["definition"] == "similar"].set_index("slice")
    # exact: the sites at starts 0 and 10 are in train: rows 0, 2, 3 (3 rows); similar adds the start 3: row 1 (4 rows)
    assert exact.loc["site in train", "rows"] == 3 and exact.loc["new site", "rows"] == 5
    assert similar.loc["site in train", "rows"] == 4 and similar.loc["new site", "rows"] == 4
    # "all rows" is the same as the evaluator on the saved files
    saved = evaluate.evaluate(tmp_path / "m1" / "validation_predictions.csv", tmp_path / "m1" / "validation_answers.csv")
    assert exact.loc["all rows", "roc_auc"] == pytest.approx(saved["metrics"]["roc_auc"])
    assert exact.loc["all rows", "pr_auc"] == pytest.approx(saved["metrics"]["pr_auc"])
    # similar: rows 0-3 are seen: positives 0.9, 0.8 against negatives 0.2, 0.4 -> 1.0
    assert similar.loc["site in train", "roc_auc"] == pytest.approx(1.0)


def test_which_rows_are_seen_does_not_depend_on_the_labels(tmp_path):
    train, validation = small_tables()
    flipped = validation.assign(label=1 - validation["label"])
    probabilities = [0.9, 0.2, 0.8, 0.4, 0.7, 0.3, 0.6, 0.5]
    write_saved_model(tmp_path / "a", "m1", validation, probabilities)
    write_saved_model(tmp_path / "b", "m1", flipped, probabilities)
    first = validation_seen_sites.run(train, validation, tmp_path / "a", models=["m1"])
    second = validation_seen_sites.run(train, flipped, tmp_path / "b", models=["m1"])
    # the rows of each slice are decided by the sites alone; the labels only enter the metrics
    assert first["rows"].tolist() == second["rows"].tolist()
    assert second["positives"].tolist() == (first["rows"] - first["positives"]).tolist()


def test_saved_predictions_for_other_rows_are_an_error(tmp_path):
    train, validation = small_tables()
    other = validation.assign(sample_id=[f"train_{i + 100}" for i in range(8)])
    write_saved_model(tmp_path, "m1", other, [0.5] * 4 + [0.6] * 4)
    with pytest.raises(ValueError):
        validation_seen_sites.run(train, validation, tmp_path, models=["m1"])


def test_test_set_rows_are_refused(tmp_path):
    train, validation = small_tables()
    test_rows = validation.assign(sample_id=[f"test_{i}" for i in range(8)])
    write_saved_model(tmp_path, "m1", test_rows, [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6])
    with pytest.raises(ValueError):
        validation_seen_sites.run(train, test_rows, tmp_path, models=["m1"])
