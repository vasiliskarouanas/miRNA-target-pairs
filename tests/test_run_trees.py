"""Tests for src/run_trees.py (the baselines): small hand-made tables, all offline."""
import pandas as pd
import pytest

from src import evaluate, features, run_trees

LET7A = "TGAGGTAGTAGGTTGTATAGTT"  # seed nt 2-8 = GAGGTAG, see tests/test_features.py


def make_site(has_8mer, i):
    """A 50-nt site of G, with a let-7a 8mer (CTACCTCA) at index i % 30 if has_8mer."""
    if not has_8mer:
        return "G" * 50
    left = i % 30
    return "G" * left + "CTACCTCA" + "G" * (42 - left)


def make_table(prefix, n):
    """n pairs, labels alternate 0/1. Label 1 has an 8mer in the site, label 0 has no match."""
    rows = [(f"{prefix}_{i}", LET7A, make_site(i % 2 == 1, i), i % 2) for i in range(n)]
    return pd.DataFrame(rows, columns=["sample_id", "noncodingRNA", "gene", "label"])


def test_seed_flags_table():
    table = make_table("train", 4)  # rows 0 and 2: no match; rows 1 and 3: 8mer
    flags = run_trees.seed_flags_table(table)
    assert list(flags.columns) == features.SEED_TYPES
    assert flags.loc[1].tolist() == [1, 1, 1, 1, 1]
    assert flags.loc[0].tolist() == [0, 0, 0, 0, 0]


# ---------- the rule ----------

def test_rule_probabilities_are_the_label_shares_with_and_without_a_match():
    flags = pd.DataFrame(
        [[1, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        columns=features.SEED_TYPES)
    labels = pd.Series([1, 1, 0, 0, 1])  # with a match: 2 of 3 are 1. Without: 1 of 2.
    rule = run_trees.SeedRule().fit(flags, labels)
    assert rule.p_match == pytest.approx(2 / 3)
    assert rule.p_no_match == pytest.approx(0.5)
    assert rule.predict(flags) == pytest.approx([2 / 3, 2 / 3, 2 / 3, 0.5, 0.5])


def test_rule_needs_pairs_with_and_without_a_match():
    flags = pd.DataFrame([[0, 0, 0, 0, 0]] * 3, columns=features.SEED_TYPES)
    with pytest.raises(ValueError):
        run_trees.SeedRule().fit(flags, pd.Series([0, 1, 0]))


# ---------- logistic regression ----------

def test_logistic_gives_a_higher_probability_to_a_seed_match():
    table = make_table("train", 40)
    flags = run_trees.seed_flags_table(table)
    model = run_trees.SeedLogistic().fit(flags, table["label"])
    probabilities = model.predict(flags)
    assert probabilities[table["label"] == 1] == pytest.approx(probabilities[1])
    assert probabilities[1] > 0.5 > probabilities[0]
    assert list(model.coefficients.index) == features.SEED_TYPES


# ---------- cross-validation ----------

@pytest.mark.parametrize("model_name", ["rule", "logreg"])
def test_cross_validation_has_5_folds_and_is_repeatable(model_name):
    table = make_table("train", 100)
    flags = run_trees.seed_flags_table(table)
    model_class = run_trees.MODELS[model_name][1]
    first = run_trees.cross_validate(model_class, flags, table["label"])
    second = run_trees.cross_validate(model_class, flags, table["label"])
    assert list(first["fold"]) == [1, 2, 3, 4, 5]
    assert first["roc_auc"].tolist() == [1.0] * 5   # the seed match separates the two labels perfectly
    pd.testing.assert_frame_equal(first, second)


# ---------- the files the evaluator reads ----------

@pytest.mark.parametrize("model_name", ["rule", "logreg"])
def test_run_writes_files_that_the_evaluator_accepts(model_name, tmp_path):
    train, validation = make_table("train", 40), make_table("val", 10)
    out_dir, cv, _model = run_trees.run(model_name, train, validation, tmp_path)

    predictions = pd.read_csv(out_dir / "validation_predictions.csv", dtype={"sample_id": str})
    assert list(predictions.columns) == ["sample_id", "probability"]
    assert predictions["sample_id"].tolist() == validation["sample_id"].tolist()
    assert (out_dir / "cv_scores.csv").exists() and len(cv) == 5

    result = evaluate.evaluate(out_dir / "validation_predictions.csv", out_dir / "validation_answers.csv")
    assert result["n_samples"] == 10
    assert result["metrics"]["roc_auc"] == 1.0


@pytest.mark.parametrize("model_name", ["rule", "logreg"])
def test_validation_labels_do_not_change_the_predictions(model_name, tmp_path):
    train, validation = make_table("train", 40), make_table("val", 10)
    flipped = validation.assign(label=1 - validation["label"])
    folder_a, _, _ = run_trees.run(model_name, train, validation, tmp_path / "a")
    folder_b, _, _ = run_trees.run(model_name, train, flipped, tmp_path / "b")
    pd.testing.assert_frame_equal(pd.read_csv(folder_a / "validation_predictions.csv"),
                                  pd.read_csv(folder_b / "validation_predictions.csv"))
