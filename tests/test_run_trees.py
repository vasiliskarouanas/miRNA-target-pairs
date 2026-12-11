"""Tests for src/run_trees.py (baselines and first tree models): small hand-made tables, all offline."""
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src import evaluate, features, run_trees

LET7A = "TGAGGTAGTAGGTTGTATAGTT"  # seed nt 2-8 = GAGGTAG, see tests/test_features.py
LET7A_SITE = "AACTATACAACCTACTACCTCA"  # its perfect site (reverse complement), see tests/test_pairing.py

# the columns of each feature group, written by hand (not taken from run_trees)
A_COLUMNS = ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer"]
B_COLUMNS = ["seed_1mm", "seed_gu", "align_score", "align_seed_score", "align_supp_score"]
C_COLUMNS = ["site_gc", "site_a", "site_longest_run"]

# model name on the command line -> (results folder, feature groups)
EXPECTED_MODELS = {
    "rule": ("rule_A_canonical", "A"),
    "logreg": ("logreg_A_canonical", "A"),
    "logreg_ab": ("logreg_AB", "AB"),
    "rf_a": ("rf_A", "A"),
    "rf_ab": ("rf_AB", "AB"),
    "rf_abc": ("rf_ABC", "ABC"),
}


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


@pytest.fixture
def few_trees(monkeypatch):
    """The tests of the plumbing (CV, files) do not need 500 trees: 20 are enough and much faster.

    test_forest_is_the_sklearn_default_with_500_trees_and_seed_42 checks the real setting.
    """
    monkeypatch.setattr(run_trees, "N_TREES", 20)


def features_and_labels(model_name, table):
    """The feature table that the model uses, and the labels."""
    groups = run_trees.MODELS[model_name][2]
    return run_trees.feature_table(table, groups), table["label"]


# ---------- the models and their feature groups ----------

def test_model_names_results_folders_and_feature_groups():
    assert {name: (folder, groups) for name, (folder, _cls, groups) in run_trees.MODELS.items()} == EXPECTED_MODELS


def test_feature_groups_are_written_down_here_and_in_run_trees():
    assert run_trees.FEATURE_GROUPS == {"A": A_COLUMNS, "B": B_COLUMNS, "C": C_COLUMNS}
    assert A_COLUMNS == features.SEED_TYPES


# ---------- the feature table ----------

def test_seed_flags_table():
    table = make_table("train", 4)  # rows 0 and 2: no match; rows 1 and 3: 8mer
    flags = run_trees.seed_flags_table(table)
    assert list(flags.columns) == features.SEED_TYPES
    assert flags.loc[1].tolist() == [1, 1, 1, 1, 1]
    assert flags.loc[0].tolist() == [0, 0, 0, 0, 0]


@pytest.mark.parametrize("groups, columns", [
    ("A", A_COLUMNS),
    ("AB", A_COLUMNS + B_COLUMNS),
    ("ABC", A_COLUMNS + B_COLUMNS + C_COLUMNS),
])
def test_feature_table_has_the_columns_of_the_groups_in_order(groups, columns):
    assert list(run_trees.feature_table(make_table("train", 2), groups).columns) == columns


def test_feature_table_values_of_two_hand_made_pairs():
    # Pair 5: the perfect site of let-7a at index 10 between G (10 on the left, 18 on the right).
    #   A: it ends with CTACCTCA = 8mer, so all five flags are 1.
    #   B: no seed window with exactly one deviation (0, 0); best score 52 (8 G x 3 + 5 A x 2 +
    #      9 T x 2), seed nt 2-8 = 18, supp nt 13-16 (T T G T) = 9.
    #   C: 28 G + 8 C = 36 of 50 -> 0.72; 9 A -> 0.18; the longest run is the 18 G at the end.
    # Pair 6: 50 G. No seed match; all-G site: score 9 (the 9 T of let-7a face G = wobble),
    #   seed 1 (nt 6), supp 3 (nt 13, 14, 16); gc 1.0, a 0.0, one run of 50.
    table = pd.DataFrame({
        "noncodingRNA": [LET7A, LET7A],
        "gene": ["G" * 10 + LET7A_SITE + "G" * 18, "G" * 50],
        "label": [1, 0],
    }, index=[5, 6])
    out = run_trees.feature_table(table, "ABC")
    assert out.index.tolist() == [5, 6]
    assert out.loc[5].tolist() == pytest.approx([1, 1, 1, 1, 1, 0, 0, 52, 18, 9, 0.72, 0.18, 18])
    assert out.loc[6].tolist() == pytest.approx([0, 0, 0, 0, 0, 0, 0, 9, 1, 3, 1.0, 0.0, 50])


def test_feature_table_does_not_use_the_label():
    table = make_table("train", 6)
    flipped = table.assign(label=1 - table["label"])
    pd.testing.assert_frame_equal(run_trees.feature_table(table, "ABC"), run_trees.feature_table(flipped, "ABC"))


def test_feature_table_unknown_group_is_an_error():
    with pytest.raises(ValueError):
        run_trees.feature_table(make_table("train", 2), "AD")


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
    model = run_trees.Logistic().fit(flags, table["label"])
    probabilities = model.predict(flags)
    assert probabilities[table["label"] == 1] == pytest.approx(probabilities[1])
    assert probabilities[1] > 0.5 > probabilities[0]
    assert list(model.coefficients.index) == features.SEED_TYPES


def test_logistic_on_the_flags_only_is_the_plain_sklearn_baseline_of_pr_1():
    table = make_table("train", 40)
    flags = run_trees.seed_flags_table(table)
    model = run_trees.Logistic().fit(flags, table["label"])
    plain = LogisticRegression(max_iter=1000, random_state=42).fit(flags, table["label"])
    assert model.scaler is None   # nothing is standardized
    assert model.predict(flags) == pytest.approx(plain.predict_proba(flags)[:, 1], abs=0, rel=0)


def test_logistic_standardizes_only_the_three_score_columns_with_the_training_rows():
    train = pd.DataFrame({
        "8mer": [0, 1, 0, 1],
        "seed_gu": [0, 0, 1, 0],
        "align_score": [10, 20, 30, 40],        # mean 25, sd 11.1803 (ddof 0)
        "align_seed_score": [0, 10, 0, 10],     # mean 5, sd 5
        "align_supp_score": [4, 4, 8, 8],       # mean 6, sd 2
    })
    model = run_trees.Logistic().fit(train, pd.Series([0, 1, 0, 1]))
    assert list(model.scaler.feature_names_in_) == ["align_score", "align_seed_score", "align_supp_score"]
    assert model.scaler.mean_ == pytest.approx([25, 5, 6])
    assert model.scaler.scale_ == pytest.approx([125 ** 0.5, 5, 2])
    # new rows are scaled with the TRAINING mean and sd and never change them
    model.predict(train.assign(align_score=[100, 200, 300, 400]))
    assert model.scaler.mean_ == pytest.approx([25, 5, 6])
    assert list(model.coefficients.index) == list(train.columns)


# ---------- random forest ----------

def test_forest_is_the_sklearn_default_with_500_trees_and_seed_42():
    forest = run_trees.Forest()
    default = RandomForestClassifier().get_params()
    changed = {name for name, value in forest.model.get_params().items() if value != default[name]}
    assert changed == {"n_estimators", "random_state"}
    assert forest.model.n_estimators == 500 and forest.model.random_state == 42


def test_forest_predicts_probabilities_and_is_repeatable():
    table = make_table("train", 40)
    x = run_trees.feature_table(table, "ABC")
    first = run_trees.Forest().fit(x, table["label"]).predict(x)
    second = run_trees.Forest().fit(x, table["label"]).predict(x)
    assert ((first >= 0) & (first <= 1)).all()
    assert first == pytest.approx(second, abs=0, rel=0)
    assert first[table["label"] == 1].min() > first[table["label"] == 0].max()


# ---------- cross-validation ----------

@pytest.mark.parametrize("model_name", list(EXPECTED_MODELS))
def test_cross_validation_has_5_folds_and_is_repeatable(model_name, few_trees):
    table = make_table("train", 100)
    x, labels = features_and_labels(model_name, table)
    model_class = run_trees.MODELS[model_name][1]
    first = run_trees.cross_validate(model_class, x, labels)
    second = run_trees.cross_validate(model_class, x, labels)
    assert list(first["fold"]) == [1, 2, 3, 4, 5]
    assert first["roc_auc"].tolist() == [1.0] * 5   # the seed match separates the two labels perfectly
    pd.testing.assert_frame_equal(first, second)


def test_cross_validation_with_given_splits_holds_out_exactly_those_rows():
    table = make_table("train", 40)
    x, labels = features_and_labels("logreg_ab", table)
    splits = [(list(range(0, 20)), list(range(20, 40))), (list(range(20, 40)), list(range(0, 20)))]
    cv = run_trees.cross_validate(run_trees.Logistic, x, labels, splits)
    assert list(cv["fold"]) == [1, 2]
    model = run_trees.Logistic().fit(x.iloc[0:20], labels.iloc[0:20])   # fold 1 by hand
    expected = evaluate.calculate_metrics(labels.iloc[20:40], model.predict(x.iloc[20:40]))
    assert cv["roc_auc"][0] == expected["roc_auc"] and cv["pr_auc"][0] == expected["pr_auc"]


def test_cross_validation_without_splits_is_the_five_stratified_folds():
    table = make_table("train", 100)
    x, labels = features_and_labels("logreg_ab", table)
    explicit = list(run_trees.make_folds().split(x, labels))
    pd.testing.assert_frame_equal(run_trees.cross_validate(run_trees.Logistic, x, labels),
                                  run_trees.cross_validate(run_trees.Logistic, x, labels, explicit))


def test_all_models_use_the_same_folds():
    # the fold of each row only depends on the labels and the seed, never on the model or the features
    table = make_table("train", 100)
    flags = run_trees.seed_flags_table(table)
    full = run_trees.feature_table(table, "ABC")
    folds_a = [held.tolist() for _, held in run_trees.make_folds().split(flags, table["label"])]
    folds_abc = [held.tolist() for _, held in run_trees.make_folds().split(full, table["label"])]
    assert folds_a == folds_abc


# ---------- the files the evaluator reads ----------

@pytest.mark.parametrize("model_name", list(EXPECTED_MODELS))
def test_run_writes_files_that_the_evaluator_accepts(model_name, tmp_path, few_trees):
    train, validation = make_table("train", 40), make_table("val", 10)
    out_dir, cv, _model = run_trees.run(model_name, train, validation, tmp_path)

    assert out_dir.name == EXPECTED_MODELS[model_name][0]
    predictions = pd.read_csv(out_dir / "validation_predictions.csv", dtype={"sample_id": str})
    assert list(predictions.columns) == ["sample_id", "probability"]
    assert predictions["sample_id"].tolist() == validation["sample_id"].tolist()
    assert (out_dir / "cv_scores.csv").exists() and len(cv) == 5

    result = evaluate.evaluate(out_dir / "validation_predictions.csv", out_dir / "validation_answers.csv")
    assert result["n_samples"] == 10
    assert result["metrics"]["roc_auc"] == 1.0


@pytest.mark.parametrize("model_name", list(EXPECTED_MODELS))
def test_validation_labels_do_not_change_the_predictions(model_name, tmp_path, few_trees):
    train, validation = make_table("train", 40), make_table("val", 10)
    flipped = validation.assign(label=1 - validation["label"])
    folder_a, _, _ = run_trees.run(model_name, train, validation, tmp_path / "a")
    folder_b, _, _ = run_trees.run(model_name, train, flipped, tmp_path / "b")
    pd.testing.assert_frame_equal(pd.read_csv(folder_a / "validation_predictions.csv"),
                                  pd.read_csv(folder_b / "validation_predictions.csv"))
