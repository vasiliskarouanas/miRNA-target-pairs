"""Tests for src/final_test.py with made-up tables only: the real test set is never downloaded or loaded here.

The models of mirtar (M1, M3) are real in these tests, but with a tiny configuration (`fast_config`), so that
the tests stay fast. What is checked is the plumbing of final_test.py, never the quality of a model.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from mirtar.models import load_config
from src import data, evaluate, final_test, run_trees, tune_trees

FROZEN = {"subsample": 0.6, "n_estimators": 100, "min_child_weight": 10, "max_depth": 3,
          "learning_rate": 0.05, "colsample_bytree": 0.9}

# Same kinds and networks as configs/models.yaml, but small enough for a test; nothing here is a frozen setting.
FAST_CONFIG = {
    "m1_features_gbm": {"kind": "FeatureGBM", "learning_rate": 0.1, "num_leaves": 7,
                        "min_child_samples": 2, "max_rounds": 20, "patience": 5},
    "m3_complementarity_cnn": {"kind": "neural", "network": "complementarity_cnn", "channels": 4,
                               "dilations": [1], "dropout": 0.0, "learning_rate": 0.01,
                               "weight_decay": 0.01, "max_epochs": 2, "patience": 1, "verbose": False},
}


@pytest.fixture
def choice_file(tmp_path):
    path = tmp_path / "choice.json"
    path.write_text(json.dumps({"final_model": "xgb_AB_tuned",
                                "best_params": {"xgb_AB_tuned": FROZEN, "rf_AB_tuned": {"max_depth": 6}}}))
    return path


@pytest.fixture
def fast_config(monkeypatch):
    """M1 and M3 with a tiny configuration instead of configs/models.yaml."""
    monkeypatch.setattr(final_test, "load_config", lambda: FAST_CONFIG)
    return FAST_CONFIG


def split_fake(table):
    """Fake train / test from the hand-made table: every 3rd row is a 'test' row with a test_ id."""
    is_test = np.arange(len(table)) % 3 == 0
    train = table[~is_test].reset_index(drop=True)
    test = table[is_test].reset_index(drop=True)
    test = test.assign(sample_id=[f"test_{n}" for n in range(len(test))])
    return train, test


def must_not_be_called(*args, **kwargs):
    raise AssertionError("this must not be called")


def no_model_folders(results_dir):
    """True when no model wrote anything (the choice.json of the fixture lives in the same folder)."""
    return final_test.already_run(results_dir) == [] and [p.name for p in results_dir.iterdir() if p.is_dir()] == []


class Recorder:
    """Stands in for a model of mirtar and remembers the tables it was given."""

    def __init__(self, name, seen, seed=None):
        self.name, self.seen, self.best_rounds = name, seen, 0
        seen.setdefault("seeds", {})[name] = seed

    def fit(self, fit_part, stop_part=None):
        self.seen[self.name] = (fit_part, stop_part)
        return self

    def predict_proba(self, table):
        return np.full(len(table), 0.25 if self.name == final_test.PETROS_REFERENCES[0] else 0.75)


# --------------------------------------------------------------- what is frozen in NOTES.md
def test_the_models_are_the_ones_fixed_in_notes():
    assert final_test.MAIN_MODEL == "xgb_AB_tuned"
    assert final_test.REFERENCES == ["logreg_AB", "rule_A_canonical"]
    assert final_test.PETROS_MAIN == "petros_mean_m1_m3"
    assert final_test.PETROS_REFERENCES == ["m1_features_gbm", "m3_complementarity_cnn"]
    assert final_test.MODELS == ["xgb_AB_tuned", "logreg_AB", "rule_A_canonical",
                                 "petros_mean_m1_m3", "m1_features_gbm", "m3_complementarity_cnn"]
    assert final_test.PETROS_SEED == 0 and final_test.PETROS_SPLIT == "stratified"


def test_the_models_of_petros_exist_in_the_config_of_the_repo():
    config = load_config()
    for name in final_test.PETROS_REFERENCES:
        assert name in config, f"{name} is not in configs/models.yaml"


def test_the_frozen_settings_in_the_repo_are_read():
    # the real file of the tuning PR (no data needed)
    assert final_test.frozen_xgb_params() == FROZEN


def test_another_final_model_in_choice_is_refused(tmp_path):
    path = tmp_path / "choice.json"
    path.write_text(json.dumps({"final_model": "logreg_AB", "best_params": {}}))
    with pytest.raises(ValueError, match="not 'xgb_AB_tuned'"):
        final_test.frozen_xgb_params(path)


# --------------------------------------------------------------- torch threads
def test_the_torch_threads_are_fixed_in_the_code():
    assert final_test.TORCH_THREADS == 4
    assert final_test.set_torch_threads() == 4
    assert torch.get_num_threads() == 4


def test_run_fixes_the_torch_threads(grouped_table, tmp_path, choice_file, fast_config, monkeypatch):
    seen = []
    monkeypatch.setattr(final_test, "set_torch_threads", lambda: seen.append(final_test.TORCH_THREADS) or 4)
    train, test = split_fake(grouped_table)
    final_test.run(train, test, tmp_path, choice_file)
    assert seen and seen[0] == 4


# --------------------------------------------------------------- the tables handed to the models of mirtar
def test_as_mirtar_keeps_the_same_rows_and_renames_the_columns(grouped_table):
    pairs = final_test.as_mirtar(grouped_table)
    assert list(pairs.columns) == ["sample_id", "mirna", "target", "label"]
    assert pairs["sample_id"].tolist() == grouped_table["sample_id"].tolist()
    assert (pairs["mirna"] == grouped_table["noncodingRNA"]).all()
    assert (pairs["target"] == grouped_table["gene"]).all()
    assert (pairs["label"] == grouped_table["label"]).all()


def test_as_mirtar_refuses_a_table_without_the_sequence_columns(grouped_table):
    with pytest.raises(ValueError, match="no columns"):
        final_test.as_mirtar(grouped_table.drop(columns=["gene"]))


def test_short_mirnas_are_refused(grouped_table):
    pairs = final_test.as_mirtar(grouped_table)
    final_test.check_mirna_lengths(pairs, "train")      # the real miRNAs are long enough
    short = pairs.copy()
    short.loc[0, "mirna"] = "ACGTA"                     # 5 nt: no complete seed (positions 2-8)
    with pytest.raises(ValueError, match="shorter than 8 nt"):
        final_test.check_mirna_lengths(short, "train")


@pytest.mark.parametrize("which", ["train", "test"])
def test_run_refuses_short_mirnas_before_fitting_anything(grouped_table, tmp_path, choice_file, monkeypatch, which):
    train, test = split_fake(grouped_table)
    monkeypatch.setattr(final_test, "vasilis_probabilities", must_not_be_called)
    monkeypatch.setattr(final_test, "petros_probabilities", must_not_be_called)
    monkeypatch.setattr(final_test, "set_torch_threads", must_not_be_called)
    if which == "train":
        train = train.assign(noncodingRNA=["ACGTA"] + train["noncodingRNA"].tolist()[1:])
    else:
        test = test.assign(noncodingRNA=["ACGTA"] + test["noncodingRNA"].tolist()[1:])
    with pytest.raises(ValueError, match=f"{which} rows have a miRNA shorter"):
        final_test.run(train, test, tmp_path, choice_file)
    assert no_model_folders(tmp_path)                   # nothing was written


def test_m1_and_m3_are_fitted_on_the_train_rows_minus_the_stopping_set(grouped_table, monkeypatch):
    train, test = split_fake(grouped_table)
    seen = {}
    monkeypatch.setattr(final_test, "build_model",
                        lambda name, seed=None, config=None: Recorder(name, seen, seed))
    probabilities = final_test.petros_probabilities(train, test, config=FAST_CONFIG)

    for name in final_test.PETROS_REFERENCES:
        fit_part, stop_part = seen[name]
        assert seen["seeds"][name] == 0
        assert set(fit_part["sample_id"]) | set(stop_part["sample_id"]) == set(train["sample_id"])
        assert not set(fit_part["sample_id"]) & set(stop_part["sample_id"])
        assert not any(sample.startswith("test_") for sample in fit_part["sample_id"])
        assert 0 < len(stop_part) < len(fit_part)
        assert list(fit_part.columns) == ["sample_id", "mirna", "target", "label"]
    # the same rows for both models, and the mean of the two predictions
    assert seen[final_test.PETROS_REFERENCES[0]][0]["sample_id"].tolist() == \
           seen[final_test.PETROS_REFERENCES[1]][0]["sample_id"].tolist()
    assert probabilities[final_test.PETROS_MAIN] == pytest.approx(np.full(len(test), 0.5))


def test_the_mean_is_the_plain_average_of_m1_and_m3(grouped_table):
    train, test = split_fake(grouped_table)
    probabilities = final_test.petros_probabilities(train, test, config=FAST_CONFIG)
    assert sorted(probabilities) == sorted(final_test.PETROS_REFERENCES + [final_test.PETROS_MAIN])
    m1, m3 = (probabilities[name] for name in final_test.PETROS_REFERENCES)
    np.testing.assert_array_equal(probabilities[final_test.PETROS_MAIN], (m1 + m3) / 2)
    assert len(m1) == len(test) and ((0 <= m1) & (m1 <= 1)).all()


def test_the_validation_rows_never_reach_the_models_of_mirtar(grouped_table, monkeypatch):
    """petros_probabilities only ever sees the table it is given (there is no second source of rows)."""
    train, test = split_fake(grouped_table)
    seen = {}
    monkeypatch.setattr(final_test, "build_model",
                        lambda name, seed=None, config=None: Recorder(name, seen, seed))
    monkeypatch.setattr(data, "get_split", must_not_be_called)
    monkeypatch.setattr(data, "load_train", must_not_be_called)
    final_test.petros_probabilities(train, test, config=FAST_CONFIG)
    assert set(seen) == set(final_test.PETROS_REFERENCES) | {"seeds"}


# --------------------------------------------------------------- the whole run
def test_run_writes_the_files_and_evaluates_them_with_allow_test(grouped_table, tmp_path, choice_file,
                                                                 fast_config, capsys):
    train, test = split_fake(grouped_table)
    metrics = final_test.run(train, test, tmp_path, choice_file)
    assert list(metrics) == final_test.MODELS
    for folder in metrics:
        out_dir = tmp_path / folder
        predictions = pd.read_csv(out_dir / "test_predictions.csv")
        answers = pd.read_csv(out_dir / "test_answers.csv")
        assert predictions["sample_id"].tolist() == test["sample_id"].tolist()
        assert answers.equals(test[["sample_id", "label"]])
        saved = json.loads((out_dir / "test_metrics.json").read_text(encoding="utf-8"))
        assert saved == evaluate.evaluate(out_dir / "test_predictions.csv", out_dir / "test_answers.csv",
                                          allow_test=True)
        assert saved["n_samples"] == len(test) and saved["metrics"] == metrics[folder]
    assert "ROC-AUC" in capsys.readouterr().out          # the evaluator printed its table


def test_nothing_is_written_before_every_model_has_predicted(grouped_table, tmp_path, choice_file,
                                                             fast_config, monkeypatch):
    """A failure in the models of Petros must not leave a half-written results/ behind."""
    train, test = split_fake(grouped_table)
    monkeypatch.setattr(final_test, "petros_probabilities", must_not_be_called)
    with pytest.raises(AssertionError):
        final_test.run(train, test, tmp_path, choice_file)
    assert no_model_folders(tmp_path)


def test_the_main_model_is_xgboost_with_the_frozen_settings_fitted_on_train(grouped_table, tmp_path, choice_file,
                                                                            fast_config):
    train, test = split_fake(grouped_table)
    final_test.run(train, test, tmp_path, choice_file)
    expected = (tune_trees.Boosted(**FROZEN).fit(run_trees.feature_table(train, "AB"), train["label"])
                .predict(run_trees.feature_table(test, "AB")))
    saved = pd.read_csv(tmp_path / "xgb_AB_tuned" / "test_predictions.csv")
    np.testing.assert_allclose(saved["probability"], expected, rtol=0, atol=1e-6)   # xgboost gives float32
    rule = run_trees.SeedRule().fit(run_trees.feature_table(train, "A"), train["label"])
    saved_rule = pd.read_csv(tmp_path / "rule_A_canonical" / "test_predictions.csv")
    np.testing.assert_allclose(saved_rule["probability"], rule.predict(run_trees.feature_table(test, "A")))


def test_test_labels_do_not_change_the_predictions(grouped_table, tmp_path, choice_file, fast_config):
    train, test = split_fake(grouped_table)
    flipped = test.assign(label=1 - test["label"])
    final_test.run(train, test, tmp_path / "a", choice_file)
    final_test.run(train, flipped, tmp_path / "b", choice_file)
    for folder in final_test.MODELS:
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a" / folder / "test_predictions.csv"),
                                      pd.read_csv(tmp_path / "b" / folder / "test_predictions.csv"))


def test_run_refuses_tables_with_the_wrong_ids(grouped_table, tmp_path, choice_file):
    train, test = split_fake(grouped_table)
    with pytest.raises(ValueError, match="test_<row>"):
        final_test.run(train, test.assign(sample_id=[f"train_{n}" for n in range(len(test))]), tmp_path, choice_file)
    with pytest.raises(ValueError, match="train table has test_"):
        final_test.run(test, test, tmp_path, choice_file)


# --------------------------------------------------------------- the guards of main()
def test_main_without_confirm_loads_nothing(monkeypatch):
    monkeypatch.setattr(data, "load_test", must_not_be_called)
    monkeypatch.setattr(data, "get_split", must_not_be_called)
    with pytest.raises(SystemExit, match="ONCE, together"):
        final_test.main([])


@pytest.mark.parametrize("folder", ["xgb_AB_tuned", "logreg_AB", "rule_A_canonical",
                                    "petros_mean_m1_m3", "m1_features_gbm", "m3_complementarity_cnn"])
def test_main_refuses_a_second_run(tmp_path, monkeypatch, folder):
    monkeypatch.setattr(final_test, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(data, "load_test", must_not_be_called)
    monkeypatch.setattr(data, "get_split", must_not_be_called)
    (tmp_path / folder).mkdir()
    (tmp_path / folder / "test_predictions.csv").write_text("sample_id,probability\n")
    assert final_test.already_run(tmp_path) == [tmp_path / folder / "test_predictions.csv"]
    with pytest.raises(SystemExit, match="already evaluated"):
        final_test.main(["--confirm"])


def test_main_with_confirm_uses_the_train_rows_and_the_test_loader(grouped_table, tmp_path, monkeypatch,
                                                                   fast_config, capsys):
    train, test = split_fake(grouped_table)
    validation = train.iloc[:5]
    monkeypatch.setattr(final_test, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(data, "get_split", lambda: (train, validation))
    monkeypatch.setattr(data, "load_test", lambda: test)
    seen = {}
    real_run = final_test.run

    def spy(train_rows, test_rows, results_dir):
        seen["train"], seen["test"] = train_rows, test_rows
        return real_run(train_rows, test_rows, results_dir)    # the real choice.json of the repo

    monkeypatch.setattr(final_test, "run", spy)
    final_test.main(["--confirm"])
    assert seen["train"] is train and seen["test"] is test      # only the train rows, never the validation rows
    assert (tmp_path / "xgb_AB_tuned" / "test_metrics.json").exists()
    assert (tmp_path / "petros_mean_m1_m3" / "test_metrics.json").exists()
    output = capsys.readouterr().out
    assert "summary (official test set)" in output and "torch threads: 4" in output
