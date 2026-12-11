"""Tests for src/final_test.py with made-up tables only: the real test set is never downloaded or loaded here."""
import json

import numpy as np
import pandas as pd
import pytest

from src import data, evaluate, final_test, run_trees, tune_trees

FROZEN = {"subsample": 0.6, "n_estimators": 100, "min_child_weight": 10, "max_depth": 3,
          "learning_rate": 0.05, "colsample_bytree": 0.9}


@pytest.fixture
def choice_file(tmp_path):
    path = tmp_path / "choice.json"
    path.write_text(json.dumps({"final_model": "xgb_AB_tuned",
                                "best_params": {"xgb_AB_tuned": FROZEN, "rf_AB_tuned": {"max_depth": 6}}}))
    return path


def split_fake(table):
    """Fake train / test from the hand-made table: every 3rd row is a 'test' row with a test_ id."""
    is_test = np.arange(len(table)) % 3 == 0
    train = table[~is_test].reset_index(drop=True)
    test = table[is_test].reset_index(drop=True)
    test = test.assign(sample_id=[f"test_{n}" for n in range(len(test))])
    return train, test


def test_the_models_are_the_ones_fixed_in_notes():
    assert final_test.MAIN_MODEL == "xgb_AB_tuned"
    assert final_test.REFERENCES == ["logreg_AB", "rule_A_canonical"]


def test_the_frozen_settings_in_the_repo_are_read():
    # the real file of the tuning PR (no data needed)
    assert final_test.frozen_xgb_params() == FROZEN


def test_another_final_model_in_choice_is_refused(tmp_path):
    path = tmp_path / "choice.json"
    path.write_text(json.dumps({"final_model": "logreg_AB", "best_params": {}}))
    with pytest.raises(ValueError, match="not 'xgb_AB_tuned'"):
        final_test.frozen_xgb_params(path)


def test_run_writes_the_files_and_evaluates_them_with_allow_test(grouped_table, tmp_path, choice_file, capsys):
    train, test = split_fake(grouped_table)
    metrics = final_test.run(train, test, tmp_path, choice_file)
    assert list(metrics) == ["xgb_AB_tuned", "logreg_AB", "rule_A_canonical"]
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


def test_the_main_model_is_xgboost_with_the_frozen_settings_fitted_on_train(grouped_table, tmp_path, choice_file):
    train, test = split_fake(grouped_table)
    final_test.run(train, test, tmp_path, choice_file)
    expected = (tune_trees.Boosted(**FROZEN).fit(run_trees.feature_table(train, "AB"), train["label"])
                .predict(run_trees.feature_table(test, "AB")))
    saved = pd.read_csv(tmp_path / "xgb_AB_tuned" / "test_predictions.csv")
    np.testing.assert_allclose(saved["probability"], expected, rtol=0, atol=1e-6)   # xgboost gives float32
    rule = run_trees.SeedRule().fit(run_trees.feature_table(train, "A"), train["label"])
    saved_rule = pd.read_csv(tmp_path / "rule_A_canonical" / "test_predictions.csv")
    np.testing.assert_allclose(saved_rule["probability"], rule.predict(run_trees.feature_table(test, "A")))


def test_test_labels_do_not_change_the_predictions(grouped_table, tmp_path, choice_file, capsys):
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


def must_not_be_called(*args, **kwargs):
    raise AssertionError("the data was loaded")


def test_main_without_confirm_loads_nothing(monkeypatch):
    monkeypatch.setattr(data, "load_test", must_not_be_called)
    monkeypatch.setattr(data, "get_split", must_not_be_called)
    with pytest.raises(SystemExit, match="ONCE, together"):
        final_test.main([])


def test_main_refuses_a_second_run(tmp_path, monkeypatch):
    monkeypatch.setattr(final_test, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(data, "load_test", must_not_be_called)
    monkeypatch.setattr(data, "get_split", must_not_be_called)
    (tmp_path / "logreg_AB").mkdir()
    (tmp_path / "logreg_AB" / "test_predictions.csv").write_text("sample_id,probability\n")
    assert final_test.already_run(tmp_path) == [tmp_path / "logreg_AB" / "test_predictions.csv"]
    with pytest.raises(SystemExit, match="already evaluated"):
        final_test.main(["--confirm"])


def test_main_with_confirm_uses_the_train_rows_and_the_test_loader(grouped_table, tmp_path, monkeypatch, capsys):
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
    assert "summary (official test set)" in capsys.readouterr().out
