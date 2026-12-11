"""Tests for src/tune_trees.py: the search space, the models, the choice of the best config, the rule for the final
model and the whole run on the small hand-made table of tests/conftest.py. All offline.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import evaluate, grouped_cv, run_trees, tune_trees


@pytest.fixture
def few_trees(monkeypatch):
    """The plumbing tests do not need 500 trees (the real setting is checked below without fitting)."""
    monkeypatch.setattr(run_trees, "N_TREES", 20)


# ---------- what NOTES.md fixed before the run ----------

def test_the_protocol_is_what_notes_says():
    assert tune_trees.GROUPS == "AB"
    assert tune_trees.SCHEME == "site"
    assert tune_trees.SEED == 42
    assert (tune_trees.N_XGB, tune_trees.N_RF) == (20, 10)
    assert tune_trees.REFERENCE == "logreg_AB" and tune_trees.MARGIN == 0.005
    assert tune_trees.CANDIDATES == ["logreg_AB", "rf_AB", "rf_AB_tuned", "xgb_AB_tuned"]
    assert tune_trees.XGB_SPACE == {
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
        "max_depth": [2, 3, 4, 5, 6, 8],
        "n_estimators": [100, 200, 300, 500, 800],
        "min_child_weight": [1, 3, 5, 10, 20],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.7, 0.9, 1.0],
    }
    assert tune_trees.RF_SPACE == {
        "max_depth": [None, 4, 6, 8, 12, 16],
        "min_samples_leaf": [1, 5, 10, 20, 50, 100],
        "max_features": ["sqrt", 0.5, 0.8, 1.0],
    }


@pytest.mark.parametrize("space, n", [(tune_trees.XGB_SPACE, 20), (tune_trees.RF_SPACE, 10)])
def test_sample_configs_are_repeatable_different_and_inside_the_space(space, n):
    configs = tune_trees.sample_configs(space, n)
    assert len(configs) == n
    assert configs == tune_trees.sample_configs(space, n)                  # seed 42 every time
    assert configs != tune_trees.sample_configs(space, n, seed=0)
    assert len({json.dumps(c, sort_keys=True) for c in configs}) == n      # no config twice
    for config in configs:
        assert set(config) == set(space)
        assert all(config[name] in space[name] for name in space)


# ---------- the two models ----------

def test_tuned_forest_keeps_500_trees_and_seed_42_and_takes_the_settings():
    params = tune_trees.TunedForest(max_depth=6, min_samples_leaf=20, max_features=0.5).model.get_params()
    assert params["n_estimators"] == 500 and params["random_state"] == 42
    assert (params["max_depth"], params["min_samples_leaf"], params["max_features"]) == (6, 20, 0.5)
    assert params["criterion"] == "gini" and params["bootstrap"] is True               # the rest is the default
    assert params["n_jobs"] is None             # one thread: the same probabilities to the last decimal every run


def test_boosted_has_seed_42_hist_and_the_settings():
    params = tune_trees.Boosted(learning_rate=0.05, max_depth=3, n_estimators=200).model.get_params()
    assert params["random_state"] == 42 and params["tree_method"] == "hist"
    assert (params["learning_rate"], params["max_depth"], params["n_estimators"]) == (0.05, 3, 200)
    assert params["early_stopping_rounds"] is None                                    # no early stopping


@pytest.mark.parametrize("model_class, params", [
    (tune_trees.Boosted, {"n_estimators": 50, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 0.7}),
    (tune_trees.TunedForest, {"min_samples_leaf": 5, "max_features": 0.5}),
])
def test_the_models_learn_and_repeat_themselves(model_class, params, grouped_table, few_trees):
    x = run_trees.feature_table(grouped_table, "AB")
    labels = grouped_table["label"]
    first = model_class(**params).fit(x, labels).predict(x)
    second = model_class(**params).fit(x, labels).predict(x)
    np.testing.assert_array_equal(first, second)                         # seed 42: the same every time
    assert ((first >= 0) & (first <= 1)).all()
    assert evaluate.calculate_metrics(labels, first)["roc_auc"] > 0.9   # the 8mer separates the table


# ---------- the best config and the rule ----------

def test_best_config_takes_the_largest_mean_and_the_first_of_a_tie():
    configs = [{"a": 1}, {"a": 2}, {"a": 3}, {"a": 4}]
    table = pd.DataFrame({"config": [1, 2, 3, 4], "roc_auc_mean": [0.70, 0.75, 0.75, 0.60]})
    # the table of `search` is in the drawn order, so the first of the tie (config 2) is the one drawn first
    assert tune_trees.best_config(table, configs) == {"a": 2}
    assert tune_trees.best_config(table.assign(roc_auc_mean=[0.70, 0.75, 0.76, 0.60]), configs) == {"a": 3}


def final(scores):
    return pd.DataFrame({"model": list(scores), "cv_roc_auc_mean": list(scores.values())})


@pytest.mark.parametrize("scores, chosen, best", [
    ({"logreg_AB": 0.7886, "rf_AB": 0.7425, "rf_AB_tuned": 0.7900, "xgb_AB_tuned": 0.7930}, "logreg_AB", "xgb_AB_tuned"),
    ({"logreg_AB": 0.7886, "rf_AB": 0.7425, "rf_AB_tuned": 0.7900, "xgb_AB_tuned": 0.7936}, "xgb_AB_tuned", "xgb_AB_tuned"),
    ({"logreg_AB": 0.7886, "rf_AB": 0.7425, "rf_AB_tuned": 0.7990, "xgb_AB_tuned": 0.7950}, "rf_AB_tuned", "rf_AB_tuned"),
    ({"logreg_AB": 0.7886, "rf_AB": 0.7425, "rf_AB_tuned": 0.7800, "xgb_AB_tuned": 0.7850}, "logreg_AB", "logreg_AB"),
])
def test_choose_final_follows_the_pre_registered_rule(scores, chosen, best):
    result = tune_trees.choose_final(final(scores))
    assert result[0] == chosen and result[1] == best
    assert result[2] == pytest.approx(max(scores.values()) - scores["logreg_AB"])


def test_choose_final_a_difference_of_exactly_the_margin_is_enough():
    # 0.25 and 0.125 are exact in binary, so the difference is exactly 0.125
    assert tune_trees.choose_final(final({"logreg_AB": 0.25, "xgb_AB_tuned": 0.375}), margin=0.125)[0] == "xgb_AB_tuned"
    assert tune_trees.choose_final(final({"logreg_AB": 0.25, "xgb_AB_tuned": 0.37}), margin=0.125)[0] == "logreg_AB"


def test_final_table_by_hand():
    cv = pd.DataFrame({
        "model": ["logreg_AB"] * 3 + ["xgb_AB_tuned"] * 3,
        "fold": [1, 2, 3] * 2,
        "roc_auc": [0.70, 0.80, 0.90, 0.72, 0.79, 0.95],
        "pr_auc": [0.60, 0.70, 0.80, 0.60, 0.70, 0.80],
    })
    metrics = {name: {"roc_auc": 0.5, "pr_auc": 0.6, "log_loss": 0.7} for name in ("logreg_AB", "xgb_AB_tuned")}
    table = tune_trees.final_table(cv, metrics, models=["logreg_AB", "xgb_AB_tuned"]).set_index("model")
    row = table.loc["xgb_AB_tuned"]
    # differences 0.02, -0.01, 0.05: mean 0.02, sd 0.03, better in 2 of 3
    assert row["cv_roc_auc_mean"] == pytest.approx(0.82)
    assert row["roc_diff_vs_logreg"] == pytest.approx(0.02)
    assert row["roc_diff_sd"] == pytest.approx(0.03)
    assert row["roc_folds_better"] == 2
    assert row["pr_diff_vs_logreg"] == pytest.approx(0.0) and row["pr_folds_better"] == 0
    assert table.loc["logreg_AB", "roc_diff_vs_logreg"] == 0
    assert (row["val_roc_auc"], row["val_pr_auc"], row["val_log_loss"]) == (0.5, 0.6, 0.7)


def test_final_table_refuses_different_folds():
    cv = pd.DataFrame({"model": ["logreg_AB", "logreg_AB", "rf_AB"], "fold": [1, 2, 1],
                       "roc_auc": [0.7, 0.8, 0.7], "pr_auc": [0.7, 0.8, 0.7]})
    metrics = {name: {"roc_auc": 0, "pr_auc": 0, "log_loss": 0} for name in ("logreg_AB", "rf_AB")}
    with pytest.raises(ValueError, match="same folds"):
        tune_trees.final_table(cv, metrics, models=["logreg_AB", "rf_AB"])


# ---------- the whole run on the hand-made table ----------

def as_validation(table, labels=None):
    """The same pairs with other sample_ids (they only have to be different from train), optionally other labels."""
    validation = table.assign(sample_id=[f"train_{1000 + n}" for n in range(len(table))])
    return validation if labels is None else validation.assign(label=labels)


def prepare(results_dir, train, validation):
    """What `run` expects to be saved already: the two untuned models and the grouped CV."""
    for name in ("logreg_ab", "rf_ab"):
        run_trees.run(name, train, validation, results_dir)
    grouped_cv.run(train, results_dir, model_names=["logreg_ab", "rf_ab"], schemes=["site"])


def test_run_writes_everything_and_reuses_the_grouped_cv(grouped_table, tmp_path, few_trees):
    validation = as_validation(grouped_table)
    prepare(tmp_path, grouped_table, validation)
    tables = tune_trees.run(grouped_table, validation, tmp_path, n_xgb=3, n_rf=2)

    out_dir = tmp_path / "tuning"
    for name in ("search_xgb.csv", "search_rf.csv", "cv_scores.csv", "final_table.csv", "choice.json"):
        assert (out_dir / name).exists()
    assert len(tables["searches"]["xgb"]) == 3 and len(tables["searches"]["rf"]) == 2
    assert tables["searches"]["xgb"]["config"].tolist() == [1, 2, 3]
    assert tables["final_table"]["model"].tolist() == tune_trees.CANDIDATES
    assert sorted(tables["cv_scores"].groupby("model").size().unique()) == [5]

    # logreg_AB and rf_AB in this run = exactly the site-grouped CV of grouped_cv
    assert tune_trees.compare_with_grouped_cv(tables["cv_scores"], tmp_path) == []

    # the best config is the one with the largest mean of the search, and its CV is the same in cv_scores
    choice = json.loads((out_dir / "choice.json").read_text(encoding="utf-8"))
    search = tables["searches"]["xgb"]
    best_row = search.loc[search["roc_auc_mean"].idxmax()]
    assert choice["best_params"]["xgb_AB_tuned"] == tune_trees.sample_configs(tune_trees.XGB_SPACE, 3)[int(best_row["config"]) - 1]
    xgb_cv = tables["cv_scores"][tables["cv_scores"]["model"] == "xgb_AB_tuned"]
    assert xgb_cv["roc_auc"].mean() == pytest.approx(best_row["roc_auc_mean"])
    assert choice["final_model"] in tune_trees.CANDIDATES

    # the tuned models have the usual validation files, accepted by the evaluator
    for folder in ("rf_AB_tuned", "xgb_AB_tuned"):
        model_dir = tmp_path / folder
        saved = json.loads((model_dir / "validation_metrics.json").read_text(encoding="utf-8"))
        again = evaluate.evaluate(model_dir / "validation_predictions.csv", model_dir / "validation_answers.csv")
        assert saved == again
        row = tables["final_table"].set_index("model").loc[folder]
        assert row["val_roc_auc"] == saved["metrics"]["roc_auc"]


def test_validation_labels_change_nothing_that_is_chosen(grouped_table, tmp_path, few_trees):
    validation = as_validation(grouped_table)
    flipped = as_validation(grouped_table, 1 - grouped_table["label"])
    prepare(tmp_path / "a", grouped_table, validation)
    prepare(tmp_path / "b", grouped_table, flipped)
    a = tune_trees.run(grouped_table, validation, tmp_path / "a", n_xgb=3, n_rf=2)
    b = tune_trees.run(grouped_table, flipped, tmp_path / "b", n_xgb=3, n_rf=2)
    for name in ("xgb", "rf"):
        pd.testing.assert_frame_equal(a["searches"][name], b["searches"][name])
    pd.testing.assert_frame_equal(a["cv_scores"], b["cv_scores"])
    assert a["choice"]["best_params"] == b["choice"]["best_params"]
    assert a["choice"]["final_model"] == b["choice"]["final_model"]      # the rule reads the CV only
    for folder in ("rf_AB_tuned", "xgb_AB_tuned"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a" / folder / "validation_predictions.csv"),
                                      pd.read_csv(tmp_path / "b" / folder / "validation_predictions.csv"))


def test_compare_with_grouped_cv_finds_a_difference(tmp_path):
    folder = tmp_path / "grouped_cv"
    folder.mkdir()
    saved = pd.DataFrame({"model": ["logreg_AB"] * 2 + ["rf_AB"] * 2, "scheme": "site", "fold": [1, 2] * 2,
                          "roc_auc": [0.7, 0.8, 0.6, 0.7], "pr_auc": [0.7, 0.8, 0.6, 0.7]})
    saved.to_csv(folder / "cv_scores.csv", index=False)
    now = saved.drop(columns="scheme")
    assert tune_trees.compare_with_grouped_cv(now, tmp_path) == []
    now.loc[0, "roc_auc"] = 0.71
    assert tune_trees.compare_with_grouped_cv(now, tmp_path) == [
        "logreg_AB: the site-grouped CV is not the same as results/grouped_cv/cv_scores.csv"]
