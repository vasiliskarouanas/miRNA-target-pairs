"""Tests for src/test_confidence.py: the intervals come only from saved files and are reproducible.

Everything here is built from hand-made tables in tmp_path; no data file, no model, no network.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import test_confidence


def write_model(results_dir, folder, probabilities, labels, split="test", prefix="test_"):
    """Write one model's prediction and answer files the way src/final_test.py writes them."""
    model_dir = results_dir / folder
    model_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = [f"{prefix}{row}" for row in range(len(labels))]
    pd.DataFrame({"sample_id": sample_ids, "probability": probabilities}).to_csv(
        model_dir / f"{split}_predictions.csv", index=False)
    pd.DataFrame({"sample_id": sample_ids, "label": labels}).to_csv(
        model_dir / f"{split}_answers.csv", index=False)
    return model_dir


LABELS = np.array([0, 1] * 30)


@pytest.fixture
def two_models(tmp_path):
    """results/ with "good" (informative but not perfect) and "copy" (exactly the same probabilities)."""
    generator = np.random.default_rng(3)
    probabilities = np.clip(0.5 + 0.10 * (LABELS * 2 - 1) + generator.normal(0, 0.3, len(LABELS)), 0.01, 0.99)
    write_model(tmp_path, "good", probabilities, LABELS)
    write_model(tmp_path, "copy", probabilities, LABELS)
    return tmp_path


def test_the_models_are_the_six_frozen_ones():
    """The script must describe exactly the models of the one official test run."""
    assert sorted(test_confidence.MODELS) == sorted(test_confidence.final_test.MODELS)
    assert (test_confidence.final_test.PETROS_MAIN, test_confidence.final_test.MAIN_MODEL) \
        in test_confidence.PAIRS


def test_estimate_equals_the_shared_evaluator(two_models):
    """The point estimate of the table is the number the shared evaluator reports."""
    scores, _ = test_confidence.run(two_models, models=["good"], pairs=[], rounds=50)
    metrics = test_confidence.evaluate.evaluate(two_models / "good" / "test_predictions.csv",
                                                two_models / "good" / "test_answers.csv",
                                                allow_test=True)["metrics"]
    row = scores[scores["metric"] == "roc_auc"].iloc[0]
    assert row["estimate"] == pytest.approx(metrics["roc_auc"])
    assert scores[scores["metric"] == "pr_auc"].iloc[0]["estimate"] == pytest.approx(metrics["pr_auc"])


def test_the_interval_contains_the_estimate_and_has_a_width(two_models):
    scores, _ = test_confidence.run(two_models, models=["good"], pairs=[], rounds=200)
    for _, row in scores.iterrows():
        assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
        assert row["half_width"] > 0
        assert row["ci_high"] - row["ci_low"] == pytest.approx(2 * row["half_width"])


def test_same_seed_gives_exactly_the_same_interval(two_models):
    """Reproducible: the saved numbers can be checked by running the script again."""
    first, _ = test_confidence.run(two_models, models=["good"], pairs=[], rounds=200, seed=7)
    second, _ = test_confidence.run(two_models, models=["good"], pairs=[], rounds=200, seed=7)
    pd.testing.assert_frame_equal(first, second)
    other, _ = test_confidence.run(two_models, models=["good"], pairs=[], rounds=200, seed=8)
    assert not np.allclose(first["ci_low"], other["ci_low"])


def test_a_model_against_its_own_copy_is_exactly_zero(two_models):
    """The differences are paired: the same drawn rows for both models, so a copy differs by 0."""
    _, differences = test_confidence.run(two_models, models=["good", "copy"],
                                         pairs=[("good", "copy")], rounds=200)
    assert (differences["difference"] == 0).all()
    assert (differences["ci_low"] == 0).all() and (differences["ci_high"] == 0).all()


def test_a_perfect_model_has_the_interval_one(tmp_path):
    """A model that separates the classes perfectly: every bootstrap round gives ROC-AUC 1."""
    write_model(tmp_path, "perfect", LABELS * 0.9 + 0.05, LABELS)
    scores, _ = test_confidence.run(tmp_path, models=["perfect"], pairs=[], rounds=100)
    roc = scores[scores["metric"] == "roc_auc"].iloc[0]
    assert roc["estimate"] == 1.0 and roc["ci_low"] == 1.0 and roc["ci_high"] == 1.0


def test_every_drawn_sample_has_both_classes(two_models):
    """A sample with one class has no ROC-AUC; such draws must be replaced, not scored."""
    draws = test_confidence.bootstrap_indices(len(LABELS), LABELS, rounds=300, seed=1)
    assert draws.shape == (300, len(LABELS))
    assert all(len(np.unique(LABELS[drawn])) == 2 for drawn in draws)
    # and the draws really are random rows with replacement, not the rows themselves
    assert any(len(np.unique(drawn)) < len(LABELS) for drawn in draws)


def test_the_bootstrap_values_are_centred_on_the_estimate(two_models):
    """Sanity: the interval of a known AUC brackets it and is not absurdly wide."""
    scores, _ = test_confidence.run(two_models, models=["good"], pairs=[], rounds=500)
    roc = scores[scores["metric"] == "roc_auc"].iloc[0]
    table = test_confidence.evaluate.load_and_check(two_models / "good" / "test_predictions.csv",
                                                    two_models / "good" / "test_answers.csv",
                                                    allow_test=True)
    assert roc["estimate"] == pytest.approx(roc_auc_score(table["label"], table["probability"]))
    assert roc["half_width"] < 0.5


def test_models_on_different_rows_are_refused(tmp_path):
    """Paired differences would be meaningless if the two models covered different test rows."""
    write_model(tmp_path, "good", np.linspace(0.01, 0.99, len(LABELS)), LABELS)
    write_model(tmp_path, "other", np.linspace(0.01, 0.99, len(LABELS) - 2), LABELS[:-2])
    with pytest.raises(ValueError, match="not the same rows"):
        test_confidence.run(tmp_path, models=["good", "other"], pairs=[], rounds=10)


def test_different_answers_for_the_same_rows_are_refused(tmp_path):
    """The six models of the test run share one answers file; a different label is an error."""
    write_model(tmp_path, "good", np.linspace(0.01, 0.99, len(LABELS)), LABELS)
    flipped = LABELS.copy()
    flipped[0] = 1 - flipped[0]
    write_model(tmp_path, "other", np.linspace(0.01, 0.99, len(LABELS)), flipped)
    with pytest.raises(ValueError, match="answers differ"):
        test_confidence.run(tmp_path, models=["good", "other"], pairs=[], rounds=10)


def test_a_missing_file_raises_and_writes_nothing(tmp_path):
    """It can only describe files that exist: it never invents or re-runs a prediction."""
    with pytest.raises((FileNotFoundError, OSError)):
        test_confidence.run(tmp_path, models=["missing"], pairs=[], rounds=10)
    assert not (tmp_path / test_confidence.OUT_NAME).exists()


def test_validation_style_ids_are_allowed_but_test_ids_need_the_flag(tmp_path):
    """The files are read with the checks of the shared evaluator (allow_test=True here)."""
    write_model(tmp_path, "good", np.linspace(0.01, 0.99, len(LABELS)), LABELS)
    table = test_confidence.evaluate.load_and_check(tmp_path / "good" / "test_predictions.csv",
                                                    tmp_path / "good" / "test_answers.csv",
                                                    allow_test=True)
    assert len(table) == len(LABELS)
    with pytest.raises(ValueError, match="official test set"):
        test_confidence.evaluate.load_and_check(tmp_path / "good" / "test_predictions.csv",
                                                tmp_path / "good" / "test_answers.csv")
