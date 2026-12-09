"""Tests for src/evaluate.py (all offline, with small made-up files)."""
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from src import evaluate

# A small example whose metrics can be computed by hand.
# 5 positives and 3 negatives, threshold 0.5 (a probability of exactly 0.5 means class 1):
#   positives: 0.9 0.8 0.7 | 0.45 0.3     -> predicted 1 1 1 | 0 0     -> TP=3, FN=2
#   negatives: 0.5         | 0.2  0.1     -> predicted 1     | 0 0     -> FP=1, TN=2
IDS = [f"train_{i}" for i in range(8)]
LABELS = [1, 1, 1, 1, 1, 0, 0, 0]
PROBABILITIES = [0.9, 0.8, 0.7, 0.45, 0.3, 0.5, 0.2, 0.1]

EXPECTED = {
    # 15 (positive, negative) pairs; the positive has the higher probability in 13 of them
    # (0.9, 0.8, 0.7 beat all 3 negatives, 0.45 and 0.3 beat 2 each: 3+3+3+2+2 = 13)
    "roc_auc": 13 / 15,
    # ranking: P P P N P P N N. Precision at each positive: 1, 1, 1, 4/5, 5/6
    # average precision = (1 + 1 + 1 + 4/5 + 5/6) / 5 = 139/150
    "pr_auc": 139 / 150,
    "accuracy": (3 + 2) / 8,
    "balanced_accuracy": (3 / 5 + 2 / 3) / 2,  # (recall + specificity) / 2
    "precision": 3 / 4,  # TP / (TP + FP)
    "recall": 3 / 5,  # TP / (TP + FN)
    "f1": 2 / 3,  # 2*TP / (2*TP + FP + FN) = 6/9
    # mean of -ln(probability of the true class)
    "log_loss": -(math.log(0.9) + math.log(0.8) + math.log(0.7) + math.log(0.45) + math.log(0.3)
                  + math.log(1 - 0.5) + math.log(1 - 0.2) + math.log(1 - 0.1)) / 8,
}


def make_frames():
    predictions = pd.DataFrame({"sample_id": IDS, "probability": PROBABILITIES})
    answers = pd.DataFrame({"sample_id": IDS, "label": LABELS})
    return predictions, answers


def save(tmp_path, predictions, answers, prefix="validation"):
    predictions_path = tmp_path / f"{prefix}_predictions.csv"
    answers_path = tmp_path / f"{prefix}_answers.csv"
    predictions.to_csv(predictions_path, index=False)
    answers.to_csv(answers_path, index=False)
    return predictions_path, answers_path


# ---------- metrics ----------

def test_metrics_match_the_hand_calculation(tmp_path):
    result = evaluate.evaluate(*save(tmp_path, *make_frames()))
    assert result["n_samples"] == 8
    assert result["threshold"] == 0.5
    assert result["metrics"] == pytest.approx(EXPECTED)


def test_roc_auc_and_pr_auc_come_first(tmp_path):
    result = evaluate.evaluate(*save(tmp_path, *make_frames()))
    assert list(result["metrics"])[:2] == ["roc_auc", "pr_auc"]
    assert len(result["metrics"]) == 8
    table = evaluate.format_table(result)
    assert (table.index("ROC-AUC") < table.index("PR-AUC (average precision)")
            < table.index("Accuracy"))


def test_row_order_does_not_matter(tmp_path):
    predictions, answers = make_frames()
    result = evaluate.evaluate(*save(tmp_path, predictions.iloc[::-1], answers))
    assert result["metrics"] == pytest.approx(EXPECTED)


def test_extra_columns_are_ignored(tmp_path):
    predictions, answers = make_frames()
    predictions["model"] = "rf"
    predictions["note"] = 123
    answers["noncodingRNA"] = "ACGU"
    result = evaluate.evaluate(*save(tmp_path, predictions, answers))
    assert result["metrics"] == pytest.approx(EXPECTED)


def test_all_probabilities_0_5():
    # everything is predicted as class 1; the 5 positives are 5/8 of the rows
    labels = pd.Series(LABELS)
    metrics = evaluate.calculate_metrics(labels, pd.Series([0.5] * 8))
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["pr_auc"] == pytest.approx(5 / 8)
    assert metrics["accuracy"] == pytest.approx(5 / 8)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(5 / 8)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["log_loss"] == pytest.approx(math.log(2))


def test_nothing_predicted_as_positive_gives_zero_not_a_warning():
    # all probabilities are below 0.5, so precision/recall/F1 are 0 (zero_division=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = evaluate.calculate_metrics(pd.Series(LABELS), pd.Series([0.1] * 8))
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["accuracy"] == pytest.approx(3 / 8)


# ---------- problems in the files (Q9): every one is an error ----------

def with_columns(**columns):
    """Return a function that replaces whole columns of (predictions, answers)."""
    def change(predictions, answers):
        for name, values in columns.items():
            frame = predictions if name in predictions.columns and name != "sample_id" else answers
            frame[name] = values
    return change


def duplicate_in_predictions(predictions, answers):
    predictions["sample_id"] = [IDS[0], IDS[0]] + IDS[2:]


def duplicate_in_answers(predictions, answers):
    answers["sample_id"] = [IDS[0], IDS[0]] + IDS[2:]


def missing_from_predictions(predictions, answers):
    predictions.drop(index=0, inplace=True)


def extra_in_predictions(predictions, answers):
    predictions.loc[len(predictions)] = ["train_99", 0.5]


def no_probability_column(predictions, answers):
    predictions.rename(columns={"probability": "prob"}, inplace=True)


def no_label_column(predictions, answers):
    answers.rename(columns={"label": "y"}, inplace=True)


def no_rows(predictions, answers):
    predictions.drop(index=predictions.index, inplace=True)
    answers.drop(index=answers.index, inplace=True)


problems = {
    "duplicate sample_id in predictions": (duplicate_in_predictions, "duplicate sample_id"),
    "duplicate sample_id in answers": (duplicate_in_answers, "duplicate sample_id"),
    "sample_id missing from predictions": (missing_from_predictions,
                                           "in the answers but not in the predictions"),
    "extra sample_id in predictions": (extra_in_predictions,
                                       "in the predictions but not in the answers"),
    "probability is empty": (with_columns(probability=[np.nan] + PROBABILITIES[1:]),
                             "empty or not a number"),
    "probability is text": (with_columns(probability=["abc"] + PROBABILITIES[1:]),
                            "empty or not a number"),
    "probability above 1": (with_columns(probability=[1.2] + PROBABILITIES[1:]),
                            "between 0 and 1"),
    "probability below 0": (with_columns(probability=[-0.1] + PROBABILITIES[1:]),
                            "between 0 and 1"),
    "label 2": (with_columns(label=[2] + LABELS[1:]), "label is not 0 or 1"),
    "label empty": (with_columns(label=[np.nan] + LABELS[1:]), "label is not 0 or 1"),
    "only one class": (with_columns(label=[1] * 8), "only one class"),
    "no probability column": (no_probability_column, "missing columns"),
    "no label column": (no_label_column, "missing columns"),
    "no rows": (no_rows, "no rows"),
}


@pytest.mark.parametrize("change, message", problems.values(), ids=problems.keys())
def test_problem_in_files_is_an_error(tmp_path, change, message):
    predictions, answers = make_frames()
    change(predictions, answers)
    with pytest.raises(ValueError, match=message):
        evaluate.evaluate(*save(tmp_path, predictions, answers))


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="Error"):
        evaluate.main(["--predictions", str(tmp_path / "nope.csv"),
                       "--answers", str(tmp_path / "nope_too.csv")])


# ---------- the official test set is refused (Q7) ----------

TEST_IDS = [f"test_{i}" for i in range(8)]


def test_test_ids_in_both_files_are_refused(tmp_path):
    predictions, answers = make_frames()
    predictions["sample_id"] = TEST_IDS
    answers["sample_id"] = TEST_IDS
    with pytest.raises(ValueError, match="test_"):
        evaluate.evaluate(*save(tmp_path, predictions, answers))


def test_test_ids_in_only_one_file_are_refused(tmp_path):
    predictions, answers = make_frames()
    predictions["sample_id"] = TEST_IDS
    with pytest.raises(ValueError, match="test_"):
        evaluate.evaluate(*save(tmp_path, predictions, answers))


def test_test_ids_are_accepted_with_allow_test(tmp_path):
    predictions, answers = make_frames()
    predictions["sample_id"] = TEST_IDS
    answers["sample_id"] = TEST_IDS
    result = evaluate.evaluate(*save(tmp_path, predictions, answers), allow_test=True)
    assert result["metrics"] == pytest.approx(EXPECTED)


# ---------- command line ----------

def test_cli_prints_the_table_and_saves_metrics_json_next_to_predictions(tmp_path, capsys):
    predictions_path, answers_path = save(tmp_path, *make_frames())
    evaluate.main(["--predictions", str(predictions_path), "--answers", str(answers_path)])

    output = capsys.readouterr().out
    assert "ROC-AUC" in output and "PR-AUC (average precision)" in output
    saved = json.loads((tmp_path / "validation_metrics.json").read_text(encoding="utf-8"))
    assert saved["n_samples"] == 8
    assert saved["metrics"] == pytest.approx(EXPECTED)


def test_cli_out_option(tmp_path):
    predictions_path, answers_path = save(tmp_path, *make_frames())
    out = tmp_path / "somewhere" / "my_metrics.json"
    evaluate.main(["--predictions", str(predictions_path), "--answers", str(answers_path),
                   "--out", str(out)])
    assert out.exists()
    assert not (tmp_path / "validation_metrics.json").exists()


def test_cli_refuses_test_ids_and_writes_nothing(tmp_path):
    predictions, answers = make_frames()
    predictions["sample_id"] = TEST_IDS
    answers["sample_id"] = TEST_IDS
    predictions_path, answers_path = save(tmp_path, predictions, answers, prefix="test")
    with pytest.raises(SystemExit, match="test_"):
        evaluate.main(["--predictions", str(predictions_path), "--answers", str(answers_path)])
    assert list(tmp_path.glob("*.json")) == []


def test_cli_allow_test_flag(tmp_path):
    predictions, answers = make_frames()
    predictions["sample_id"] = TEST_IDS
    answers["sample_id"] = TEST_IDS
    predictions_path, answers_path = save(tmp_path, predictions, answers, prefix="test")
    evaluate.main(["--predictions", str(predictions_path), "--answers", str(answers_path),
                   "--allow-test"])
    assert (tmp_path / "test_metrics.json").exists()


# ---------- name of the metrics file: <prefix>_predictions.csv -> <prefix>_metrics.json ----------

@pytest.mark.parametrize("predictions_name, metrics_name", [
    ("validation_predictions.csv", "validation_metrics.json"),
    ("test_predictions.csv", "test_metrics.json"),
    ("rf_validation_predictions.csv", "rf_validation_metrics.json"),
])
def test_metrics_file_name_follows_the_predictions_file(tmp_path, predictions_name, metrics_name):
    assert evaluate.default_out_path(tmp_path / predictions_name) == tmp_path / metrics_name


BAD_NAMES = ["predictions.csv", "_predictions.csv", "validation_preds.csv",
             "validation_predictions.txt", "validation_predictions.csv.bak"]


@pytest.mark.parametrize("name", BAD_NAMES)
def test_other_predictions_file_names_need_out(tmp_path, name):
    with pytest.raises(ValueError, match="--out"):
        evaluate.default_out_path(tmp_path / name)


def test_cli_with_other_file_name_is_an_error_asking_for_out(tmp_path):
    predictions, answers = make_frames()
    predictions_path = tmp_path / "my_preds.csv"
    answers_path = tmp_path / "answers.csv"
    predictions.to_csv(predictions_path, index=False)
    answers.to_csv(answers_path, index=False)
    with pytest.raises(SystemExit, match="--out"):
        evaluate.main(["--predictions", str(predictions_path), "--answers", str(answers_path)])
    assert list(tmp_path.glob("*.json")) == []


def test_cli_with_other_file_name_works_with_out(tmp_path):
    predictions, answers = make_frames()
    predictions_path = tmp_path / "my_preds.csv"
    answers_path = tmp_path / "answers.csv"
    predictions.to_csv(predictions_path, index=False)
    answers.to_csv(answers_path, index=False)
    out = tmp_path / "chosen.json"
    evaluate.main(["--predictions", str(predictions_path), "--answers", str(answers_path),
                   "--out", str(out)])
    assert out.exists()
