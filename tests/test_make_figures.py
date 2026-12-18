"""Tests for src/make_figures.py: the figures are drawn only from saved files, and never from a model."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src import evaluate, make_figures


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


@pytest.fixture
def fake_results(tmp_path):
    """A results/ with the six frozen folders, each with test files on the same 40 answers."""
    generator = np.random.default_rng(0)
    labels = np.array([0, 1] * 20)
    for number, (folder, _label, _group) in enumerate(make_figures.CURVE_MODELS):
        # a different, but always informative, model per folder
        noise = generator.normal(0, 0.3 + 0.1 * number, size=len(labels))
        probabilities = np.clip(0.5 + 0.3 * (labels - 0.5) * 2 + noise, 0.001, 0.999)
        write_model(tmp_path, folder, probabilities, labels)
    pd.DataFrame({
        "strongest_seed_match": ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer", "none", "ALL_train"],
        "pairs": [233, 282, 100, 158, 219, 5520, 6512],
        "share_label_1": [0.9957, 0.9716, 0.9, 0.8354, 0.8311, 0.427, 0.5017],
    }).to_csv(tmp_path / make_figures.SEED_TABLE, index=False)
    return tmp_path


def test_the_six_folders_are_the_frozen_models():
    """The figure must show exactly the models of the one test run, in the order of Table 2."""
    folders = [folder for folder, _label, _group in make_figures.CURVE_MODELS]
    assert sorted(folders) == sorted(make_figures.final_test.MODELS)
    assert folders[0] == make_figures.final_test.PETROS_MAIN
    assert make_figures.final_test.MAIN_MODEL in folders
    assert {group for _f, _l, group in make_figures.CURVE_MODELS} == {"A", "B"}


def test_areas_equal_the_shared_evaluator(fake_results):
    """The areas printed in the legend are the same numbers the evaluator reports."""
    folder = make_figures.CURVE_MODELS[0][0]
    table = make_figures.load_pairs(folder, fake_results)
    result = make_figures.curves_of(table)
    metrics = evaluate.evaluate(fake_results / folder / "test_predictions.csv",
                               fake_results / folder / "test_answers.csv", allow_test=True)["metrics"]
    assert result["roc_auc"] == pytest.approx(metrics["roc_auc"])
    assert result["pr_auc"] == pytest.approx(metrics["pr_auc"])
    assert result["roc_auc"] == pytest.approx(roc_auc_score(table["label"], table["probability"]))
    assert result["pr_auc"] == pytest.approx(average_precision_score(table["label"], table["probability"]))
    assert result["positive_share"] == pytest.approx(0.5)


def test_curves_start_and_end_where_they_must(fake_results):
    """A ROC curve runs from (0,0) to (1,1) and its steps never go down."""
    table = make_figures.load_pairs(make_figures.CURVE_MODELS[1][0], fake_results)
    false_positive, true_positive = make_figures.curves_of(table)["roc"]
    assert (false_positive[0], true_positive[0]) == (0.0, 0.0)
    assert (false_positive[-1], true_positive[-1]) == (1.0, 1.0)
    assert (np.diff(false_positive) >= 0).all() and (np.diff(true_positive) >= 0).all()


def test_curves_figure_is_written(fake_results):
    """The two-panel figure is written as a PNG and is not empty."""
    path = make_figures.test_curves_figure(fake_results)
    assert path == fake_results / "figures" / make_figures.CURVES_NAME
    assert path.exists() and path.stat().st_size > 5000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_seed_figure_is_written_and_skips_the_total_row(fake_results, monkeypatch):
    """The bars are the 6 match types; the ALL_train row becomes the reference line, not a bar."""
    seen = {}
    original = make_figures.plt.subplots

    def remember(*args, **kwargs):
        figure, axes = original(*args, **kwargs)
        seen["axes"] = axes
        return figure, axes

    monkeypatch.setattr(make_figures.plt, "subplots", remember)
    path = make_figures.seed_match_figure(fake_results)
    assert path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    labels = [text.get_text() for text in seen["axes"].get_xticklabels()]
    assert labels == make_figures.SEED_ORDER
    assert make_figures.TOTAL_ROW not in labels


def test_nothing_is_drawn_without_saved_predictions(tmp_path):
    """No results file -> a clear error. The figures never fit or run a model to get data."""
    with pytest.raises(FileNotFoundError, match="nothing is re-run here"):
        make_figures.load_pairs(make_figures.final_test.MAIN_MODEL, tmp_path)
    with pytest.raises(FileNotFoundError):
        make_figures.test_curves_figure(tmp_path)
    assert not (tmp_path / "figures").exists() or list((tmp_path / "figures").iterdir()) == []


def test_the_models_must_share_the_same_answers(fake_results):
    """If one folder was scored on other rows, the figure is refused instead of drawn."""
    other = make_figures.CURVE_MODELS[2][0]
    write_model(fake_results, other, [0.5] * 10, [0, 1] * 5)
    with pytest.raises(ValueError, match="not scored on the same answers"):
        make_figures.test_curves_figure(fake_results)


def test_the_evaluator_checks_still_apply(fake_results):
    """A broken predictions file is refused by the evaluator's own checks."""
    folder = make_figures.CURVE_MODELS[0][0]
    path = fake_results / folder / "test_predictions.csv"
    table = pd.read_csv(path)
    table.loc[0, "probability"] = 1.5
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="probability must be between 0 and 1"):
        make_figures.load_pairs(folder, fake_results)


def test_main_writes_both_figures(fake_results, capsys):
    """The command line writes both files and says where they are."""
    make_figures.main(["--results-dir", str(fake_results)])
    printed = capsys.readouterr().out
    for name in (make_figures.CURVES_NAME, make_figures.SEED_NAME):
        assert (fake_results / "figures" / name).exists()
        assert name in printed


def test_no_figure_is_drawn_from_validation_ids_by_accident(tmp_path):
    """load_pairs asks for test files; train_ ids in them are a mistake the evaluator catches."""
    folder = make_figures.final_test.MAIN_MODEL
    write_model(tmp_path, folder, [0.4, 0.6] * 10, [0, 1] * 10, prefix="train_")
    table = make_figures.load_pairs(folder, tmp_path)       # allow_test is wider, train_ ids pass
    assert len(table) == 20
    # but the same files under the validation name are refused when test_ ids are inside
    write_model(tmp_path, folder, [0.4, 0.6] * 10, [0, 1] * 10, split="validation", prefix="test_")
    with pytest.raises(ValueError, match="official test set"):
        make_figures.load_pairs(folder, tmp_path, split="validation")
