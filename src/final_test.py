"""The ONE evaluation on the official test set, run by both of us together after the models are frozen.

Fixed in NOTES.md before any run (entry "Fixed BEFORE any run on the official test set", 2026-12-11):
    main model   xgb_AB_tuned      XGBoost on A+B, the settings of results/tuning/choice.json
    references   logreg_AB         logistic regression on A+B (run_trees settings)
                 rule_A_canonical  the canonical seed rule (group A)
Each model is fitted ONLY on the 6512 train rows of data.get_split() (the validation rows are not added), with the
settings already in the repo; nothing is tuned or chosen here. The test rows only enter through the predictions and
the answers file.

Run from the repository root, ONCE, together (the flag is required on purpose):
    python -m src.final_test --confirm
It refuses to run again if a test_predictions.csv of these models already exists. For each model it writes
results/<model>/test_predictions.csv (sample_id,probability) and test_answers.csv (sample_id,label), then runs the
shared evaluator with --allow-test, which prints the table and writes results/<model>/test_metrics.json.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src import data, evaluate, run_trees, tune_trees

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHOICE_PATH = RESULTS_DIR / "tuning" / "choice.json"
MAIN_MODEL = "xgb_AB_tuned"
REFERENCES = ["logreg_AB", "rule_A_canonical"]
MODELS = [MAIN_MODEL] + REFERENCES


def frozen_xgb_params(choice_path=CHOICE_PATH):
    """The frozen settings of the main model, from the file written by the tuning PR."""
    choice = json.loads(Path(choice_path).read_text(encoding="utf-8"))
    if choice["final_model"] != MAIN_MODEL:
        raise ValueError(f"{choice_path} says the final model is {choice['final_model']!r}, not {MAIN_MODEL!r}")
    return choice["best_params"][MAIN_MODEL]


def make_models(choice_path=CHOICE_PATH):
    """results folder -> (a class-like callable with no arguments, feature groups)."""
    params = frozen_xgb_params(choice_path)
    _folder, logreg_class, logreg_groups = run_trees.MODELS["logreg_ab"]
    _folder, rule_class, rule_groups = run_trees.MODELS["rule"]
    return {
        MAIN_MODEL: (tune_trees.maker(tune_trees.Boosted, params), tune_trees.GROUPS),
        "logreg_AB": (logreg_class, logreg_groups),
        "rule_A_canonical": (rule_class, rule_groups),
    }


def already_run(results_dir=RESULTS_DIR):
    """The test predictions files that exist already (empty = the test set was not run yet)."""
    return [path for model in MODELS
            if (path := Path(results_dir) / model / "test_predictions.csv").exists()]


def run(train, test, results_dir=RESULTS_DIR, choice_path=CHOICE_PATH):
    """Fit each model on `train`, write its test predictions and answers, evaluate with --allow-test.

    Returns {model: the 8 metrics}.
    """
    if not test["sample_id"].str.startswith("test_").all():
        raise ValueError("the test table must have sample_id test_<row> (use data.load_test())")
    if train["sample_id"].str.startswith("test_").any():
        raise ValueError("the train table has test_ rows")
    models = make_models(choice_path)
    metrics = {}
    for folder, (model_class, groups) in models.items():
        model = model_class().fit(run_trees.feature_table(train, groups), train["label"])
        probabilities = model.predict(run_trees.feature_table(test, groups))
        out_dir = Path(results_dir) / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        predictions, answers = out_dir / "test_predictions.csv", out_dir / "test_answers.csv"
        pd.DataFrame({"sample_id": test["sample_id"], "probability": probabilities}).to_csv(predictions, index=False)
        data.write_answers(test, answers)
        print(f"\n== {folder}" + ("   (main model)" if folder == MAIN_MODEL else "   (reference)"))
        evaluate.main(["--predictions", str(predictions), "--answers", str(answers), "--allow-test"])
        metrics[folder] = json.loads((out_dir / "test_metrics.json").read_text(encoding="utf-8"))["metrics"]
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="The one evaluation on the official test set (run it together).")
    parser.add_argument("--confirm", action="store_true",
                        help="required: both of us agree that the models are frozen and the test set is run now")
    args = parser.parse_args(argv)
    if not args.confirm:
        sys.exit("Not run: the official test set is evaluated ONCE, together (WORKFLOW.md point 7). "
                 "Add --confirm when that moment has come.")
    done = already_run(RESULTS_DIR)
    if done:
        sys.exit("Not run: the test set was already evaluated, these files exist: "
                 + ", ".join(str(path) for path in done))

    train, _validation = data.get_split()
    del _validation   # the validation rows are not used: the models are fitted on the 6512 train rows only
    test = data.load_test()
    print(f"train rows: {len(train)}   test rows: {len(test)}   main model: {MAIN_MODEL}   references: {REFERENCES}")
    metrics = run(train, test, RESULTS_DIR)
    print("\n== summary (official test set)")
    print(pd.DataFrame(metrics).T[["roc_auc", "pr_auc", "log_loss"]].to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
