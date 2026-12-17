"""The ONE evaluation on the official test set, run by both of us together after the models are frozen.

Fixed in NOTES.md before any run, by each member for their own models:

    Vasilis (entry "Fixed BEFORE any run on the official test set", 2026-12-11)
        main model   xgb_AB_tuned            XGBoost on A+B, the settings of results/tuning/choice.json
        references   logreg_AB               logistic regression on A+B (run_trees settings)
                     rule_A_canonical        the canonical seed rule (group A)
    Petros (entry "Fixed BEFORE any run on the official test set", 2026-12-14)
        main model   petros_mean_m1_m3       the plain mean of the probabilities of M1 and M3, no fitted weights
        references   m1_features_gbm         M1: 72 pair features + LightGBM
                     m3_complementarity_cnn  M3: residual CNN on the base-pair grid

Each model is fitted ONLY on the 6512 train rows of data.get_split() (the validation rows are not added), with the
settings already in the repo; nothing is tuned or chosen here. The test rows only enter through the predictions and
the answers file.

The models of mirtar (M1, M3) choose when to stop on a stopping set of 10% carved out of those 6512 rows
(whole groups of similar sites, mirtar.splits.early_stopping_split), so about 5860 rows are fitted. They take
the same rows as the other three, only with the column names of mirtar (as_mirtar) and model seed 0.

Every model of both members is scored by the same shared evaluator (src/evaluate.py) with --allow-test.

Order inside a run: first ALL six models are fitted and predict, and only then is anything written or
evaluated, so that a failure halfway cannot leave a half-written results/ that blocks the second attempt.
The number of torch threads is fixed here (TORCH_THREADS), not taken from the environment, so that the dry
run and this run train the same M3.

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

from mirtar.data import MIN_MIRNA_LENGTH
from mirtar.models import build_model, load_config
from mirtar.splits import early_stopping_split
from src import data, evaluate, run_trees, tune_trees

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHOICE_PATH = RESULTS_DIR / "tuning" / "choice.json"

MAIN_MODEL = "xgb_AB_tuned"
REFERENCES = ["logreg_AB", "rule_A_canonical"]
PETROS_MAIN = "petros_mean_m1_m3"
PETROS_REFERENCES = ["m1_features_gbm", "m3_complementarity_cnn"]
MODELS = [MAIN_MODEL] + REFERENCES + [PETROS_MAIN] + PETROS_REFERENCES

PETROS_SEED = 0          # the model seed frozen in the NOTES entry of 2026-12-14
PETROS_SPLIT = "stratified"   # the shared split; its stopping set holds whole groups of similar sites
TORCH_THREADS = 4        # fixed on purpose: the same number in the dry run and in this run (NOTES)

ROLES = {MAIN_MODEL: "   (main model, Vasilis)", PETROS_MAIN: "   (main model, Petros)"}


def set_torch_threads(threads=TORCH_THREADS):
    """Fix the CPU threads of torch and return what torch reports back."""
    import torch
    torch.set_num_threads(threads)
    return torch.get_num_threads()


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


def as_mirtar(table):
    """The same rows with the column names used by mirtar: mirna, target (nothing is dropped or reordered)."""
    renamed = table.rename(columns={"noncodingRNA": "mirna", "gene": "target"})
    columns = ["sample_id", "mirna", "target"] + (["label"] if "label" in renamed.columns else [])
    missing = [name for name in ["sample_id", "mirna", "target"] if name not in renamed.columns]
    if missing:
        raise ValueError(f"the table has no columns {missing}")
    return renamed[columns]


def check_mirna_lengths(pairs, name):
    """Refuse miRNAs shorter than the seed (positions 2-8) BEFORE anything is fitted.

    src/data.py accepts miRNAs from 1 nt, the models of mirtar cannot encode anything below
    MIN_MIRNA_LENGTH, so such a row would only fail after the fitting time was already spent.
    """
    short = pairs["mirna"].str.len() < MIN_MIRNA_LENGTH
    if short.any():
        raise ValueError(f"{int(short.sum())} {name} rows have a miRNA shorter than {MIN_MIRNA_LENGTH} nt "
                         f"(e.g. {list(pairs.loc[short, 'sample_id'].head(3))}): M1 and M3 cannot encode them")


def vasilis_probabilities(train, test, choice_path=CHOICE_PATH):
    """Fit the three models of Vasilis on `train` and predict `test`. Returns {folder: probabilities}."""
    probabilities = {}
    for folder, (model_class, groups) in make_models(choice_path).items():
        model = model_class().fit(run_trees.feature_table(train, groups), train["label"])
        probabilities[folder] = model.predict(run_trees.feature_table(test, groups))
    return probabilities


def petros_probabilities(train, test, config=None):
    """Fit M1 and M3 on `train` and predict `test`. Returns {folder: probabilities}, the mean included.

    Both models are fitted once, in this call, and the mean is the plain average of those two
    predictions (no fitted weights, no second fit), as frozen in the NOTES entry of 2026-12-14.
    """
    config = config if config is not None else load_config()
    train_pairs, test_pairs = as_mirtar(train), as_mirtar(test)
    check_mirna_lengths(train_pairs, "train")
    check_mirna_lengths(test_pairs, "test")
    fit_part, stop_part = early_stopping_split(train_pairs, PETROS_SPLIT)
    print(f"M1/M3: train={len(train_pairs)} (fit={len(fit_part)}, stop={len(stop_part)}) "
          f"seed={PETROS_SEED} torch threads={set_torch_threads()}")
    probabilities = {}
    for name in PETROS_REFERENCES:
        model = build_model(name, seed=PETROS_SEED, config=config).fit(fit_part, stop_part)
        probabilities[name] = model.predict_proba(test_pairs)
        print(f"  {name}: rounds={model.best_rounds}")
    probabilities[PETROS_MAIN] = sum(probabilities[name] for name in PETROS_REFERENCES) / len(PETROS_REFERENCES)
    return probabilities


def already_run(results_dir=RESULTS_DIR):
    """The test predictions files that exist already (empty = the test set was not run yet)."""
    return [path for model in MODELS
            if (path := Path(results_dir) / model / "test_predictions.csv").exists()]


def write_and_evaluate(folder, test, probabilities, results_dir=RESULTS_DIR):
    """Write the predictions and answers of one model and evaluate them with --allow-test. Returns its metrics."""
    out_dir = Path(results_dir) / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions, answers = out_dir / "test_predictions.csv", out_dir / "test_answers.csv"
    pd.DataFrame({"sample_id": test["sample_id"], "probability": probabilities}).to_csv(predictions, index=False)
    data.write_answers(test, answers)
    print(f"\n== {folder}{ROLES.get(folder, '   (reference)')}")
    evaluate.main(["--predictions", str(predictions), "--answers", str(answers), "--allow-test"])
    return json.loads((out_dir / "test_metrics.json").read_text(encoding="utf-8"))["metrics"]


def run(train, test, results_dir=RESULTS_DIR, choice_path=CHOICE_PATH):
    """Fit every model on `train`, write its test predictions and answers, evaluate with --allow-test.

    Returns {model: the 8 metrics}. Everything is fitted and predicted before anything is written.
    """
    if not test["sample_id"].str.startswith("test_").all():
        raise ValueError("the test table must have sample_id test_<row> (use data.load_test())")
    if train["sample_id"].str.startswith("test_").any():
        raise ValueError("the train table has test_ rows")
    check_mirna_lengths(as_mirtar(train), "train")   # before any fit, not after
    check_mirna_lengths(as_mirtar(test), "test")
    set_torch_threads()

    probabilities = vasilis_probabilities(train, test, choice_path)
    probabilities.update(petros_probabilities(train, test))

    return {folder: write_and_evaluate(folder, test, probabilities[folder], results_dir) for folder in MODELS}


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
    print(f"train rows: {len(train)}   test rows: {len(test)}   torch threads: {TORCH_THREADS}")
    print(f"main models: {MAIN_MODEL} (Vasilis), {PETROS_MAIN} (Petros)")
    print(f"references: {REFERENCES + PETROS_REFERENCES}")
    metrics = run(train, test, RESULTS_DIR)
    print("\n== summary (official test set)")
    print(pd.DataFrame(metrics).T[["roc_auc", "pr_auc", "log_loss"]].to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
