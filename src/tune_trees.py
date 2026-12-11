"""Light tuning of the random forest and XGBoost on A+B, and the choice of the final model (the last model PR).

Everything here was fixed in NOTES.md BEFORE it was run (entry "Fixed BEFORE the tuning was run", 2026-12-11):
  - features: A+B only (10 columns, run_trees.FEATURE_GROUPS)
  - selection only with the SITE-GROUPED CV of src/grouped_cv.py (the same 5 folds), criterion = mean ROC-AUC
  - random search, seed 42 (sklearn ParameterSampler): N_XGB configs from XGB_SPACE, N_RF from RF_SPACE;
    a tie goes to the config drawn first; no early stopping
  - the best config of each model: fit once on all TRAIN rows, one report on validation with the shared evaluator
  - the rule for the final model (choose_final): the largest site-grouped CV ROC-AUC among logreg_AB, rf_AB
    (default), rf_AB_tuned and xgb_AB_tuned; if it beats logreg_AB by less than MARGIN, logreg_AB is kept.
The validation table is never used to choose anything: only the 2 tuned models are fitted and reported on it.

Run from the repository root (needs the saved results of `run_trees --model logreg_ab / rf_ab` and of
`grouped_cv`, whose site-grouped scores it checks):
    python -m src.tune_trees
Writes into results/tuning/:
    search_xgb.csv, search_rf.csv   every config drawn: its settings, CV ROC-AUC and PR-AUC (mean, sd)
    cv_scores.csv                   the 4 candidates, site-grouped CV, one row per fold
    final_table.csv                 the table of the PR: CV mean and sd, paired difference to logreg_AB, validation
    choice.json                     the best settings of each tuned model and the model chosen by the rule
and results/rf_AB_tuned/, results/xgb_AB_tuned/: validation_predictions.csv, validation_answers.csv,
validation_metrics.json (the same files as every other model).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler
from xgboost import XGBClassifier

from src import data, evaluate, grouped_cv, leakage_check, run_trees

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_NAME = "tuning"
SEED = data.SEED
GROUPS = "AB"
SCHEME = "site"

N_XGB = 20
N_RF = 10
XGB_SPACE = {
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
    "max_depth": [2, 3, 4, 5, 6, 8],
    "n_estimators": [100, 200, 300, 500, 800],
    "min_child_weight": [1, 3, 5, 10, 20],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.9, 1.0],
}
RF_SPACE = {
    "max_depth": [None, 4, 6, 8, 12, 16],
    "min_samples_leaf": [1, 5, 10, 20, 50, 100],
    "max_features": ["sqrt", 0.5, 0.8, 1.0],
}

REFERENCE = "logreg_AB"
MARGIN = 0.005
# results folder -> run_trees model name, for the two candidates that are not tuned here
UNTUNED = {"logreg_AB": "logreg_ab", "rf_AB": "rf_ab"}
CANDIDATES = ["logreg_AB", "rf_AB", "rf_AB_tuned", "xgb_AB_tuned"]

SEARCH_METRICS = ["roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd"]
FINAL_COLUMNS = [
    "model",
    "cv_roc_auc_mean", "cv_roc_auc_sd", "cv_pr_auc_mean", "cv_pr_auc_sd",
    "roc_diff_vs_logreg", "roc_diff_sd", "roc_folds_better",
    "pr_diff_vs_logreg", "pr_diff_sd", "pr_folds_better",
    "val_roc_auc", "val_pr_auc", "val_log_loss",
]


# ---------- the two tuned models (same fit / predict as the models of run_trees) ----------

class TunedForest:
    """Random forest with 500 trees and seed 42 (as run_trees.Forest) and the given settings.

    One thread, as run_trees.Forest: with several threads the trees are added up in a different order and the
    probabilities change in the 16th decimal from run to run.
    """

    def __init__(self, **params):
        self.model = RandomForestClassifier(n_estimators=run_trees.N_TREES, random_state=SEED, **params)

    def fit(self, x, labels):
        self.model.fit(x, labels)
        return self

    def predict(self, x):
        return self.model.predict_proba(x)[:, 1]


class Boosted:
    """XGBoost (hist trees, seed 42) with the given settings; everything else is the xgboost default."""

    def __init__(self, **params):
        self.model = XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=-1, **params)

    def fit(self, x, labels):
        self.model.fit(x, labels)
        return self

    def predict(self, x):
        return self.model.predict_proba(x)[:, 1]


def maker(model_class, params):
    """A class-like callable with no arguments, as run_trees.cross_validate wants it."""
    return lambda: model_class(**params)


# ---------- the search ----------

def sample_configs(space, n, seed=SEED):
    """The n configs of the random search, in the order they are drawn (the same every time for the same seed)."""
    return list(ParameterSampler(space, n_iter=n, random_state=seed))


def search(model_class, configs, x, labels, splits):
    """CV of every config in the given folds. One row per config: config number, its settings, the CV metrics."""
    rows = []
    for number, params in enumerate(configs, start=1):
        cv = run_trees.cross_validate(maker(model_class, params), x, labels, splits)
        rows.append({"config": number, **params,
                     "roc_auc_mean": float(cv["roc_auc"].mean()), "roc_auc_sd": float(cv["roc_auc"].std()),
                     "pr_auc_mean": float(cv["pr_auc"].mean()), "pr_auc_sd": float(cv["pr_auc"].std())})
    return pd.DataFrame(rows)


def best_config(search_table, configs):
    """The settings (from `configs`, the list given to `search`) of the config with the largest mean CV ROC-AUC.
    A tie goes to the config drawn first (idxmax returns the first of equal maxima)."""
    number = int(search_table.loc[search_table["roc_auc_mean"].idxmax(), "config"])
    return configs[number - 1]


# ---------- the final table and the rule ----------

def final_table(cv_scores, validation_metrics, reference=REFERENCE, models=CANDIDATES):
    """One row per model: site-grouped CV (mean, sd), the paired difference to `reference`, the validation metrics."""
    ref = cv_scores[cv_scores["model"] == reference].sort_values("fold")
    rows = []
    for model in models:
        part = cv_scores[cv_scores["model"] == model].sort_values("fold")
        if part["fold"].tolist() != ref["fold"].tolist():
            raise ValueError(f"{model} and {reference} are not on the same folds")
        roc = leakage_check.paired_difference(part["roc_auc"], ref["roc_auc"])
        pr = leakage_check.paired_difference(part["pr_auc"], ref["pr_auc"])
        metrics = validation_metrics[model]
        rows.append({
            "model": model,
            "cv_roc_auc_mean": float(part["roc_auc"].mean()), "cv_roc_auc_sd": float(part["roc_auc"].std()),
            "cv_pr_auc_mean": float(part["pr_auc"].mean()), "cv_pr_auc_sd": float(part["pr_auc"].std()),
            "roc_diff_vs_logreg": roc["mean_difference"], "roc_diff_sd": roc["sd_difference"],
            "roc_folds_better": roc["folds_first_better"],
            "pr_diff_vs_logreg": pr["mean_difference"], "pr_diff_sd": pr["sd_difference"],
            "pr_folds_better": pr["folds_first_better"],
            "val_roc_auc": metrics["roc_auc"], "val_pr_auc": metrics["pr_auc"], "val_log_loss": metrics["log_loss"],
        })
    return pd.DataFrame(rows, columns=FINAL_COLUMNS)


def choose_final(table, reference=REFERENCE, margin=MARGIN):
    """The pre-registered rule: the model with the largest site-grouped CV ROC-AUC (a tie goes to the first row);
    if it beats `reference` by less than `margin`, `reference` is kept. Returns (chosen model, best model, difference).
    """
    best = table.loc[table["cv_roc_auc_mean"].idxmax()]
    reference_score = float(table.loc[table["model"] == reference, "cv_roc_auc_mean"].iloc[0])
    difference = float(best["cv_roc_auc_mean"]) - reference_score
    chosen = best["model"] if difference >= margin else reference
    return chosen, best["model"], difference


# ---------- running ----------

def write_validation(folder, validation, probabilities, results_dir):
    """The usual three validation files of a model; the metrics come from the shared evaluator."""
    out_dir = Path(results_dir) / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = out_dir / "validation_predictions.csv"
    answers = out_dir / "validation_answers.csv"
    pd.DataFrame({"sample_id": validation["sample_id"], "probability": probabilities}).to_csv(predictions, index=False)
    data.write_validation_answers(validation, answers)
    return evaluate_saved(folder, results_dir, write=True)


def evaluate_saved(folder, results_dir, write=False):
    """Run the shared evaluator on results/<folder>/validation_*.csv; with `write`, save the metrics JSON like the CLI."""
    out_dir = Path(results_dir) / folder
    predictions = out_dir / "validation_predictions.csv"
    result = evaluate.evaluate(predictions, out_dir / "validation_answers.csv")
    if write:
        evaluate.default_out_path(predictions).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result["metrics"]


def run(train, validation, results_dir=RESULTS_DIR, n_xgb=N_XGB, n_rf=N_RF):
    """The whole PR: search, refit the two best configs, the final table and the choice. Returns the tables."""
    train = train.reset_index(drop=True)
    labels = train["label"]
    x = run_trees.feature_table(train, GROUPS)
    splits = grouped_cv.make_splits(SCHEME, train)

    # 1. the search (train only, site-grouped folds)
    configs = {"xgb": sample_configs(XGB_SPACE, n_xgb), "rf": sample_configs(RF_SPACE, n_rf)}
    searches = {"xgb": search(Boosted, configs["xgb"], x, labels, splits),
                "rf": search(TunedForest, configs["rf"], x, labels, splits)}
    best = {"xgb_AB_tuned": (Boosted, best_config(searches["xgb"], configs["xgb"])),
            "rf_AB_tuned": (TunedForest, best_config(searches["rf"], configs["rf"]))}

    # 2. the 4 candidates in the same folds
    parts = []
    for folder, name in UNTUNED.items():
        cv = run_trees.cross_validate(run_trees.MODELS[name][1], x, labels, splits)
        cv["model"] = folder
        parts.append(cv)
    for folder, (model_class, params) in best.items():
        cv = run_trees.cross_validate(maker(model_class, params), x, labels, splits)
        cv["model"] = folder
        parts.append(cv)
    cv_scores = pd.concat(parts, ignore_index=True)[["model", "fold", "roc_auc", "pr_auc"]]

    # 3. validation: the two tuned models are fitted once on all train rows; the other two are saved already
    validation_x = run_trees.feature_table(validation, GROUPS)
    validation_metrics = {folder: evaluate_saved(folder, results_dir) for folder in UNTUNED}
    for folder, (model_class, params) in best.items():
        model = model_class(**params).fit(x, labels)
        validation_metrics[folder] = write_validation(folder, validation, model.predict(validation_x), results_dir)

    table = final_table(cv_scores, validation_metrics)
    chosen, top, difference = choose_final(table)
    choice = {"rule": f"largest site-grouped CV ROC-AUC; if it beats {REFERENCE} by less than {MARGIN}, keep {REFERENCE}",
              "best_by_cv": top, "difference_to_reference": difference, "final_model": chosen,
              "best_params": {folder: params for folder, (_class, params) in best.items()}}

    out_dir = Path(results_dir) / OUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    searches["xgb"].to_csv(out_dir / "search_xgb.csv", index=False)
    searches["rf"].to_csv(out_dir / "search_rf.csv", index=False)
    cv_scores.to_csv(out_dir / "cv_scores.csv", index=False)
    table.to_csv(out_dir / "final_table.csv", index=False)
    (out_dir / "choice.json").write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
    return {"searches": searches, "cv_scores": cv_scores, "final_table": table, "choice": choice}


def compare_with_grouped_cv(cv_scores, results_dir=RESULTS_DIR):
    """Do logreg_AB and rf_AB give exactly the site-grouped scores of results/grouped_cv/? Return the problems."""
    saved = pd.read_csv(Path(results_dir) / "grouped_cv" / "cv_scores.csv")
    problems = []
    for model in UNTUNED:
        old = saved[(saved["model"] == model) & (saved["scheme"] == SCHEME)].sort_values("fold")
        new = cv_scores[cv_scores["model"] == model].sort_values("fold")
        if len(old) != len(new) or not (np.allclose(old["roc_auc"], new["roc_auc"], rtol=0, atol=1e-9)
                                        and np.allclose(old["pr_auc"], new["pr_auc"], rtol=0, atol=1e-9)):
            problems.append(f"{model}: the site-grouped CV is not the same as results/grouped_cv/cv_scores.csv")
    return problems


def format_final_table(table):
    lines = [f"{'model':14s} {'CV ROC-AUC':>17s} {'CV PR-AUC':>17s} {'dROC vs logreg':>22s} {'dPR vs logreg':>22s}"
             f" {'val ROC':>8s} {'val PR':>8s} {'val LL':>8s}"]
    for _, row in table.iterrows():
        lines.append(
            f"{row['model']:14s} {row['cv_roc_auc_mean']:.4f} +- {row['cv_roc_auc_sd']:.4f} "
            f"{row['cv_pr_auc_mean']:.4f} +- {row['cv_pr_auc_sd']:.4f} "
            f"{row['roc_diff_vs_logreg']:+.4f} +- {row['roc_diff_sd']:.4f} ({row['roc_folds_better']}/5) "
            f"{row['pr_diff_vs_logreg']:+.4f} +- {row['pr_diff_sd']:.4f} ({row['pr_folds_better']}/5) "
            f"{row['val_roc_auc']:8.4f} {row['val_pr_auc']:8.4f} {row['val_log_loss']:8.4f}")
    return "\n".join(lines)


def main():
    start = time.perf_counter()
    train, validation = data.get_split()
    tables = run(train, validation, RESULTS_DIR)
    seconds = time.perf_counter() - start
    pd.set_option("display.width", 200)
    for name in ("xgb", "rf"):
        print(f"== search {name} (site-grouped CV, train only), best first")
        print(tables["searches"][name].sort_values("roc_auc_mean", ascending=False, kind="stable")
              .to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print()
    print("== final table (CV: site-grouped, train only; d = paired difference to logreg_AB, sd, folds better; "
          "val = one report on validation)")
    print(format_final_table(tables["final_table"]))
    choice = tables["choice"]
    print(f"\nbest params: {choice['best_params']}")
    print(f"best by CV: {choice['best_by_cv']} ({choice['difference_to_reference']:+.4f} vs {REFERENCE})"
          f" -> FINAL MODEL: {choice['final_model']}")
    problems = compare_with_grouped_cv(tables["cv_scores"], RESULTS_DIR)
    print("\n" + ("\n".join(problems) if problems else
                  "check: logreg_AB and rf_AB give exactly the site-grouped scores of results/grouped_cv/"))
    print(f"time: {seconds:.0f} s\nSaved in: {RESULTS_DIR / OUT_NAME}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
