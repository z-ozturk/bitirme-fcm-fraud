"""Train and evaluate the baseline model (LightGBM on all candidate variables).

The candidate variables and their encoding follow config.py (no variable
filter, native categoricals, hour of day), as chosen by run_lgbm_variants.py.

Usage (from the project root):
    python run_baseline.py                # full tuning budget from config.py
    python run_baseline.py --trials 2     # quick check of the pipeline (nothing is saved)

Steps:
    1. Fit the preprocessor on the training period (candidate variables and
       categorical encodings).
    2. Tune LightGBM by random search; early stopping and model selection use
       validation-period average precision.
    3. Report validation metrics for the best model. The test period is not
       evaluated unless config.EVALUATE_TEST is True.

The parameters of the original baseline are kept as
outputs/models/original_baseline_best_params.json (run_lgbm_variants.py uses
them), so they are not lost when this script saves the new ones.

Outputs are written to outputs/tables, outputs/figures, outputs/models and
outputs/predictions with the prefix "baseline". A run with a different number
of trials than config.N_TUNING_TRIALS is treated as a check: its results are
printed but not saved, so the official outputs are never overwritten.
"""

import argparse
import json
import pickle
import time

import pandas as pd

import config
from src import modeling, plots
from src.data import load_dataset
from src.preprocessing import Preprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=config.N_TUNING_TRIALS,
                        help="number of random-search trials (default: %(default)s)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    for directory in (config.TABLE_DIR, config.MODEL_DIR, config.PREDICTION_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    df = load_dataset()
    train = df[df["period"] == "train"]
    valid = df[df["period"] == "validation"]
    y_train, y_valid = train[config.TARGET_COLUMN], valid[config.TARGET_COLUMN]

    print("Fitting the preprocessor on the training period ...")
    preprocessor = Preprocessor().fit(train)
    X_train, X_valid = preprocessor.transform(train), preprocessor.transform(valid)
    print(preprocessor.summary().to_string(index=False))

    print(f"Tuning LightGBM ({args.trials} trials) ...")
    model, trials = modeling.tune_lightgbm(X_train, y_train, X_valid, y_valid, n_trials=args.trials)
    best = trials.loc[trials["valid_average_precision"].idxmax()]

    valid_scores = model.predict_proba(X_valid)[:, 1]
    metrics = [{"model": "Baseline", "n_variables": X_train.shape[1],
                **modeling.evaluate(y_valid.to_numpy(), valid_scores)}]

    best_params = {key: best[key] for key in
                   ["learning_rate", "num_leaves", "min_child_samples", "colsample_bytree", "subsample", "reg_lambda"]}
    best_params["num_leaves"] = int(best_params["num_leaves"])
    best_params["min_child_samples"] = int(best_params["min_child_samples"])

    metrics = pd.DataFrame(metrics)
    metrics.insert(1, "period", "validation")
    print(metrics.drop(columns="period").to_string(index=False, float_format="{:.4f}".format))

    if args.trials != config.N_TUNING_TRIALS:
        print(f"Check run with {args.trials} trial(s): results are not saved. "
              f"Run without --trials for the official {config.N_TUNING_TRIALS}-trial outputs.")
        return

    print("Saving outputs ...")
    original = config.MODEL_DIR / "original_baseline_best_params.json"
    current = config.MODEL_DIR / "baseline_best_params.json"
    if current.exists() and not original.exists():
        original.write_text(current.read_text())
    preprocessor.summary().to_csv(config.TABLE_DIR / "baseline_preprocessing_summary.csv", index=False)
    preprocessor.inventory.to_csv(config.TABLE_DIR / "baseline_variable_selection.csv", index=False)
    trials.to_csv(config.TABLE_DIR / "baseline_tuning_trials.csv", index=False)
    metrics.to_csv(config.TABLE_DIR / "baseline_validation_metrics.csv", index=False)

    importance = modeling.feature_importance(model)
    importance.to_csv(config.TABLE_DIR / "baseline_feature_importance.csv", index=False)

    # Save everything needed by later stages (SHAP selection, bootstrap comparison).
    model.booster_.save_model(str(config.MODEL_DIR / "baseline_lightgbm.txt"))
    (config.MODEL_DIR / "baseline_best_params.json").write_text(
        json.dumps({**best_params, "best_iteration": int(best["best_iteration"])}, indent=2))
    with open(config.MODEL_DIR / "baseline_preprocessor.pkl", "wb") as handle:
        pickle.dump(preprocessor, handle)
    pd.DataFrame({
        config.ID_COLUMN: valid[config.ID_COLUMN].to_numpy(),
        "day": valid["day"].to_numpy(),
        config.TARGET_COLUMN: y_valid.to_numpy(),
        "score": valid_scores,
    }).to_parquet(config.PREDICTION_DIR / "baseline_validation.parquet", index=False)

    if config.EVALUATE_TEST:
        print("Note: the test period is evaluated only by run_test_evaluation.py, not here.")

    print("Drawing figures ...")
    plots.apply_style()
    plots.precision_recall_curve_plot(y_valid.to_numpy(), valid_scores,
                                      "Baseline precision-recall curve (validation period)", "12_baseline_pr_curve")
    plots.top_feature_importance(importance, "Baseline: 20 most important variables (gain)",
                                 "13_baseline_feature_importance")
    plots.table_image(format_metrics(metrics), "Baseline validation metrics", "14_table_baseline_validation_metrics",
                      note="Validation period (days 102-141); test period not evaluated")

    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


def format_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Readable metrics table for the report."""
    table = pd.DataFrame({"Model": metrics["model"], "Variables": metrics["n_variables"]})
    table["Average precision"] = metrics["average_precision"].map("{:.3f}".format)
    table["ROC-AUC"] = metrics["roc_auc"].map("{:.3f}".format)
    for rate in config.REVIEW_RATES:
        label = f"{rate:.0%}"
        table[f"Precision@{label}"] = metrics[f"precision_at_{label}"].map("{:.3f}".format)
        table[f"Recall@{label}"] = metrics[f"recall_at_{label}"].map("{:.3f}".format)
    return table


if __name__ == "__main__":
    main()
