"""Tune and validate the compared models with the same budget as the baseline.

Usage (from the project root, after run_select_k.py):
    python run_models.py                              # all models below
    python run_models.py --models shap fcm            # some of them
    python run_models.py --models fcm --trials 2      # quick check (nothing is saved)

Models (src/model_inputs.py describes the inputs; the baseline is trained by
run_baseline.py and only added to the comparison table here):
    shap            SHAP top-k
    fcm             global FCM top-k
    fcm_family      product-family FCM top-k (additional FCM variant)
    fcm_membership  global FCM top-k + FCM memberships
    all_membership  all candidate variables + FCM memberships

Each model is tuned by the same random search as the baseline (same seed,
hence the same candidate settings, config.N_TUNING_TRIALS trials), with early
stopping and model selection on validation average precision. Only validation
metrics are reported; the test period is evaluated once, for all models
together, by the final comparison script.

Outputs (per model NAME): outputs/models/NAME_lightgbm.txt, NAME_best_params.json,
outputs/tables/NAME_tuning_trials.csv, NAME_feature_importance.csv,
outputs/predictions/NAME_validation.parquet; for all models together
outputs/tables/model_validation_metrics.csv and
outputs/figures/26_table_model_validation_metrics.png.
"""

import argparse
import json
import pickle
import time

import pandas as pd

import config
from src import model_inputs, modeling, plots
from src.data import load_dataset
from src.preprocessing import Preprocessor

MODELS = {
    "shap": "SHAP top-k",
    "fcm": "FCM top-k",
    "fcm_family": "FCM (product families) top-k",
    "fcm_membership": "FCM top-k + memberships",
    "all_membership": "All variables + memberships",
}
PARAM_KEYS = ["learning_rate", "num_leaves", "min_child_samples", "colsample_bytree", "subsample", "reg_lambda"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--trials", type=int, default=config.N_TUNING_TRIALS,
                        help="number of random-search trials (default: %(default)s)")
    return parser.parse_args()


def model_columns(name: str, choices: dict, rankings: dict, all_variables: list[str], membership: list[str]) -> list[str]:
    if name == "shap":
        return rankings["shap"][:choices["k_shap"]]
    if name == "fcm":
        return rankings["fcm"][:choices["k_fcm"]]
    if name == "fcm_family":
        return rankings["fcm_family"][:choices["k_fcm_family"]]
    if name == "fcm_membership":
        return rankings["fcm"][:choices["k_fcm"]] + membership
    if name == "all_membership":
        return all_variables + membership
    raise ValueError(name)


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    check = args.trials != config.N_TUNING_TRIALS
    choices = model_inputs.load_choices()
    rankings = model_inputs.load_rankings()
    print("Choices:", {key: value for key, value in choices.items() if key.startswith(("k_", "membership_c"))})

    print("Loading data ...")
    df = load_dataset()
    train, valid = df[df["period"] == "train"], df[df["period"] == "validation"]
    del df
    preprocessor = Preprocessor().fit(train)
    X_train, X_valid = preprocessor.transform(train), preprocessor.transform(valid)
    y_train, y_valid = train[config.TARGET_COLUMN], valid[config.TARGET_COLUMN]

    membership = []
    if {"fcm_membership", "all_membership"} & set(args.models):
        c = choices["membership_c"]
        with open(model_inputs.membership_model_path(c), "rb") as handle:
            fcm = pickle.load(handle)
        fcm_pre = model_inputs.load_fcm_preprocessor()
        M_train = model_inputs.memberships(fcm, fcm_pre.transform(train), X_train.index)
        M_valid = model_inputs.memberships(fcm, fcm_pre.transform(valid), X_valid.index)
        X_train, X_valid = pd.concat([X_train, M_train], axis=1), pd.concat([X_valid, M_valid], axis=1)
        membership = list(M_train.columns)
        print(f"FCM memberships added (c={c}): {membership}")

    metrics = []
    for name in args.models:
        columns = model_columns(name, choices, rankings, preprocessor.features, membership)
        print(f"\n{MODELS[name]}: {len(columns)} input columns; tuning ({args.trials} trials) ...")
        model, trials = modeling.tune_lightgbm(X_train[columns], y_train, X_valid[columns], y_valid,
                                               n_trials=args.trials)
        best = trials.loc[trials["valid_average_precision"].idxmax()]
        scores = model.predict_proba(X_valid[columns])[:, 1]
        row = {"model": MODELS[name], "key": name, "n_variables": len(columns),
               **modeling.evaluate(y_valid.to_numpy(), scores)}
        metrics.append(row)
        print(f"  best trial {int(best['trial'])}: AP={row['average_precision']:.4f}")
        if check:
            continue
        params = {key: best[key] for key in PARAM_KEYS}
        params["num_leaves"], params["min_child_samples"] = int(params["num_leaves"]), int(params["min_child_samples"])
        model.booster_.save_model(str(config.MODEL_DIR / f"{name}_lightgbm.txt"))
        (config.MODEL_DIR / f"{name}_best_params.json").write_text(
            json.dumps({**params, "best_iteration": int(best["best_iteration"]), "columns": columns}, indent=2))
        trials.to_csv(config.TABLE_DIR / f"{name}_tuning_trials.csv", index=False)
        modeling.feature_importance(model).to_csv(config.TABLE_DIR / f"{name}_feature_importance.csv", index=False)
        pd.DataFrame({config.ID_COLUMN: valid[config.ID_COLUMN].to_numpy(), "day": valid["day"].to_numpy(),
                      "ProductCD": valid["ProductCD"].astype(str).to_numpy(),
                      config.TARGET_COLUMN: y_valid.to_numpy(), "score": scores}).to_parquet(
            config.PREDICTION_DIR / f"{name}_validation.parquet", index=False)

    metrics = pd.DataFrame(metrics)
    print()
    print(metrics.drop(columns="key").to_string(index=False, float_format="{:.4f}".format))
    if check:
        print(f"Check run with {args.trials} trial(s): results are not saved.")
        return

    # Combined table: baseline plus every model tuned so far (rows of re-run models are replaced).
    path = config.TABLE_DIR / "model_validation_metrics.csv"
    baseline = pd.read_csv(config.TABLE_DIR / "baseline_validation_metrics.csv").drop(columns="period")
    baseline = baseline[baseline["model"] == "Baseline"].assign(key="baseline")
    previous = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=metrics.columns)
    previous = previous[~previous["key"].isin(list(metrics["key"]) + ["baseline"])]
    table = pd.concat([baseline, previous, metrics], ignore_index=True)
    order = ["baseline", *MODELS]
    table = table.sort_values("key", key=lambda s: s.map(order.index)).reset_index(drop=True)
    table.to_csv(path, index=False)

    plots.apply_style()
    shown = pd.DataFrame({"Model": table["model"], "Inputs": table["n_variables"].astype(int)})
    shown["Average precision"] = table["average_precision"].map("{:.3f}".format)
    shown["ROC-AUC"] = table["roc_auc"].map("{:.3f}".format)
    for rate in config.REVIEW_RATES:
        label = f"{rate:.0%}"
        shown[f"Precision@{label}"] = table[f"precision_at_{label}"].map("{:.3f}".format)
        shown[f"Recall@{label}"] = table[f"recall_at_{label}"].map("{:.3f}".format)
    plots.table_image(shown, "Validation metrics of the compared models", "26_table_model_validation_metrics",
                      note=f"Validation period (days 102-141); each model tuned with {config.N_TUNING_TRIALS} "
                           "trials; test period not evaluated")
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
