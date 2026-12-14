"""SHAP variable ranking of the baseline model and its overlap with the FCM ranking.

Usage (from the project root):
    python run_shap_selection.py           # full run (sample sizes in config.py)
    python run_shap_selection.py --quick   # tiny samples to check the pipeline (nothing is saved)

Requires the outputs of run_baseline.py (model and preprocessor) and of
run_fcm_selection.py (FCM variable ranking).

Steps:
    1. Compute mean |SHAP| per variable on a random training-period sample
       (exact TreeSHAP, LightGBM pred_contrib). The validation and test
       periods are not used.
    2. Stability: repeat on independent training samples and report the
       Jaccard similarity of the top-k sets, as for FCM.
    3. Overlap with the FCM ranking (research question AS2 of the report): top-k Jaccard
       similarity against its random expectation, and Spearman correlation of
       the full rankings.
    4. Sensitivity analysis: the SHAP ranking computed on fraudulent training
       transactions only (all of them). The main ranking averages over all
       transactions, about 97% of which are legitimate; this one shows which
       variables drive the scores of the fraud cases. It is compared with the
       main SHAP ranking and with the FCM ranking. It is not used for selection.

Run order: run_baseline.py and run_fcm_selection.py must have been run with the
current candidate variables (the script stops if the FCM ranking does not
cover them).

Outputs: outputs/tables/shap_*.csv, outputs/tables/ranking_overlap_fcm_shap.csv,
         outputs/figures/20-21_*.png
"""

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from src import plots, shap_selection
from src.data import load_dataset
from src.preprocessing import Preprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="tiny samples; results are not saved")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    if args.quick:
        sample_size, n_stability, stability_size = 500, 2, 300
    else:
        sample_size = config.SHAP_SAMPLE_SIZE
        n_stability, stability_size = config.SHAP_N_STABILITY_SAMPLES, config.SHAP_STABILITY_SAMPLE_SIZE

    print("Loading the baseline model and refitting its preprocessor on the training period ...")
    booster = lgb.Booster(model_file=str(config.MODEL_DIR / "baseline_lightgbm.txt"))
    df = load_dataset()
    train = df[df["period"] == "train"]
    # The preprocessor is refitted instead of unpickled: fitting is deterministic
    # and takes seconds, and a pickle written by another pandas version may not
    # load. The check below confirms it reproduces the model's inputs.
    preprocessor = Preprocessor().fit(train)
    if preprocessor.features != booster.feature_name():
        raise RuntimeError("The refitted preprocessor does not match the baseline model's input variables.")
    X_train = preprocessor.transform(train)
    fraud_rows = np.flatnonzero(train[config.TARGET_COLUMN].to_numpy() == 1)
    del df, train

    fcm = pd.read_csv(config.TABLE_DIR / "fcm_variable_ranking.csv").set_index("variable")["weight"]
    missing_in_fcm = set(preprocessor.features) - set(fcm.index)
    if missing_in_fcm:
        raise RuntimeError(f"The FCM ranking does not cover {len(missing_in_fcm)} candidate variables "
                           f"(e.g. {sorted(missing_in_fcm)[:5]}); run run_fcm_selection.py first.")

    print(f"SHAP ranking on {sample_size:,} training transactions ...")
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = rng.choice(len(X_train), size=sample_size, replace=False)
    t0 = time.perf_counter()
    shap_rank = shap_selection.shap_importance(booster, X_train.iloc[rows])
    shap_seconds = time.perf_counter() - t0
    print(f"  done in {shap_seconds / 60:.1f} min")

    print(f"SHAP stability over {n_stability} samples of {stability_size:,} ...")
    stability = shap_selection.shap_sample_stability(booster, X_train, n_stability, stability_size,
                                                     config.FCM_STABILITY_K, seed=config.RANDOM_SEED)
    print(stability.to_string(index=False, float_format="{:.3f}".format))

    print("Overlap with the FCM ranking ...")
    overlap, rho = shap_selection.ranking_overlap(fcm, shap_rank, config.OVERLAP_K)
    print(overlap[overlap["k"].isin(config.FCM_STABILITY_K)].to_string(index=False, float_format="{:.3f}".format))
    print(f"Spearman correlation of the full rankings: {rho:.3f}")

    if args.quick:
        fraud_rows = fraud_rows[:300]
    print(f"Sensitivity: SHAP ranking on the {len(fraud_rows):,} fraudulent training transactions ...")
    shap_fraud = shap_selection.shap_importance(booster, X_train.iloc[fraud_rows])
    fraud_vs_all, rho_fraud_all = shap_selection.ranking_overlap(shap_rank, shap_fraud, config.OVERLAP_K)
    fraud_vs_fcm, rho_fraud_fcm = shap_selection.ranking_overlap(fcm, shap_fraud, config.OVERLAP_K)
    sensitivity = pd.concat([fraud_vs_all.assign(comparison="fraud-only SHAP vs SHAP"),
                             fraud_vs_fcm.assign(comparison="fraud-only SHAP vs FCM")], ignore_index=True)
    print(sensitivity[sensitivity["k"].isin(config.FCM_STABILITY_K)]
          .to_string(index=False, float_format="{:.3f}".format))
    print(f"Spearman: fraud-only SHAP vs SHAP {rho_fraud_all:.3f}; vs FCM {rho_fraud_fcm:.3f}")

    ranking = shap_rank.rename("shap_share").rename_axis("variable").reset_index()
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking["fcm_rank"] = ranking["variable"].map(fcm.rank(ascending=False, method="first").astype(int))
    ranking["fraud_only_rank"] = ranking["variable"].map(shap_fraud.rank(ascending=False, method="first").astype(int))
    fraud_ranking = shap_fraud.rename("shap_share").rename_axis("variable").reset_index()
    fraud_ranking["rank"] = np.arange(1, len(fraud_ranking) + 1)
    print(ranking.head(20).to_string(index=False, float_format="{:.4f}".format))

    if args.quick:
        print(f"Quick run: results are not saved. Done in {(time.perf_counter() - start) / 60:.1f} min.")
        return

    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(config.TABLE_DIR / "shap_variable_ranking.csv", index=False)
    stability.to_csv(config.TABLE_DIR / "shap_stability.csv", index=False)
    overlap.to_csv(config.TABLE_DIR / "ranking_overlap_fcm_shap.csv", index=False)
    fraud_ranking.to_csv(config.TABLE_DIR / "shap_variable_ranking_fraud_only.csv", index=False)
    sensitivity.to_csv(config.TABLE_DIR / "shap_fraud_only_overlap.csv", index=False)
    pd.DataFrame([("SHAP sample size", sample_size), ("SHAP computation time (s)", round(shap_seconds, 1)),
                  ("Spearman correlation FCM vs SHAP (all candidate variables)", round(rho, 4)),
                  ("Fraud-only SHAP: fraudulent training transactions", len(fraud_rows)),
                  ("Spearman correlation fraud-only SHAP vs SHAP", round(rho_fraud_all, 4)),
                  ("Spearman correlation fraud-only SHAP vs FCM", round(rho_fraud_fcm, 4))],
                 columns=["item", "value"]).to_csv(config.TABLE_DIR / "shap_summary.csv", index=False)

    plots.apply_style()
    plots.top_feature_importance(ranking.rename(columns={"shap_share": "gain_share"}),
                                 "SHAP: 20 most important variables (baseline, training period)",
                                 "20_shap_top_variables", xlabel="Share of mean |SHAP|")
    plots.overlap_curve(overlap, rho, "21_fcm_shap_overlap")
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
