"""Control experiment: random variable rankings scored like the FCM and SHAP rankings.

Usage (from the project root, after run_select_k.py):
    python run_random_selection.py           # config.RANDOM_SELECTION_DRAWS random rankings, every k in config.K_GRID
    python run_random_selection.py --quick   # one draw, two k values, few trees (nothing is saved)

Question: do the variables chosen by the global FCM ranking predict fraud
better or worse than the same number of variables chosen at random?

Protocol (identical to the k selection in run_select_k.py):
    - candidate pool: the variables of the global FCM ranking (FCM input), so
      that a random draw and the FCM ranking choose from the same variables;
    - each draw is one random permutation of the pool, read as a ranking, so
      that the top-k sets of one draw are nested like those of a real ranking;
    - each top-k set is trained once with the tuned baseline parameters and
      early stopping on validation average precision.
The test period is not used and the test lock in config.py is not touched.
This experiment was added after the test evaluation, as a control asked for
in review; it does not change any choice made earlier.

Outputs: outputs/tables/random_selection.csv (one row per draw and k),
         outputs/tables/random_selection_summary.csv (per k, with the rankings),
         outputs/figures/26_random_control.png
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

import config
from src import model_inputs, modeling, plots
from src.data import load_dataset
from src.preprocessing import Preprocessor

RANKING_LABELS = {"shap": "SHAP", "fcm": "FCM (global)", "fcm_family": "FCM (product families)"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="one draw, two k values, few trees; nothing is saved")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    k_grid = [10, 20] if args.quick else config.K_GRID
    n_draws = 1 if args.quick else config.RANDOM_SELECTION_DRAWS
    params = json.loads((config.MODEL_DIR / "baseline_best_params.json").read_text())
    params.pop("best_iteration", None)
    if args.quick:
        modeling.FIXED_PARAMS["n_estimators"] = 50
        params["learning_rate"] = 0.3
    baseline_ap = float(pd.read_csv(config.TABLE_DIR / "baseline_validation_metrics.csv")
                        .query("model == 'Baseline'")["average_precision"].iloc[0])

    print("Loading data ...")
    df = load_dataset()
    train, valid = df[df["period"] == "train"], df[df["period"] == "validation"]
    del df
    preprocessor = Preprocessor().fit(train)
    X_train, X_valid = preprocessor.transform(train), preprocessor.transform(valid)
    y_train, y_valid = train[config.TARGET_COLUMN], valid[config.TARGET_COLUMN]
    pool = model_inputs.load_rankings()["fcm"]
    print(f"Candidate pool: {len(pool)} variables (the global FCM ranking); {n_draws} draws, k in {k_grid}")

    rows = []
    for draw in range(n_draws):
        ranking = list(np.random.default_rng([config.RANDOM_SEED, draw]).permutation(pool))
        for k in k_grid:
            t0 = time.perf_counter()
            model = modeling.fit_lightgbm(params, X_train[ranking[:k]], y_train, X_valid[ranking[:k]], y_valid)
            metrics = modeling.evaluate(y_valid.to_numpy(), model.predict_proba(X_valid[ranking[:k]])[:, 1])
            rows.append({"draw": draw, "k": k, **metrics, "best_iteration": model.best_iteration_,
                         "fit_seconds": time.perf_counter() - t0})
            print(f"  draw {draw}  k={k:3d}  AP={metrics['average_precision']:.4f}  "
                  f"rounds={model.best_iteration_:4d}  {rows[-1]['fit_seconds']:5.0f} s")
    table = pd.DataFrame(rows)

    summary = (table.groupby("k")["average_precision"]
               .agg(ap_mean="mean", ap_sd="std", ap_min="min", ap_max="max").reset_index())
    k_selection = pd.read_csv(config.TABLE_DIR / "k_selection.csv")
    for name in RANKING_LABELS:
        part = k_selection[k_selection["ranking"] == name].set_index("k")["average_precision"]
        summary[f"ap_{name}"] = summary["k"].map(part)
    summary["fcm_minus_random_mean"] = summary["ap_fcm"] - summary["ap_mean"]
    summary["fcm_below_all_draws"] = summary["ap_fcm"] < summary["ap_min"]
    print("\nValidation AP: random rankings against the three rankings")
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    print(f"Baseline with all variables: AP={baseline_ap:.4f}")

    if args.quick:
        print(f"Quick run: results are not saved. Done in {(time.perf_counter() - start) / 60:.1f} min.")
        return
    table.to_csv(config.TABLE_DIR / "random_selection.csv", index=False)
    summary.to_csv(config.TABLE_DIR / "random_selection_summary.csv", index=False)
    plots.apply_style()
    labelled = k_selection.assign(ranking=k_selection["ranking"].map(RANKING_LABELS))
    plots.random_control_curve(labelled, summary, "26_random_control", reference=baseline_ap)
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
