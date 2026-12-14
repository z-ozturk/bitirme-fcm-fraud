"""Choose the number of selected variables (k) and of membership clusters (c) on the validation period.

Usage (from the project root, after run_baseline.py, run_fcm_selection.py,
run_fcm_family.py and run_shap_selection.py):
    python run_select_k.py              # k for the three rankings, then c
    python run_select_k.py --only k     # only k
    python run_select_k.py --only c     # only c
    python run_select_k.py --quick      # small grids and few trees (nothing is saved)

Every candidate is trained once with the tuned baseline parameters
(outputs/models/baseline_best_params.json) and early stopping on validation
average precision, so the comparison isolates the effect of k or c. The final
models are tuned afterwards with the full budget (run_models.py).

k: for the SHAP, global FCM and product-family FCM rankings, each k in
   config.K_GRID; the top-k variables of the ranking are the model input.
c: for each c in config.MEMBERSHIP_C_GRID, a global feature-weighted FCM with
   the beta and m chosen by run_fcm_selection.py is fitted on the whole
   training period; its memberships are added to all candidate variables.
   (The c chosen by Xie-Beni in run_fcm_selection.py measures how well the
   clusters separate, not how useful the memberships are for detection, so c
   is chosen here like any other model setting. Both values are reported.)

Decision rule (fixed in config.py): the smallest k (or c) whose validation
average precision is within config.SELECTION_TOLERANCE of the best one.
The test period is not used.

Outputs: outputs/tables/k_selection.csv, membership_c_selection.csv,
         outputs/models/selection_choices.json, membership_fcm_c*.pkl,
         outputs/figures/24_k_selection.png, 25_membership_c_selection.png
"""

import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd

import config
from src import model_inputs, modeling, plots
from src.data import load_dataset
from src.preprocessing import Preprocessor
from src.weighted_fcm import WeightedFCM

RANKING_LABELS = {"shap": "SHAP", "fcm": "FCM (global)", "fcm_family": "FCM (product families)"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["k", "c"], help="run only the k or only the c selection")
    parser.add_argument("--quick", action="store_true", help="small grids and few trees; results are not saved")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    k_grid = [10, 20] if args.quick else config.K_GRID
    c_grid = [2, 3] if args.quick else config.MEMBERSHIP_C_GRID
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
    choices = {} if args.quick or not model_inputs.CHOICES_PATH.exists() else model_inputs.load_choices()

    def score(X_t: pd.DataFrame, X_v: pd.DataFrame) -> dict:
        t0 = time.perf_counter()
        model = modeling.fit_lightgbm(params, X_t, y_train, X_v, y_valid)
        metrics = modeling.evaluate(y_valid.to_numpy(), model.predict_proba(X_v)[:, 1])
        return {**metrics, "best_iteration": model.best_iteration_, "fit_seconds": time.perf_counter() - t0}

    k_table = c_table = None
    if args.only != "c":
        rankings = model_inputs.load_rankings()
        rows = []
        for name, ranking in rankings.items():
            for k in k_grid:
                if k > len(ranking):
                    continue
                result = score(X_train[ranking[:k]], X_valid[ranking[:k]])
                rows.append({"ranking": name, "k": k, **result})
                print(f"  {RANKING_LABELS[name]:24s} k={k:3d}  AP={result['average_precision']:.4f}  "
                      f"rounds={result['best_iteration']:4d}  {result['fit_seconds']:5.0f} s")
        k_table = pd.DataFrame(rows)
        for name in rankings:
            choices[f"k_{name}"] = int(model_inputs.smallest_within_tolerance(k_table[k_table["ranking"] == name], "k"))
        print("Chosen k:", {name: choices[f"k_{name}"] for name in rankings},
              f"(baseline with all variables: AP={baseline_ap:.4f})")

    if args.only != "k":
        setting = model_inputs.fcm_setting()
        print(f"Membership FCM: beta={setting['beta']:g}, m={setting['m']:g}; "
              f"c chosen by Xie-Beni was {setting['c_xie_beni']}")
        fcm_pre = model_inputs.load_fcm_preprocessor()
        F_train, F_valid = fcm_pre.transform(train), fcm_pre.transform(valid)
        rows = []
        for c in c_grid:
            t0 = time.perf_counter()
            fcm = WeightedFCM(n_clusters=c, m=setting["m"], beta=setting["beta"], max_iter=config.FCM_MAX_ITER,
                              random_state=config.RANDOM_SEED).fit(F_train)
            fcm_seconds = time.perf_counter() - t0
            if fcm.collapsed_:
                print(f"  c={c}: FCM collapsed, skipped")
                rows.append({"c": c, "collapsed": True, "fcm_seconds": fcm_seconds})
                continue
            if not args.quick:
                with open(model_inputs.membership_model_path(c), "wb") as handle:
                    pickle.dump(fcm, handle)
            M_train = model_inputs.memberships(fcm, F_train, X_train.index)
            M_valid = model_inputs.memberships(fcm, F_valid, X_valid.index)
            result = score(pd.concat([X_train, M_train], axis=1), pd.concat([X_valid, M_valid], axis=1))
            rows.append({"c": c, "collapsed": False, "fcm_seconds": fcm_seconds,
                         "partition_coefficient": fcm.partition_coefficient_,
                         "smallest_cluster_share": fcm.cluster_sizes_.min() / len(F_train), **result})
            print(f"  c={c}  AP={result['average_precision']:.4f}  rounds={result['best_iteration']:4d}  "
                  f"FCM {fcm_seconds:4.0f} s, LightGBM {result['fit_seconds']:4.0f} s")
        c_table = pd.DataFrame(rows)
        usable = c_table[~c_table["collapsed"]]
        choices["membership_c"] = int(model_inputs.smallest_within_tolerance(usable, "c"))
        choices.update({"membership_beta": setting["beta"], "membership_m": setting["m"],
                        "membership_c_xie_beni": setting["c_xie_beni"]})
        print(f"Chosen c: {choices['membership_c']} (baseline with all variables: AP={baseline_ap:.4f})")

    if args.quick:
        print(f"Quick run: results are not saved. Done in {(time.perf_counter() - start) / 60:.1f} min.")
        return
    choices["selection_tolerance"] = config.SELECTION_TOLERANCE
    model_inputs.save_choices(choices)
    plots.apply_style()
    if k_table is not None:
        k_table.to_csv(config.TABLE_DIR / "k_selection.csv", index=False)
        labelled = k_table.assign(ranking=k_table["ranking"].map(RANKING_LABELS))
        plots.selection_curve(labelled, "k", "ranking",
                              {RANKING_LABELS[n]: choices[f"k_{n}"] for n in RANKING_LABELS},
                              "Validation average precision of the top-k variables", "k (number of top variables)",
                              "24_k_selection", reference=baseline_ap)
    if c_table is not None:
        c_table.to_csv(config.TABLE_DIR / "membership_c_selection.csv", index=False)
        usable = c_table[~c_table["collapsed"]].assign(series="all variables + memberships")
        plots.selection_curve(usable, "c", "series", {"all variables + memberships": choices["membership_c"]},
                              "Validation average precision with FCM memberships added",
                              "c (number of clusters)", "25_membership_c_selection", reference=baseline_ap)
    print(json.dumps(choices, indent=2))
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
