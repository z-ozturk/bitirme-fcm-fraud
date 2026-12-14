"""Compare preprocessing variants of the LightGBM model on the validation period.

Usage (from the project root):
    python run_lgbm_variants.py           # all variants, 3 seeds each (42, 7, 2026)
    python run_lgbm_variants.py --quick   # one seed, few trees (nothing is saved)
    python run_lgbm_variants.py --append --variants "original filter + native" \
        "+ native categorical" "+ both" --seeds 42 7 2026 11 123
                                          # add runs to the saved table; (variant,
                                          # seed) pairs already in it are skipped

Every variant is trained with the parameters tuned for the original baseline
(outputs/models/baseline_best_params.json; the copy saved before the new
baseline is outputs/models/original_baseline_best_params.json) and early stopping on validation
average precision, once per seed. The seeds change the row and column
subsampling, so the spread across seeds shows how much a result moves by chance
(about 0.01-0.02 average precision in an earlier check).

Variants (each changes one thing relative to "all variables"):
    original filter      the baseline setting: drop variables with > 80% missing
                         values and near-constant variables; frequency encoding
                         for categoricals with more than 200 levels
    all variables        keep every variable that is not constant in training
    + native categorical all categoricals as native LightGBM categoricals
    + hour               hour of day derived from TransactionDT
    + both               native categoricals and hour
    original filter + native
                         the original filter with all categoricals native

Decision rule: a change is adopted when its mean validation average precision
exceeds that of the variant it modifies by more than the larger of the two seed
standard deviations, both computed on the seeds the two variants share.
Otherwise the simpler variant is kept. Each comparison isolates one change.
The first run paired "+ both" with "all variables", which mixes two changes;
the hour effect is now measured against "+ native categorical", and the filter
effect is also measured under native encoding. The test period is not used.

Outputs: outputs/tables/lgbm_variants_runs.csv, lgbm_variants_summary.csv,
         outputs/figures/22_lgbm_variants.png
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

import config
from src import modeling, plots
from src.data import load_dataset
from src.preprocessing import Preprocessor

_ORIGINAL = dict(missing_threshold=config.ORIGINAL_MISSING_THRESHOLD, drop_near_constant=True,
                 high_cardinality_threshold=config.ORIGINAL_HIGH_CARDINALITY_THRESHOLD, add_hour=False)
_NO_FILTER = dict(_ORIGINAL, missing_threshold=1.0, drop_near_constant=False)
VARIANTS = {
    "original filter": _ORIGINAL,
    "all variables": _NO_FILTER,
    "+ native categorical": dict(_NO_FILTER, high_cardinality_threshold=None),
    "+ hour": dict(_NO_FILTER, add_hour=True),
    "+ both": dict(_NO_FILTER, high_cardinality_threshold=None, add_hour=True),
    "original filter + native": dict(_ORIGINAL, high_cardinality_threshold=None),
}
# (variant with the change, variant without it, the change being tested)
COMPARISONS = [
    ("all variables", "original filter", "remove filter (frequency encoding)"),
    ("+ native categorical", "original filter + native", "remove filter (native encoding)"),
    ("+ native categorical", "all variables", "native encoding (no filter)"),
    ("original filter + native", "original filter", "native encoding (original filter)"),
    ("+ both", "+ native categorical", "hour (native encoding)"),
    ("+ hour", "all variables", "hour (frequency encoding)"),
]
SEEDS = [42, 7, 2026]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="one seed and few trees; results are not saved")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), help="variants to run (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, help=f"seeds to run (default: {SEEDS})")
    parser.add_argument("--append", action="store_true", help="add to the saved runs table instead of replacing it")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    seeds = args.seeds or (SEEDS[:1] if args.quick else SEEDS)
    variants = {name: VARIANTS[name] for name in (args.variants or VARIANTS)}
    runs_path = config.TABLE_DIR / "lgbm_variants_runs.csv"
    previous = pd.read_csv(runs_path) if args.append and runs_path.exists() else pd.DataFrame()
    done = set(zip(previous["variant"], previous["seed"])) if len(previous) else set()
    params_path = config.MODEL_DIR / "original_baseline_best_params.json"
    if not params_path.exists():
        params_path = config.MODEL_DIR / "baseline_best_params.json"
    params = json.loads(params_path.read_text())
    params.pop("best_iteration", None)
    if args.quick:
        params["learning_rate"] = 0.3

    print("Loading data ...")
    df = load_dataset()
    train, valid = df[df["period"] == "train"], df[df["period"] == "validation"]
    y_train, y_valid = train[config.TARGET_COLUMN], valid[config.TARGET_COLUMN].to_numpy()

    runs, summaries = [], {}
    for name, options in variants.items():
        todo = [seed for seed in seeds if (name, seed) not in done]
        if not todo:
            continue
        preprocessor = Preprocessor(**options).fit(train)
        X_train, X_valid = preprocessor.transform(train), preprocessor.transform(valid)
        summaries[name] = preprocessor.summary().set_index("item")["count"]
        for seed in todo:
            t0 = time.perf_counter()
            model = modeling.fit_lightgbm(params, X_train, y_train, X_valid, y_valid, seed=seed)
            metrics = modeling.evaluate(y_valid, model.predict_proba(X_valid)[:, 1])
            runs.append({"variant": name, "seed": seed, "n_variables": X_train.shape[1],
                         "best_iteration": model.best_iteration_, "fit_seconds": time.perf_counter() - t0, **metrics})
            print(f"  {name:22s} seed={seed:<5} vars={X_train.shape[1]:3d} AP={metrics['average_precision']:.4f} "
                  f"rounds={model.best_iteration_:4d} {time.perf_counter() - t0:5.0f} s")
        del X_train, X_valid

    runs = pd.concat([previous, pd.DataFrame(runs)], ignore_index=True)
    metric_cols = [c for c in runs.columns if c not in ("variant", "seed", "n_variables", "best_iteration", "fit_seconds")]
    summary = runs.groupby("variant", sort=False).agg(
        n_variables=("n_variables", "first"),
        **{f"{c}_mean": (c, "mean") for c in metric_cols},
        average_precision_sd=("average_precision", "std"),
    ).reset_index()
    summary["average_precision_sd"] = summary["average_precision_sd"].fillna(0.0)

    # Decision rule, on the seeds both variants share.
    decisions = []
    for changed, reference, change in COMPARISONS:
        a = runs.loc[runs["variant"] == changed].set_index("seed")["average_precision"]
        b = runs.loc[runs["variant"] == reference].set_index("seed")["average_precision"]
        shared = a.index.intersection(b.index)
        if len(shared) < 2:
            continue
        a, b = a.loc[shared], b.loc[shared]
        gain, noise = a.mean() - b.mean(), max(a.std(), b.std())
        decisions.append({"change": change, "variant": changed, "compared_with": reference,
                          "n_seeds": len(shared), "ap_gain": gain, "noise": noise, "adopt": bool(gain > noise)})
    decisions = pd.DataFrame(decisions)
    print(summary[["variant", "n_variables", "average_precision_mean", "average_precision_sd", "roc_auc_mean",
                   "precision_at_1%_mean", "recall_at_5%_mean"]].to_string(index=False, float_format="{:.4f}".format))
    print(decisions.to_string(index=False, float_format="{:.4f}".format))
    if summaries:
        print(pd.DataFrame(summaries).to_string())

    if args.quick:
        print(f"Quick run: results are not saved. Done in {(time.perf_counter() - start) / 60:.1f} min.")
        return
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(runs_path, index=False)
    summary.to_csv(config.TABLE_DIR / "lgbm_variants_summary.csv", index=False)
    decisions.to_csv(config.TABLE_DIR / "lgbm_variants_decisions.csv", index=False)
    if not args.append:
        pd.DataFrame(summaries).to_csv(config.TABLE_DIR / "lgbm_variants_preprocessing.csv")
    plots.apply_style()
    plots.variant_comparison(runs, "22_lgbm_variants")
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
