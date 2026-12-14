"""SHAP ranking within each product family, compared with the family FCM rankings.

Usage (from the project root, after run_shap_selection.py and run_fcm_family.py):
    python run_family_shap.py           # full run
    python run_family_shap.py --quick   # tiny samples (nothing is saved)

The main SHAP ranking averages |SHAP| over all products, whereas each family
FCM ranking is computed within one product family. Here the baseline model's
SHAP values (exact TreeSHAP, LightGBM pred_contrib) are averaged over a
training-period sample of each family only, so that each family FCM ranking
can be compared with a SHAP ranking of the same transactions.
No model is retrained; the validation and test periods are not used.

Comparisons per family (same functions as run_shap_selection.py):
    - family SHAP vs family FCM, on the 423 variables both rankings cover;
    - the same, restricted to the variables that entered the family FCM input
      (weight > 0), so that variables tied at weight 0 do not inflate Spearman;
    - family SHAP vs the main (all products) SHAP ranking.

Outputs: outputs/tables/family_shap_ranking.csv, family_shap_overlap.csv,
         family_shap_summary.csv
"""

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from src import shap_selection
from src.data import load_dataset
from src.preprocessing import Preprocessor

FAMILIES = {"W": ["W"], "other": ["C", "H", "R", "S"]}
PRODUCT_COLUMN = "ProductCD"
REPORT_K = [10, 20, 50, 100]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="tiny samples; results are not saved")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    sample_size = 500 if args.quick else config.SHAP_SAMPLE_SIZE
    booster = lgb.Booster(model_file=str(config.MODEL_DIR / "baseline_lightgbm.txt"))
    df = load_dataset()
    train = df[df["period"] == "train"]
    del df
    preprocessor = Preprocessor().fit(train)
    if preprocessor.features != booster.feature_name():
        raise RuntimeError("The refitted preprocessor does not match the baseline model's input variables.")
    X_train = preprocessor.transform(train)
    product = train[PRODUCT_COLUMN].astype(str).to_numpy()
    del train

    main_shap = pd.read_csv(config.TABLE_DIR / "shap_variable_ranking.csv").set_index("variable")["shap_share"]
    family_fcm = pd.read_csv(config.TABLE_DIR / "fcm_family_ranking.csv").set_index("variable")

    rng = np.random.default_rng(config.RANDOM_SEED)
    rankings, overlaps, summary = [], [], []
    for family, products in FAMILIES.items():
        rows = np.flatnonzero(np.isin(product, products))
        chosen = rng.choice(rows, size=min(sample_size, len(rows)), replace=False)
        print(f"{family}: SHAP on {len(chosen):,} of {len(rows):,} training transactions ...")
        shap_family = shap_selection.shap_importance(booster, X_train.iloc[chosen])
        fcm_weights = family_fcm[f"weight_{family}"].fillna(0.0)
        in_input = fcm_weights[fcm_weights > 0]

        comparisons = {
            f"SHAP {family} vs FCM {family}": (fcm_weights, shap_family),
            f"SHAP {family} vs FCM {family} (FCM input only)": (in_input, shap_family),
            f"SHAP {family} vs SHAP all products": (main_shap, shap_family),
        }
        for name, (first, second) in comparisons.items():
            overlap, rho = shap_selection.ranking_overlap(first, second, REPORT_K)
            n_common = len(first.index.intersection(second.index))
            overlaps.append(overlap.assign(comparison=name, n_common=n_common))
            summary.append({"comparison": name, "n_common": n_common, "spearman": rho})
            print(f"  {name}: n={n_common}, Spearman {rho:.3f}")
            print(overlap.to_string(index=False, float_format="{:.3f}".format))

        ranking = shap_family.rename("shap_share").rename_axis("variable").reset_index()
        ranking["rank"] = np.arange(1, len(ranking) + 1)
        ranking["family"] = family
        ranking["n_sample"] = len(chosen)
        ranking["fcm_rank_in_family"] = ranking["variable"].map(
            fcm_weights.rank(ascending=False, method="min").astype(int)).astype("Int64")
        ranking["rank_all_products"] = ranking["variable"].map(
            main_shap.rank(ascending=False, method="first").astype(int)).astype("Int64")
        rankings.append(ranking)
        print(ranking.head(15).to_string(index=False, float_format="{:.4f}".format))

    if args.quick:
        print(f"Quick run: results are not saved. Done in {(time.perf_counter() - start) / 60:.1f} min.")
        return
    pd.concat(rankings).to_csv(config.TABLE_DIR / "family_shap_ranking.csv", index=False)
    pd.concat(overlaps).to_csv(config.TABLE_DIR / "family_shap_overlap.csv", index=False)
    pd.DataFrame(summary).to_csv(config.TABLE_DIR / "family_shap_summary.csv", index=False)
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
