"""Choose the feature-weighted FCM settings and produce the FCM variable ranking.

Usage (from the project root):
    python run_fcm_selection.py                    # full run, missing values kept (partial distances)
    python run_fcm_selection.py --missing median   # comparison: median imputation (original proposal)
    python run_fcm_selection.py --no-patterns      # comparison: without missingness pattern indicators
    python run_fcm_selection.py --quick            # small grid to check the pipeline (nothing is saved)

Candidate variables follow config.py (no variable filter, hour of day). With
missing values kept, missingness pattern indicators are added to the FCM input
(src/fcm_preprocessing.py explains how); they shape the clusters but are not
ranked as variables. Their weights are saved in fcm_pattern_weights.csv.

Steps (no fraud labels are used):
    1. Fit the LightGBM preprocessor and the FCM preprocessor on the training
       period; draw a training sample (for fitting) and a validation sample
       (for scoring).
    2. Compute the fuzzifier upper bound on the training sample and drop grid
       values of m at or above it.
    3. Grid search over beta, m and c: for each beta, choose (c, m) by the lowest
       Xie-Beni index on the validation sample.
    4. Stability: refit the chosen setting of each beta on different training
       samples from different initialisations; choose the beta with the highest
       mean pairwise Jaccard similarity of the top-k variable sets (averaged
       over the k values). Initialisation-only stability is reported as well.
    5. Temporal check of the chosen setting: rankings fitted on training-period
       samples versus rankings fitted on validation-period samples.
    6. Final model: fit the chosen setting on the whole training period from the
       same initialisations and keep the run with the lowest objective (runs
       with identical settings have comparable objectives). Its weights give
       the FCM variable ranking.

Outputs: outputs/tables/fcm_*.csv, outputs/figures/17-19_*.png,
         outputs/models/fcm_final.pkl. With --missing median every name gets the
         suffix "_median", with --no-patterns the suffix "_nopatterns", so that
         the variants can be compared.
"""

import argparse
import pickle
import time

import numpy as np
import pandas as pd

import config
from src import fcm_selection, plots
from src.data import load_dataset
from src.fcm_preprocessing import FCMPreprocessor
from src.preprocessing import Preprocessor
from src.weighted_fcm import WeightedFCM, fuzzifier_upper_bound


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small grid and samples; results are not saved")
    parser.add_argument("--missing", choices=["keep", "median"], default="keep",
                        help="keep: partial distance strategy (default); median: median imputation")
    parser.add_argument("--no-patterns", action="store_true",
                        help="leave out the missingness pattern indicators (only relevant with --missing keep)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    if args.quick:
        betas, ms, cs = [2.0], [1.3], [2, 3]
        sample_size, seeds, ks = 10_000, [0, 1], [20]
        temporal_seeds = [0, 1]
    else:
        betas, ms, cs = config.FCM_BETA_GRID, config.FCM_M_GRID, config.FCM_C_GRID
        sample_size, seeds, ks = config.FCM_SAMPLE_SIZE, list(range(config.FCM_N_STABILITY_SEEDS)), config.FCM_STABILITY_K
        temporal_seeds = list(range(config.FCM_N_TEMPORAL_SAMPLES))

    print("Loading data and fitting preprocessors on the training period ...")
    df = load_dataset()
    train, valid = df[df["period"] == "train"], df[df["period"] == "validation"]
    candidates = Preprocessor().fit(train)
    fcm_pre = FCMPreprocessor(missing=args.missing, pattern_indicators=not args.no_patterns).fit(
        train, candidates.features, config.CATEGORICAL_COLUMNS)
    print(f"Missing values: {args.missing}; pattern indicators: {fcm_pre.pattern_indicators}")
    print(fcm_pre.summary().to_string(index=False))

    rng = np.random.default_rng(config.RANDOM_SEED)
    X_fit = fcm_pre.transform(train.iloc[rng.choice(len(train), sample_size, replace=False)])
    X_valid = fcm_pre.transform(valid.iloc[rng.choice(len(valid), sample_size, replace=False)])
    missing = candidates.inventory.set_index("variable")["missing_rate_train"]
    # The whole training period is needed only once, as a float32 matrix; the
    # data frames are released to keep memory use low.
    X_train = fcm_pre.transform(train)
    train_product = train["ProductCD"].astype(str).reset_index(drop=True)
    train_target = train[config.TARGET_COLUMN].to_numpy()
    X_valid_full = fcm_pre.transform(valid)
    del df, train, valid

    bound = fuzzifier_upper_bound(X_fit)
    ms = [m for m in ms if m < bound]
    print(f"Fuzzifier upper bound on the training sample: m < {bound:.3f}; m grid used: {ms}")

    print("Grid search (Xie-Beni on the validation sample) ...")
    grid = fcm_selection.grid_search(X_fit, X_valid, betas, ms, cs, seed=config.RANDOM_SEED,
                                     max_iter=config.FCM_MAX_ITER)
    selected = fcm_selection.select_per_beta(grid)
    print(selected[["beta", "m", "c", "xie_beni_valid", "partition_coefficient"]].to_string(index=False))

    print(f"Stability over {len(seeds)} training samples and initialisations (used to choose beta) ...")
    stability_tables = []
    for row in selected.itertuples():
        for table in (
            fcm_selection.sample_stability(X_train, fcm_pre, row.beta, row.m, int(row.c), seeds, ks,
                                           sample_size, config.FCM_MAX_ITER),
            fcm_selection.stability(X_fit, fcm_pre, row.beta, row.m, int(row.c), seeds, ks,
                                    config.FCM_MAX_ITER)[0],
        ):
            stability_tables.append(table)
            print(table[["beta", "kind", "k", "mean_jaccard", "collapsed_runs"]].to_string(index=False, header=False))
    stability = pd.concat(stability_tables, ignore_index=True)
    by_samples = stability[stability["kind"] == "samples and initialisations"]
    stability_by_beta = by_samples.groupby("beta")["mean_jaccard"].mean()
    beta = float(stability_by_beta.idxmax())
    chosen = selected[selected["beta"] == beta].iloc[0]
    m, c = float(chosen["m"]), int(chosen["c"])
    print(f"Chosen setting: beta={beta}, m={m}, c={c} (mean sample-stability Jaccard {stability_by_beta[beta]:.3f})")

    print("Temporal check: training-period versus validation-period samples ...")
    temporal = fcm_selection.temporal_stability(X_train, X_valid_full, fcm_pre, beta, m, c, temporal_seeds, ks,
                                                sample_size, config.FCM_MAX_ITER)
    print(temporal.to_string(index=False, float_format="{:.3f}".format))
    del X_valid_full

    print("Final model on the whole training period ...")
    full_bound = fuzzifier_upper_bound(X_train)
    runs = [WeightedFCM(n_clusters=c, m=m, beta=beta, max_iter=config.FCM_MAX_ITER, random_state=s).fit(X_train)
            for s in seeds]
    final = min(runs, key=lambda model: model.objective_history_[-1])
    ranking = fcm_pre.variable_weights(final.weights_)
    ranking = ranking.rename("weight").rename_axis("variable").reset_index()
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    # Variables left out of the FCM input are listed last with weight 0, so the
    # ranking covers every candidate variable (they cannot be selected by FCM).
    excluded = pd.DataFrame({"variable": fcm_pre.excluded_sparse, "weight": 0.0})
    ranking["fcm_input"] = True
    ranking = pd.concat([ranking, excluded.assign(fcm_input=False)], ignore_index=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking["missing_rate_train"] = ranking["variable"].map(missing)
    included = ranking[ranking["fcm_input"]]
    weight_missing_rho = included["weight"].rank().corr(included["missing_rate_train"].rank())

    # Descriptive profile of the final clusters (hard assignment). The fraud
    # rate is reported for interpretation only; it is not used by any choice.
    hard = final.predict_memberships(X_train).argmax(axis=1)
    profile = pd.DataFrame({"cluster": np.arange(c), "transactions": np.bincount(hard, minlength=c)})
    profile["share"] = profile["transactions"] / len(hard)
    product_by_row = train_product.to_numpy()
    profile["product_W_share"] = [float((product_by_row[hard == k] == "W").mean()) if (hard == k).any() else np.nan
                                  for k in range(c)]
    profile["fraud_rate"] = [float(train_target[hard == k].mean()) if (hard == k).any() else np.nan
                             for k in range(c)]

    summary = pd.DataFrame([
        ("beta", beta), ("m", m), ("c", c),
        ("fuzzifier upper bound (training sample)", round(bound, 4)),
        ("fuzzifier upper bound (whole training period)", round(full_bound, 4)),
        ("training transactions", len(X_train)), ("input columns", X_train.shape[1]),
        ("final run: iterations", final.n_iter_), ("final run: converged", final.converged_),
        ("final run: collapsed", final.collapsed_),
        ("final run: partition coefficient", round(final.partition_coefficient_, 4)),
        ("mean fit time on whole training period (s)", round(float(np.mean([r.fit_seconds_ for r in runs])), 1)),
        ("Spearman correlation: weight vs missing rate", round(float(weight_missing_rho), 3)),
    ], columns=["item", "value"])
    patterns = fcm_pre.pattern_weights(final.weights_)
    print(summary.to_string(index=False))
    print("Cluster profile (fraud rate descriptive only):")
    print(profile.to_string(index=False, float_format="{:.3f}".format))
    print(ranking.head(20).to_string(index=False, float_format="{:.4f}".format))
    if len(patterns):
        print("Missingness pattern indicators (weight as share of all columns):")
        shown = patterns.assign(variables=patterns["variables"].str.slice(0, 60))
        print(shown.head(10).to_string(index=False, float_format="{:.4f}".format))

    if args.quick:
        print(f"Quick run: results are not saved. Done in {(time.perf_counter() - start) / 60:.1f} min.")
        return

    if args.missing == "median":
        suffix, label = "_median", "median imputation"
    elif args.no_patterns:
        suffix, label = "_nopatterns", "missing values kept, no pattern indicators"
    else:
        suffix, label = "", "missing values kept, pattern indicators"
    for directory in (config.TABLE_DIR, config.MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    grid.to_csv(config.TABLE_DIR / f"fcm_grid{suffix}.csv", index=False)
    selected.to_csv(config.TABLE_DIR / f"fcm_selected_per_beta{suffix}.csv", index=False)
    stability.to_csv(config.TABLE_DIR / f"fcm_stability{suffix}.csv", index=False)
    temporal.to_csv(config.TABLE_DIR / f"fcm_temporal_stability{suffix}.csv", index=False)
    ranking.to_csv(config.TABLE_DIR / f"fcm_variable_ranking{suffix}.csv", index=False)
    summary.to_csv(config.TABLE_DIR / f"fcm_final_summary{suffix}.csv", index=False)
    profile.to_csv(config.TABLE_DIR / f"fcm_cluster_profile{suffix}.csv", index=False)
    if len(patterns):
        patterns.to_csv(config.TABLE_DIR / f"fcm_pattern_weights{suffix}.csv", index=False)
    with open(config.MODEL_DIR / f"fcm_final{suffix}.pkl", "wb") as handle:
        pickle.dump({"preprocessor": fcm_pre, "model": final}, handle)

    plots.apply_style()
    plots.stability_by_beta(by_samples, f"17_fcm_stability_by_beta{suffix}")
    plots.top_feature_importance(ranking.rename(columns={"weight": "gain_share"}),
                                 f"FCM ({label}): 20 highest-weighted variables (beta={beta}, m={m}, c={c})",
                                 f"18_fcm_top_variables{suffix}", xlabel="FCM weight")
    plots.table_image(format_selected(selected, stability_by_beta), f"FCM setting selected for each beta ({label})",
                      f"19_table_fcm_selection{suffix}",
                      note="c and m by Xie-Beni on the validation sample; beta by sample-stability Jaccard")
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


def format_selected(selected: pd.DataFrame, stability_by_beta: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "beta": selected["beta"].map("{:g}".format),
        "m": selected["m"].map("{:g}".format),
        "c": selected["c"].astype(int),
        "Xie-Beni (validation)": selected["xie_beni_valid"].map("{:.3f}".format),
        "Sample stability (Jaccard)": selected["beta"].map(stability_by_beta).map("{:.3f}".format),
    })


if __name__ == "__main__":
    main()
