"""Feature-weighted FCM within product families, compared with the global FCM.

Usage (from the project root, after run_fcm_selection.py):
    python run_fcm_family.py          # full run
    python run_fcm_family.py --quick  # small grid and samples (nothing is saved)

Why: on the whole training period the global FCM clusters largely follow the
product families (with c=5: three clusters are 93-99% product W, two are
almost free of it; outputs/tables/fcm_cluster_profile.csv), so the global
weights mostly reward variables that separate W from the other products.
Fitting FCM within each family asks a different question: which variables
structure the transactions of one family. No fraud labels are used; the
product code is an input variable, not a label.

Families: "W" (product W) and "other" (products C, H, R and S).

Steps for each family (training-period rows of that family only):
    1. Fit the FCM preprocessor on the family's rows, so that columns that are
       constant or always missing within the family are dropped (a constant
       column would otherwise get the largest weight).
    2. beta is fixed to the value chosen by run_fcm_selection.py. The
       fuzzifier upper bound differs between families (W: about 1.24, so the
       global grid 1.1-1.4 would leave one or two values), so the m grid is
       relative to the family's bound: m = 1 + f (bound - 1), f in
       FAMILY_M_FRACTIONS. m and c are chosen by the lowest Xie-Beni index on
       a validation sample of the same family.
    3. Sample stability of the chosen setting (as in run_fcm_selection.py).
    4. Final model on all training rows of the family, from several
       initialisations; the run with the lowest objective gives the ranking.
Combined ranking: the family weights averaged with the family's share of
training transactions as weight (a variable dropped in a family counts as 0
there), then renormalised. It is compared with the global ranking and the two
family rankings with each other (Jaccard of the top-k sets, Spearman).

Outputs: outputs/tables/fcm_family_*.csv, outputs/figures/23_table_fcm_family.png
"""

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from src import fcm_selection, plots
from src.data import load_dataset
from src.fcm_preprocessing import FCMPreprocessor
from src.preprocessing import Preprocessor
from src.weighted_fcm import WeightedFCM, fuzzifier_upper_bound

PRODUCT_COLUMN = "ProductCD"
FAMILIES = {"W": ["W"], "other": ["C", "H", "R", "S"]}
# Fixed before the family runs; at that time the global choice was m=1.3, about
# 0.67 of its bound (the final global choice is m=1.1).
FAMILY_M_FRACTIONS = [0.25, 0.5, 0.75]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small grid and samples; results are not saved")
    return parser.parse_args()


def compare(a: pd.Series, b: pd.Series, ks: list[int]) -> dict:
    """Overlap of two weight rankings: Jaccard of top-k sets and Spearman over the shared variables."""
    a, b = a.sort_values(ascending=False), b.sort_values(ascending=False)
    row = {f"jaccard_top{k}": fcm_selection.jaccard(set(a.index[:k]), set(b.index[:k])) for k in ks}
    shared = a.index.intersection(b.index)
    row["spearman"] = float(spearmanr(a[shared], b[shared])[0])
    return row


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    global_summary = pd.read_csv(config.TABLE_DIR / "fcm_final_summary.csv").set_index("item")["value"]
    beta = float(global_summary["beta"])
    global_ranking = pd.read_csv(config.TABLE_DIR / "fcm_variable_ranking.csv").set_index("variable")["weight"]
    if args.quick:
        fractions, cs, sample_size, seeds, ks = [0.5], [2, 3], 10_000, [0, 1], [20]
    else:
        fractions, cs, sample_size = FAMILY_M_FRACTIONS, config.FCM_C_GRID, config.FCM_SAMPLE_SIZE
        seeds, ks = list(range(config.FCM_N_STABILITY_SEEDS)), config.FCM_STABILITY_K
    print(f"beta fixed to {beta:g} (global FCM)")

    print("Loading data ...")
    df = load_dataset()
    train, valid = df[df["period"] == "train"], df[df["period"] == "validation"]
    candidates = Preprocessor().fit(train).features
    del df

    rng = np.random.default_rng(config.RANDOM_SEED)
    settings, stability_tables, rankings, shares = [], [], {}, {}
    for family, products in FAMILIES.items():
        fam_train = train[train[PRODUCT_COLUMN].isin(products)]
        fam_valid = valid[valid[PRODUCT_COLUMN].isin(products)]
        shares[family] = len(fam_train) / len(train)
        print(f"\nFamily {family}: {len(fam_train)} training transactions ({shares[family]:.1%})")
        pre = FCMPreprocessor().fit(fam_train, candidates, config.CATEGORICAL_COLUMNS)
        print(pre.summary().to_string(index=False))
        n_fit, n_valid = min(sample_size, len(fam_train)), min(sample_size, len(fam_valid))
        X_fit = pre.transform(fam_train.iloc[rng.choice(len(fam_train), n_fit, replace=False)])
        X_valid = pre.transform(fam_valid.iloc[rng.choice(len(fam_valid), n_valid, replace=False)])
        X_all = pre.transform(fam_train)

        bound = fuzzifier_upper_bound(X_fit)
        fam_ms = [round(1 + f * (bound - 1), 3) for f in fractions]
        print(f"Fuzzifier upper bound: m < {bound:.3f}; m grid used: {fam_ms}")
        grid = fcm_selection.grid_search(X_fit, X_valid, [beta], fam_ms, cs, seed=config.RANDOM_SEED,
                                         max_iter=config.FCM_MAX_ITER)
        chosen = fcm_selection.select_per_beta(grid).iloc[0]
        m, c = float(chosen["m"]), int(chosen["c"])
        print(f"Chosen: m={m}, c={c} (Xie-Beni {chosen['xie_beni_valid']:.3f})")

        stab = fcm_selection.sample_stability(X_all, pre, beta, m, c, seeds, ks, n_fit, config.FCM_MAX_ITER)
        stab.insert(0, "family", family)
        stability_tables.append(stab)
        print(stab[["k", "mean_jaccard", "collapsed_runs"]].to_string(index=False))

        runs = [WeightedFCM(n_clusters=c, m=m, beta=beta, max_iter=config.FCM_MAX_ITER, random_state=s).fit(X_all)
                for s in seeds]
        final = min(runs, key=lambda model: model.objective_history_[-1])
        rankings[family] = pre.variable_weights(final.weights_)
        settings.append({"family": family, "products": " ".join(products), "training_transactions": len(fam_train),
                         "share": shares[family], "input_columns": X_all.shape[1], "fuzzifier_bound": bound,
                         "beta": beta, "m": m, "c": c, "xie_beni_valid": chosen["xie_beni_valid"],
                         "partition_coefficient": final.partition_coefficient_, "collapsed": final.collapsed_})
        grid.insert(0, "family", family)
        settings[-1]["grid"] = grid
        print(rankings[family].head(10).to_string(float_format="{:.4f}".format))
        del X_fit, X_valid, X_all

    weights = pd.DataFrame(rankings).fillna(0.0)
    combined = sum(weights[f] * shares[f] for f in FAMILIES)
    combined = (combined / combined.sum()).sort_values(ascending=False)
    ranking = pd.DataFrame({"variable": combined.index, "weight": combined.to_numpy(),
                            "rank": np.arange(1, len(combined) + 1)})
    for family in FAMILIES:
        family_rank = rankings[family].rank(ascending=False, method="min")
        ranking[f"weight_{family}"] = ranking["variable"].map(rankings[family]).fillna(0.0)
        ranking[f"rank_{family}"] = ranking["variable"].map(family_rank)
    ranking["rank_global"] = ranking["variable"].map(global_ranking.rank(ascending=False, method="min"))

    comparisons = pd.DataFrame([
        {"comparison": "combined vs global", **compare(combined, global_ranking, ks)},
        {"comparison": "W vs other", **compare(rankings["W"], rankings["other"], ks)},
        {"comparison": "W vs global", **compare(rankings["W"], global_ranking, ks)},
        {"comparison": "other vs global", **compare(rankings["other"], global_ranking, ks)},
    ])
    setting_table = pd.DataFrame([{k: v for k, v in s.items() if k != "grid"} for s in settings])
    print()
    print(setting_table.to_string(index=False, float_format="{:.3f}".format))
    print(comparisons.to_string(index=False, float_format="{:.3f}".format))
    print(ranking.head(20).to_string(index=False, float_format="{:.4f}".format))

    if args.quick:
        print(f"Quick run: results are not saved. Done in {(time.perf_counter() - start) / 60:.1f} min.")
        return
    setting_table.to_csv(config.TABLE_DIR / "fcm_family_settings.csv", index=False)
    pd.concat([s["grid"] for s in settings]).to_csv(config.TABLE_DIR / "fcm_family_grid.csv", index=False)
    pd.concat(stability_tables).to_csv(config.TABLE_DIR / "fcm_family_stability.csv", index=False)
    ranking.to_csv(config.TABLE_DIR / "fcm_family_ranking.csv", index=False)
    comparisons.to_csv(config.TABLE_DIR / "fcm_family_comparison.csv", index=False)
    plots.apply_style()
    table = comparisons.copy()
    for col in table.columns[1:]:
        table[col] = table[col].map("{:.2f}".format)
    plots.table_image(table, "FCM within product families: overlap of the variable rankings",
                      "23_table_fcm_family", note=f"Jaccard of top-k sets; Spearman over shared variables; beta={beta:g}")
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
