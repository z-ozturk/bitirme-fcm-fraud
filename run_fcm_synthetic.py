"""Demonstrate on synthetic data that the feature-weighted FCM works as intended.

Usage (from the project root):
    python run_fcm_synthetic.py

The data have three Gaussian clusters in four informative columns and six
pure-noise columns; all columns are standardised, as in the real pipeline.
The answer is known in advance, so the output shows whether the algorithm:
    1. gives the informative columns higher weights than the noise columns,
    2. recovers the three clusters,
    3. collapses onto the grand mean when the fuzzifier m is too large
       (Yu, Cheng and Huang, 2004). The bound is computed at equal weights;
       feature weighting can keep the clusters apart slightly above it.

Outputs: outputs/tables/fcm_synthetic_*.csv, outputs/figures/15-16_*.png
"""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import config
from src import plots
from src.weighted_fcm import WeightedFCM, fuzzifier_upper_bound

N_INFORMATIVE, N_NOISE, N_PER_CLUSTER = 4, 6, 300


def make_data(seed: int = config.RANDOM_SEED) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Three Gaussian clusters in the informative columns, uniform noise elsewhere."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-6, 6, size=(3, N_INFORMATIVE))
    informative = np.vstack([c + rng.normal(0, 1, size=(N_PER_CLUSTER, N_INFORMATIVE)) for c in centres])
    noise = rng.uniform(-1, 1, size=(3 * N_PER_CLUSTER, N_NOISE))
    X = np.hstack([informative, noise])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    labels = np.repeat(np.arange(3), N_PER_CLUSTER)
    names = [f"informative_{i + 1}" for i in range(N_INFORMATIVE)] + [f"noise_{i + 1}" for i in range(N_NOISE)]
    return X, labels, names


def main() -> None:
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    X, labels, names = make_data()
    bound = fuzzifier_upper_bound(X)
    print(f"Fuzzifier upper bound for this data set: m < {bound:.3f}")

    # 1-2. Weights and cluster recovery at a fuzzifier below the bound.
    model = WeightedFCM(n_clusters=3, m=1.5, beta=2.0, random_state=config.RANDOM_SEED).fit(X)
    weights = pd.DataFrame({"column": names, "weight": model.weights_,
                            "informative": [n.startswith("informative") for n in names]})
    weights.to_csv(config.TABLE_DIR / "fcm_synthetic_weights.csv", index=False)
    ari = adjusted_rand_score(labels, model.memberships_.argmax(axis=1))
    print(weights.to_string(index=False, float_format="{:.3f}".format))
    print(f"Adjusted Rand index (m=1.5): {ari:.3f}; iterations: {model.n_iter_}; "
          f"time: {model.fit_seconds_:.2f} s")

    # 3. Behaviour across fuzzifier values around the bound.
    rows = []
    for m in np.round(np.arange(1.1, 2.51, 0.1), 2):
        fitted = WeightedFCM(n_clusters=3, m=float(m), beta=2.0, random_state=config.RANDOM_SEED).fit(X)
        rows.append({"m": m, "adjusted_rand_index": adjusted_rand_score(labels, fitted.memberships_.argmax(axis=1)),
                     "partition_coefficient": fitted.partition_coefficient_, "collapsed": fitted.collapsed_})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(config.TABLE_DIR / "fcm_synthetic_fuzzifier_sweep.csv", index=False)
    print(sweep.to_string(index=False, float_format="{:.3f}".format))

    plots.apply_style()
    plots.synthetic_weights(weights, "15_fcm_synthetic_weights")
    plots.fuzzifier_sweep(sweep, bound, n_clusters=3, name="16_fcm_synthetic_fuzzifier_sweep")
    print(f"Figures written to {config.FIGURE_DIR}")


if __name__ == "__main__":
    main()
