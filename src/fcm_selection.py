"""Parameter selection and ranking stability for the feature-weighted FCM.

Selection rules (no fraud labels are used anywhere in this module):
    c and m   For each beta, the (c, m) pair with the lowest Xie-Beni index on
              the validation sample is chosen. Xie-Beni values are compared
              only within one beta, because beta changes the distance itself
              (de Amorim and Mirkin, 2012). Collapsed solutions are excluded.
    beta      The beta whose selected setting gives the most stable variable
              ranking when it is refitted on different training samples from
              different initialisations, measured by the mean pairwise Jaccard
              similarity of the top-k variable sets (sample_stability).

Initialisation-only stability (one fixed sample, different initialisations)
and temporal stability (training-period samples versus validation-period
samples) are reported as additional checks.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from src.fcm_preprocessing import FCMPreprocessor
from src.weighted_fcm import WeightedFCM


def jaccard(a: set, b: set) -> float:
    """|A intersect B| / |A union B|."""
    return len(a & b) / len(a | b) if (a or b) else 1.0


def mean_pairwise_jaccard(rankings: list[pd.Series], k: int) -> tuple[float, float]:
    """Mean and standard deviation of the Jaccard similarity of all pairs of top-k sets."""
    tops = [set(r.index[:k]) for r in rankings]
    values = [jaccard(a, b) for a, b in combinations(tops, 2)]
    return float(np.mean(values)), float(np.std(values))


def grid_search(
    X_fit: np.ndarray,
    X_valid: np.ndarray,
    betas: list[float],
    ms: list[float],
    cs: list[int],
    seed: int,
    max_iter: int,
    verbose: bool = True,
) -> pd.DataFrame:
    """Fit every (beta, m, c) setting once and score it on the validation sample."""
    rows = []
    total, done = len(betas) * len(ms) * len(cs), 0
    for beta in betas:
        for m in ms:
            for c in cs:
                model = WeightedFCM(n_clusters=c, m=m, beta=beta, max_iter=max_iter, random_state=seed).fit(X_fit)
                valid_memberships = model.predict_memberships(X_valid)
                xb = np.inf if model.collapsed_ else model.xie_beni(X_valid, valid_memberships)
                rows.append({
                    "beta": beta, "m": m, "c": c,
                    "xie_beni_valid": xb,
                    "collapsed": model.collapsed_,
                    "partition_coefficient": model.partition_coefficient_,
                    "smallest_cluster_share": model.cluster_sizes_.min() / len(X_fit),
                    "n_iter": model.n_iter_, "converged": model.converged_,
                    "fit_seconds": model.fit_seconds_,
                })
                done += 1
                if verbose:
                    print(f"  [{done:3d}/{total}] beta={beta:<4} m={m:<4} c={c:<2} "
                          f"XB={xb:9.4g}  {'collapsed' if model.collapsed_ else ''}  {model.fit_seconds_:5.1f} s")
    return pd.DataFrame(rows)


def select_per_beta(grid: pd.DataFrame) -> pd.DataFrame:
    """Lowest validation Xie-Beni among non-collapsed settings, separately for each beta."""
    usable = grid[~grid["collapsed"] & np.isfinite(grid["xie_beni_valid"])]
    best = usable.loc[usable.groupby("beta")["xie_beni_valid"].idxmin()]
    return best.reset_index(drop=True)


def _ranking_table(rankings: list[pd.Series], models: list[WeightedFCM], ks: list[int], **info) -> pd.DataFrame:
    rows = []
    for k in ks:
        mean, sd = mean_pairwise_jaccard(rankings, k)
        rows.append({**info, "k": k, "mean_jaccard": mean, "sd_jaccard": sd,
                     "collapsed_runs": int(sum(model.collapsed_ for model in models)),
                     "mean_fit_seconds": float(np.mean([model.fit_seconds_ for model in models]))})
    return pd.DataFrame(rows)


def fit_on_samples(
    X_population: np.ndarray,
    preprocessor: FCMPreprocessor,
    beta: float, m: float, c: int,
    seeds: list[int],
    sample_size: int,
    max_iter: int,
) -> tuple[list[pd.Series], list[WeightedFCM]]:
    """Fit one setting on a different random sample (and initialisation) per seed."""
    rankings, models = [], []
    for seed in seeds:
        rng = np.random.default_rng(10_000 + seed)
        rows = rng.choice(len(X_population), size=min(sample_size, len(X_population)), replace=False)
        model = WeightedFCM(n_clusters=c, m=m, beta=beta, max_iter=max_iter, random_state=seed).fit(X_population[rows])
        models.append(model)
        rankings.append(preprocessor.variable_weights(model.weights_))
    return rankings, models


def sample_stability(
    X_population: np.ndarray,
    preprocessor: FCMPreprocessor,
    beta: float, m: float, c: int,
    seeds: list[int],
    ks: list[int],
    sample_size: int,
    max_iter: int,
) -> pd.DataFrame:
    """Ranking stability over different training samples and initialisations (used to choose beta)."""
    rankings, models = fit_on_samples(X_population, preprocessor, beta, m, c, seeds, sample_size, max_iter)
    return _ranking_table(rankings, models, ks, beta=beta, m=m, c=c, kind="samples and initialisations")


def temporal_stability(
    X_train: np.ndarray,
    X_valid: np.ndarray,
    preprocessor: FCMPreprocessor,
    beta: float, m: float, c: int,
    seeds: list[int],
    ks: list[int],
    sample_size: int,
    max_iter: int,
) -> pd.DataFrame:
    """Compare rankings fitted on training-period samples with rankings fitted on validation-period samples.

    Reports the mean Jaccard similarity within each period and across the two
    periods (all training/validation pairs).
    """
    train_rankings, train_models = fit_on_samples(X_train, preprocessor, beta, m, c, seeds, sample_size, max_iter)
    valid_rankings, valid_models = fit_on_samples(X_valid, preprocessor, beta, m, c, seeds, sample_size, max_iter)
    rows = []
    for k in ks:
        within_train = mean_pairwise_jaccard(train_rankings, k)[0]
        within_valid = mean_pairwise_jaccard(valid_rankings, k)[0]
        across = float(np.mean([jaccard(set(a.index[:k]), set(b.index[:k]))
                                for a in train_rankings for b in valid_rankings]))
        rows.append({"beta": beta, "m": m, "c": c, "k": k, "within_train": within_train,
                     "within_validation": within_valid, "train_vs_validation": across})
    return pd.DataFrame(rows)


def stability(
    X_fit: np.ndarray,
    preprocessor: FCMPreprocessor,
    beta: float,
    m: float,
    c: int,
    seeds: list[int],
    ks: list[int],
    max_iter: int,
) -> tuple[pd.DataFrame, list[pd.Series], list[WeightedFCM]]:
    """Initialisation-only stability: refit one setting on the same sample from several initialisations."""
    models = [WeightedFCM(n_clusters=c, m=m, beta=beta, max_iter=max_iter, random_state=s).fit(X_fit) for s in seeds]
    rankings = [preprocessor.variable_weights(model.weights_) for model in models]
    table = _ranking_table(rankings, models, ks, beta=beta, m=m, c=c, kind="initialisations only")
    return table, rankings, models
