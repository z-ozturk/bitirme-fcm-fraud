"""SHAP-based variable ranking and comparison of two variable rankings.

SHAP values (Lundberg and Lee, 2017) are computed with LightGBM's built-in
TreeSHAP (Booster.predict(..., pred_contrib=True)), which gives exact SHAP
values for tree ensembles. Each variable's importance is its mean absolute
SHAP value over a sample of training-period transactions; the importances are
normalised to sum to one. Every original variable is a single model input
(see src.preprocessing), so the ranking is directly in terms of the original
variables, like the FCM ranking.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.fcm_selection import jaccard, mean_pairwise_jaccard


def shap_importance(booster: lgb.Booster, X: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per variable, normalised to sum to one, sorted in descending order."""
    contributions = booster.predict(X, pred_contrib=True)[:, :-1]      # last column is the expected value
    importance = pd.Series(np.abs(contributions).mean(axis=0), index=booster.feature_name())
    return (importance / importance.sum()).sort_values(ascending=False)


def shap_sample_stability(booster: lgb.Booster, X_population: pd.DataFrame, n_samples: int,
                          sample_size: int, ks: list[int], seed: int) -> pd.DataFrame:
    """Jaccard stability of the SHAP top-k sets over independent training samples."""
    rankings = []
    for i in range(n_samples):
        rng = np.random.default_rng(seed + 1 + i)
        rows = rng.choice(len(X_population), size=min(sample_size, len(X_population)), replace=False)
        rankings.append(shap_importance(booster, X_population.iloc[rows]))
    rows_out = []
    for k in ks:
        mean, sd = mean_pairwise_jaccard(rankings, k)
        rows_out.append({"k": k, "mean_jaccard": mean, "sd_jaccard": sd})
    return pd.DataFrame(rows_out)


def expected_random_jaccard(k: int, n: int) -> float:
    """Expected Jaccard similarity of two independent random k-subsets of n items (approximately).

    E|A and B| = k^2 / n, so J is about (k^2/n) / (2k - k^2/n) = k / (2n - k).
    """
    return k / (2 * n - k)


def ranking_overlap(first: pd.Series, second: pd.Series, ks: list[int]) -> tuple[pd.DataFrame, float]:
    """Top-k Jaccard similarity of two rankings, with the random expectation, and Spearman correlation.

    Both series are indexed by variable name and sorted in descending order of importance.
    """
    common = first.index.intersection(second.index)
    first, second = first.loc[common].sort_values(ascending=False), second.loc[common].sort_values(ascending=False)
    rows = []
    for k in ks:
        top_a, top_b = set(first.index[:k]), set(second.index[:k])
        rows.append({"k": k, "jaccard": jaccard(top_a, top_b), "shared": len(top_a & top_b),
                     "random_expectation": expected_random_jaccard(k, len(common))})
    rho = spearmanr(first.loc[common].values, second.loc[common].values).correlation
    return pd.DataFrame(rows), float(rho)
