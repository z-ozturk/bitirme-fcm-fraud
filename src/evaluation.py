"""Uncertainty of test-period metrics: paired bootstrap over whole days.

Transactions of the same day are not independent (fraud often comes in bursts
from the same cards and devices on the same day), so resampling single
transactions would understate the uncertainty. The bootstrap therefore
resamples whole days with replacement (a block bootstrap with one-day blocks;
Künsch 1989) and recomputes every metric on the resampled days. All models are
scored on the same resampled days in each replicate, so the differences
between two models are paired.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def day_bootstrap_indices(days: np.ndarray, n_resamples: int, seed: int):
    """Yield row-index arrays, one per replicate, built from days drawn with replacement."""
    unique_days = np.unique(days)
    rows_by_day = [np.flatnonzero(days == day) for day in unique_days]
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        drawn = rng.integers(0, len(unique_days), size=len(unique_days))
        yield np.concatenate([rows_by_day[i] for i in drawn])


def bootstrap_average_precision(y: np.ndarray, scores: dict[str, np.ndarray], days: np.ndarray,
                                n_resamples: int, seed: int) -> pd.DataFrame:
    """Average precision of each model in each replicate (rows: replicates, columns: models)."""
    rows = []
    for index in day_bootstrap_indices(days, n_resamples, seed):
        y_b = y[index]
        if y_b.sum() == 0:
            continue
        rows.append({name: average_precision_score(y_b, s[index]) for name, s in scores.items()})
    return pd.DataFrame(rows)


def summarise(replicates: pd.DataFrame, point: dict[str, float], level: float = 0.95) -> pd.DataFrame:
    """Point estimate and percentile interval of each model's average precision."""
    alpha = (1 - level) / 2
    return pd.DataFrame({
        "model": list(point),
        "average_precision": [point[m] for m in point],
        "ci_low": [replicates[m].quantile(alpha) for m in point],
        "ci_high": [replicates[m].quantile(1 - alpha) for m in point],
    })


def paired_differences(replicates: pd.DataFrame, point: dict[str, float], pairs: list[tuple[str, str]],
                       level: float = 0.95) -> pd.DataFrame:
    """Difference in average precision (first minus second) with a percentile interval.

    share_positive is the share of replicates in which the first model is
    better; an interval that excludes 0 indicates a difference larger than the
    day-to-day variation of the test period.
    """
    alpha = (1 - level) / 2
    rows = []
    for a, b in pairs:
        diff = replicates[a] - replicates[b]
        rows.append({"model": a, "compared_with": b, "difference": point[a] - point[b],
                     "ci_low": diff.quantile(alpha), "ci_high": diff.quantile(1 - alpha),
                     "share_positive": float((diff > 0).mean()),
                     "excludes_zero": bool(diff.quantile(alpha) > 0 or diff.quantile(1 - alpha) < 0)})
    return pd.DataFrame(rows)
