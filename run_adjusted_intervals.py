"""Multiple-comparison adjusted intervals for the paired test differences.

Usage (from the project root, after run_test_evaluation.py):
    python run_adjusted_intervals.py

run_test_evaluation.py reports a 95% day-block bootstrap interval for each of
the paired comparisons. With several comparisons, some intervals would
exclude 0 by chance even if no model differed. This script widens each
interval with the Bonferroni correction (level 1 - 0.05 / number of
comparisons) using the bootstrap replicates saved by run_test_evaluation.py.
It does not score the test period again.

The by-product differences are not adjusted: they are reported as an
exploratory breakdown (25 comparisons), and single intervals that only just
exclude 0 there should not be read as findings.

Output: outputs/tables/test_paired_differences_adjusted.csv
"""

import pandas as pd

import config


def main() -> None:
    replicates = pd.read_csv(config.TABLE_DIR / "test_bootstrap_replicates.csv")
    pairs = pd.read_csv(config.TABLE_DIR / "test_paired_differences.csv")
    alpha = (1 - config.BOOTSTRAP_LEVEL) / len(pairs)
    rows = []
    for pair in pairs.itertuples():
        diff = replicates[pair.model] - replicates[pair.compared_with]
        low, high = diff.quantile(alpha / 2), diff.quantile(1 - alpha / 2)
        rows.append({"label": pair.label, "compared_label": pair.compared_label, "difference": pair.difference,
                     "ci_low": pair.ci_low, "ci_high": pair.ci_high, "excludes_zero": pair.excludes_zero,
                     "adjusted_level": 1 - alpha, "adjusted_ci_low": low, "adjusted_ci_high": high,
                     "adjusted_excludes_zero": bool(low > 0 or high < 0)})
    table = pd.DataFrame(rows)
    print(f"{len(replicates)} replicates, {len(pairs)} comparisons, Bonferroni level {1 - alpha:.4f}")
    print(table.drop(columns="adjusted_level").to_string(index=False, float_format="{:+.4f}".format))
    table.to_csv(config.TABLE_DIR / "test_paired_differences_adjusted.csv", index=False)


if __name__ == "__main__":
    main()
