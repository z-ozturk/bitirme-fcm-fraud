"""Compare the approximate and the exact upper bound on the FCM fuzzifier m.

The analysis scripts set the m grids from fuzzifier_upper_bound(), which uses
the trace-normalised covariance matrix. Yu, Cheng and Huang (2004) define the
bound with each deviation from the mean scaled to unit length
(fuzzifier_upper_bound_yu()). This script recomputes both on exactly the same
inputs as run_fcm_selection.py (global FCM: 50 000-transaction training sample
and the whole training period) and run_fcm_family.py (fitting sample of each
product family), so that the values reported in the report can be checked.

Usage:
    python run_fuzzifier_bound_check.py
Writes outputs/tables/fuzzifier_bound_check.csv.
"""

import numpy as np
import pandas as pd

import config
from src.data import load_dataset
from src.fcm_preprocessing import FCMPreprocessor
from src.preprocessing import Preprocessor
from src.weighted_fcm import fuzzifier_upper_bound, fuzzifier_upper_bound_yu

FAMILIES = {"W": ["W"], "other": ["C", "H", "R", "S"]}
PRODUCT_COLUMN = "ProductCD"


def bounds(name: str, X: np.ndarray) -> dict:
    """Both bounds for one input matrix."""
    return {"input": name, "rows": X.shape[0], "columns": X.shape[1],
            "approximate_bound": fuzzifier_upper_bound(X), "exact_bound_yu": fuzzifier_upper_bound_yu(X)}


def main() -> None:
    df = load_dataset()
    train, valid = df[df["period"] == "train"], df[df["period"] == "validation"]
    del df
    candidates = Preprocessor().fit(train).features
    rows = []

    # Global FCM: same preprocessor and random draws as run_fcm_selection.py.
    fcm_pre = FCMPreprocessor().fit(train, candidates, config.CATEGORICAL_COLUMNS)
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows.append(bounds("global, training sample",
                       fcm_pre.transform(train.iloc[rng.choice(len(train), config.FCM_SAMPLE_SIZE, replace=False)])))
    rows.append(bounds("global, whole training period", fcm_pre.transform(train)))

    # Product families: same random draws as run_fcm_family.py.
    rng = np.random.default_rng(config.RANDOM_SEED)
    for family, products in FAMILIES.items():
        fam_train = train[train[PRODUCT_COLUMN].isin(products)]
        fam_valid = valid[valid[PRODUCT_COLUMN].isin(products)]
        pre = FCMPreprocessor().fit(fam_train, candidates, config.CATEGORICAL_COLUMNS)
        n_fit = min(config.FCM_SAMPLE_SIZE, len(fam_train))
        X_fit = pre.transform(fam_train.iloc[rng.choice(len(fam_train), n_fit, replace=False)])
        rng.choice(len(fam_valid), min(config.FCM_SAMPLE_SIZE, len(fam_valid)), replace=False)  # validation draw
        rows.append(bounds(f"family {family}, training sample", X_fit))

    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="{:.4f}".format))
    path = config.TABLE_DIR / "fuzzifier_bound_check.csv"
    table.to_csv(path, index=False)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
