"""Unit tests for src.fcm_preprocessing on a small synthetic frame.

Run from the project root:
    python -m pytest tests -q
"""

import numpy as np
import pandas as pd
import pytest

from src.fcm_preprocessing import FCMPreprocessor


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    n = 1_000
    train = pd.DataFrame(
        {
            "period": "train",
            "amount": np.where(rng.random(n) < 0.3, np.nan, rng.lognormal(3, 1, n)),
            "low_cat": pd.Categorical(rng.choice(["A", "B", "C", None], n, p=[0.5, 0.3, 0.1, 0.1])),
            "high_cat": rng.choice(np.arange(50).astype(float), n),       # numeric codes, 50 levels
            "constant": 1.0,
        }
    )
    later = pd.DataFrame(
        {
            "period": "validation",
            "amount": [np.nan, 10.0, 20.0],
            "low_cat": pd.Categorical(["A", "Z", None]),                 # "Z" was not seen in training
            "high_cat": [1.0, 999.0, np.nan],                            # 999 was not seen in training
            "constant": [1.0, 1.0, 1.0],
        }
    )
    return train, later


def fitted(train, missing="median"):
    return FCMPreprocessor(one_hot_max_levels=10, missing=missing, pattern_indicators=False,
                           min_minority_rate=0.0).fit(
        train, features=["amount", "low_cat", "high_cat", "constant"], categorical=["low_cat", "high_cat"]
    )


def test_variable_roles(frames):
    pre = fitted(frames[0])
    assert pre.numerical == ["amount", "constant"]
    assert pre.one_hot == ["low_cat"]
    assert pre.frequency_encoded == ["high_cat"]


def test_constant_column_is_dropped(frames):
    pre = fitted(frames[0])
    assert "constant" not in pre.columns


def test_training_matrix_is_standardised_and_complete(frames):
    train, _ = frames
    X = fitted(train).transform(train)
    assert not np.isnan(X).any()
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(X.std(axis=0), 1, atol=1e-4)


def test_unseen_values_are_handled_like_the_lightgbm_pipeline(frames):
    train, later = frames
    pre = fitted(train)
    X = pd.DataFrame(pre.transform(later), columns=pre.columns)
    # Unseen category "Z" is treated exactly like a missing value.
    assert np.allclose(X.loc[1, [c for c in X if c.startswith("low_cat")]],
                       X.loc[2, [c for c in X if c.startswith("low_cat")]])
    # Unseen code 999 gets raw frequency 0, i.e. the smallest possible scaled value.
    raw_zero = (0.0 - pre.means["high_cat"]) / pre.stds["high_cat"]
    assert X.loc[1, "high_cat"] == pytest.approx(raw_zero, rel=1e-5)
    # Missing amount is replaced by the training median.
    median_scaled = (pre.medians["amount"] - pre.means["amount"]) / pre.stds["amount"]
    assert X.loc[0, "amount"] == pytest.approx(median_scaled, rel=1e-5)


def test_later_periods_do_not_change_fitted_statistics(frames):
    train, later = frames
    pre = fitted(train)
    means_before = pre.means.copy()
    pre.transform(later)
    pd.testing.assert_series_equal(pre.means, means_before)


# ----------------------------------------------------------------------
# missing="keep": missing values stay NaN for the partial distance strategy
# ----------------------------------------------------------------------

def test_keep_mode_has_no_missing_level_columns(frames):
    pre = fitted(frames[0], missing="keep")
    assert not any("__missing__" in col for col in pre.columns)
    assert [c for c in pre.columns if c.startswith("low_cat")] == ["low_cat==A", "low_cat==B", "low_cat==C"]


def test_keep_mode_leaves_missing_values_missing(frames):
    train, later = frames
    pre = fitted(train, missing="keep")
    X = pd.DataFrame(pre.transform(later), columns=pre.columns)
    assert np.isnan(X.loc[0, "amount"])                                   # missing number
    assert X.loc[1, [c for c in X if c.startswith("low_cat")]].isna().all()  # unseen level "Z"
    assert X.loc[2, [c for c in X if c.startswith("low_cat")]].isna().all()  # missing level
    assert np.isnan(X.loc[2, "high_cat"])                                  # missing code
    assert not np.isnan(X.loc[1, "high_cat"])                              # unseen code -> frequency 0


def test_keep_mode_standardises_observed_values(frames):
    train, _ = frames
    X = fitted(train, missing="keep").transform(train)
    np.testing.assert_allclose(np.nanmean(X, axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(np.nanstd(X, axis=0), 1, atol=1e-4)


def test_invalid_missing_mode_is_rejected():
    with pytest.raises(ValueError):
        FCMPreprocessor(missing="drop")


def test_variable_weights_average_one_hot_columns(frames):
    pre = fitted(frames[0])
    weights = np.ones(len(pre.columns))
    weights[[i for i, c in enumerate(pre.columns) if c.startswith("low_cat")]] = 3.0
    by_variable = pre.variable_weights(weights)
    assert set(by_variable.index) == {"amount", "low_cat", "high_cat"}
    assert by_variable.sum() == pytest.approx(1.0)
    # low_cat has four indicator columns of weight 3; its mean weight is 3, not 12.
    assert by_variable["low_cat"] == pytest.approx(3 / 5)


def test_pattern_indicators_group_and_merge():
    rng = np.random.default_rng(1)
    n = 2_000
    block = rng.random(n) < 0.7                       # e.g. identity table absent
    other = rng.random(n) < 0.2
    train = pd.DataFrame({
        "period": "train",
        "a": np.where(block, np.nan, rng.normal(size=n)),
        "b": np.where(block, np.nan, rng.normal(size=n)),               # same mask as a
        "c": np.where(block | (np.arange(n) < 5), np.nan, rng.normal(size=n)),  # almost the same mask
        "d": np.where(other, np.nan, rng.normal(size=n)),               # independent pattern
        "e": np.where(np.arange(n) == 0, np.nan, rng.normal(size=n)),   # too rare
        "f": rng.normal(size=n),                                        # never missing
        "g": np.nan,                                                    # always missing
    })
    pre = FCMPreprocessor(missing="keep", pattern_indicators=True, pattern_merge_corr=0.95,
                          pattern_min_rate=0.001).fit(train, list("abcdefg"), [])
    assert pre.patterns == [[["a", "b"], ["c"]], [["d"]]]
    X = pre.transform(train)
    names = [c for c in pre.columns if c.startswith("missing_pattern_")]
    assert names == ["missing_pattern_1", "missing_pattern_2"]
    assert not np.isnan(X[:, [pre.columns.index(c) for c in names]]).any()
    weights = np.ones(len(pre.columns))
    assert set(pre.variable_weights(weights).index) == set("abcdef")
    table = pre.pattern_weights(weights)
    assert list(table["n_variables"]) == [3, 1]


def test_pattern_indicators_off_with_median():
    train = pd.DataFrame({"period": "train", "a": [1.0, np.nan, 3.0, np.nan] * 100})
    pre = FCMPreprocessor(missing="median", pattern_indicators=True).fit(train, ["a"], [])
    assert pre.patterns == [] and not any(c.startswith("missing_pattern_") for c in pre.columns)


def test_hour_is_derived_from_time():
    train = pd.DataFrame({"period": "train", "TransactionDT": [0, 3600, 7200 + 5, 86400 + 3600 * 23]})
    pre = FCMPreprocessor(pattern_indicators=False).fit(train, ["hour"], [])
    assert pre.medians["hour"] == pytest.approx(1.5)


def test_sparse_near_constant_variables_are_left_out():
    n = 10_000
    rare = np.zeros(n)
    rare[:5] = 1.0                                   # 5 rare values: below 0.1% of rows
    enough = np.zeros(n)
    enough[:50] = 1.0                                # 50 rare values: kept
    train = pd.DataFrame({"period": "train", "rare": rare, "enough": enough,
                          "x": np.random.default_rng(0).normal(size=n)})
    pre = FCMPreprocessor(pattern_indicators=False, min_minority_rate=0.001).fit(train, ["rare", "enough", "x"], [])
    assert pre.excluded_sparse == ["rare"]
    assert "rare" not in pre.columns and "enough" in pre.columns
