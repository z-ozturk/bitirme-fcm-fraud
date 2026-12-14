"""Numerical input matrix for fuzzy c-means, learned on the training period.

FCM measures squared Euclidean distances, so every input must be a number and
no value may be missing. This module turns the candidate variables chosen by
src.preprocessing.Preprocessor into such a matrix. All statistics (medians,
category levels, frequencies, means and standard deviations) are learned on
the training period and applied unchanged to the validation and test periods.

Missing values (argument `missing`):
    "keep" (default)
        Missing values stay missing (NaN) and are left out of every distance
        and sum by the partial distance strategy in src.weighted_fcm
        (Hathaway and Bezdek, 2001). Missingness is not encoded as a value.
    "median"
        The representation of the approved proposal, kept for comparison:
        numerical missing values are replaced by the training median, a missing
        categorical value is its own one-hot level, and a missing
        frequency-encoded value gets the training share of missing values.
        On this data set the encoded missingness pattern (the identity table is
        missing for about three quarters of the transactions) dominated the
        clustering, which is why "keep" became the default.

Missingness pattern indicators (argument `pattern_indicators`, only with
missing="keep"):
    With partial distances, missingness itself carries no information into the
    distance. But whether a value is recorded is informative in this data (for
    example, D7 is recorded for 6% of transactions, whose fraud rate is 14%).
    Many variables share one pattern (46 V variables are missing in exactly the
    same transactions), so one indicator per variable would repeat the same
    bit dozens of times, which was the problem with median imputation. Instead:
      1. variables missing in exactly the same training transactions form a
         pattern;
      2. patterns missing in fewer than `pattern_min_rate` of the training
         transactions, or in all but that share, are left out;
      3. patterns whose indicators correlate at |r| >= `pattern_merge_corr`
         are merged by complete-linkage clustering;
      4. each merged group gives one column: the share of its patterns that
         are missing in the transaction (0 or 1 for almost every row).
    The indicators take part in the clustering and receive weights, but they
    are not variables of the data set: variable_weights() ranks the original
    variables only, and pattern_weights() reports the indicators.

Sparse variables (argument `min_minority_rate`):
    A variable whose values other than its most frequent one occur in fewer
    than this share of the fitted rows is left out of the FCM input
    (excluded_sparse). With partial distances such a variable can show zero
    dispersion in a cluster where it is observed only in its few rare-valued
    rows, which gives it the largest weight on the evidence of a handful of
    transactions. Its missingness still enters the pattern indicators.

Representation:
    numerical variables
        Kept as they are (or median-imputed, see above). The derived variable
        "hour" is computed from TransactionDT, as in src.preprocessing.
    categorical variables with at most FCM_ONE_HOT_MAX_LEVELS training levels
        One-hot encoded over the levels seen in training. A value not seen in
        training is treated as missing, as in the LightGBM pipeline.
    categorical variables with more training levels
        Frequency encoding: the share of training transactions with the same
        value; a value not seen in training gets frequency 0.

Scaling:
    After encoding, every column is standardised to zero mean and unit variance
    over its observed training values. This matters for feature-weighted FCM: a weight is
    derived from a column's within-cluster dispersion, so columns must start
    from the same total variance. Otherwise a 0/1 indicator (variance at most
    0.25) would look more compact than a standardised numerical column only
    because of its scale. Columns whose observed training values are constant
are dropped.

Every output column records the original variable it comes from, so that
column weights can be aggregated back to one weight per original variable.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import config

MISSING_LEVEL = "__missing__"
PATTERN_PREFIX = "missing_pattern_"


def _values(df: pd.DataFrame, col: str) -> pd.Series:
    """A column of df, or the derived hour of the day."""
    if col == "hour" and col not in df.columns:
        return ((df[config.TIME_COLUMN] % config.SECONDS_PER_DAY) // 3600).astype("float64")
    return df[col]


class FCMPreprocessor:
    """Fit on the training period, then transform any period consistently."""

    def __init__(
        self,
        one_hot_max_levels: int = config.FCM_ONE_HOT_MAX_LEVELS,
        missing: str = "keep",
        pattern_indicators: bool = config.FCM_PATTERN_INDICATORS,
        pattern_merge_corr: float = config.FCM_PATTERN_MERGE_CORR,
        pattern_min_rate: float = config.FCM_PATTERN_MIN_RATE,
        min_minority_rate: float = config.FCM_MIN_MINORITY_RATE,
    ) -> None:
        if missing not in ("keep", "median"):
            raise ValueError('missing must be "keep" or "median".')
        self.one_hot_max_levels = one_hot_max_levels
        self.missing = missing
        self.pattern_indicators = pattern_indicators and missing == "keep"
        self.pattern_merge_corr = pattern_merge_corr
        self.pattern_min_rate = pattern_min_rate
        self.patterns: list[list[list[str]]] = []      # merged group -> patterns -> variables
        self.min_minority_rate = min_minority_rate
        self.excluded_sparse: list[str] = []            # too few values other than the mode
        self.numerical: list[str] = []
        self.one_hot: list[str] = []
        self.frequency_encoded: list[str] = []
        self.medians: dict[str, float] = {}
        self.levels: dict[str, list] = {}
        self.frequency_maps: dict[str, pd.Series] = {}
        self.missing_shares: dict[str, float] = {}
        self.columns: list[str] = []
        self.column_variable: dict[str, str] = {}
        self.means: pd.Series | None = None
        self.stds: pd.Series | None = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, features: list[str], categorical: list[str]) -> "FCMPreprocessor":
        """Learn the encodings and scaling from training-period rows.

        Args:
            train: training-period rows only.
            features: candidate variables (e.g. Preprocessor.features).
            categorical: variables that are categorical by the provider's definition.
        """
        if "period" in train.columns and set(train["period"].astype(str).unique()) != {"train"}:
            raise ValueError("The FCM preprocessor must be fitted on training-period rows only.")

        categorical = set(categorical)
        min_minority = self.min_minority_rate * len(train)
        for col in features:
            values = _values(train, col)
            observed_values = values.dropna()
            mode_count = observed_values.value_counts().iloc[0] if len(observed_values) else 0
            if len(observed_values) - mode_count < min_minority:
                self.excluded_sparse.append(col)
                continue
            if col not in categorical:
                self.numerical.append(col)
                # An always-missing column has no median; it is dropped below as constant.
                self.medians[col] = float(values.median()) if values.notna().any() else np.nan
                continue
            observed = values.dropna()
            if observed.nunique() <= self.one_hot_max_levels:
                self.one_hot.append(col)
                self.levels[col] = sorted(observed.unique().tolist(), key=str)
            else:
                self.frequency_encoded.append(col)
                self.frequency_maps[col] = observed.value_counts() / len(train)
                self.missing_shares[col] = float(values.isna().mean())
        if self.pattern_indicators:
            self.patterns = self._find_patterns(train, features)

        # Statistics are computed one column at a time to keep memory low.
        means, stds = {}, {}
        for name, values in self._encoded_columns(train):
            observed = values[~np.isnan(values)]
            std = float(observed.std()) if len(observed) else 0.0
            if std > 0:                                  # constant columns are dropped
                means[name], stds[name] = float(observed.mean()), std
        self.columns = list(means)
        self.means = pd.Series(means)
        self.stds = pd.Series(stds)
        self.column_variable = {col: self._source_variable(col) for col in self.columns}
        return self

    # ------------------------------------------------------------------
    # Transforming
    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Return the standardised float32 matrix (rows x self.columns).

        The matrix is filled one column at a time, so memory use stays close
        to the size of the output (about 0.5 GB for the whole training period).
        """
        if self.means is None:
            raise RuntimeError("Call fit() before transform().")
        position = {name: j for j, name in enumerate(self.columns)}
        out = np.zeros((len(df), len(self.columns)), dtype=np.float32)
        for name, values in self._encoded_columns(df):
            j = position.get(name)
            if j is not None:
                out[:, j] = (values - self.means[name]) / self.stds[name]
        return out

    def _find_patterns(self, train: pd.DataFrame, features: list[str]) -> list[list[list[str]]]:
        """Group variables by identical missingness, then merge near-identical patterns."""
        by_mask: dict[bytes, list[str]] = {}
        masks: dict[bytes, np.ndarray] = {}
        for col in features:
            mask = _values(train, col).isna().to_numpy()
            rate = mask.mean()
            if rate < self.pattern_min_rate or rate > 1 - self.pattern_min_rate:
                continue                      # (almost) never or always missing: no information
            key = np.packbits(mask).tobytes()
            by_mask.setdefault(key, []).append(col)
            masks[key] = mask
        keys = list(by_mask)
        if len(keys) < 2:
            return [[by_mask[k]] for k in keys]
        corr = np.corrcoef(np.column_stack([masks[k] for k in keys]).astype(np.float32), rowvar=False)
        distance = np.clip(1 - np.abs(corr), 0, None)
        distance = (distance + distance.T) / 2
        np.fill_diagonal(distance, 0)
        labels = fcluster(linkage(squareform(distance, checks=False), method="complete"),
                          t=1 - self.pattern_merge_corr, criterion="distance")
        groups: dict[int, list[list[str]]] = {}
        for key, label in zip(keys, labels):
            groups.setdefault(int(label), []).append(by_mask[key])
        # Largest groups first, for readable names.
        return sorted(groups.values(), key=lambda g: -sum(len(p) for p in g))

    def _encoded_columns(self, df: pd.DataFrame):
        """Yield (column name, encoded float64 values) without scaling; shared by fit() and transform()."""
        # Models saved before the "missing" option existed used median imputation.
        impute = getattr(self, "missing", "median") == "median"
        for i, group in enumerate(getattr(self, "patterns", [])):
            # One representative variable per pattern: all its variables share the mask.
            missing = np.column_stack([_values(df, pattern[0]).isna().to_numpy() for pattern in group])
            yield f"{PATTERN_PREFIX}{i + 1}", missing.mean(axis=1)
        for col in self.numerical:
            values = _values(df, col).astype("float64")
            yield col, (values.fillna(self.medians[col]) if impute else values).to_numpy()
        for col in self.one_hot:
            values = _values(df, col).astype(object)
            known = values.isin(self.levels[col]).to_numpy()
            values = values.to_numpy()
            if impute:
                # Missing values and levels not seen in training share one level.
                values = np.where(known, values, MISSING_LEVEL)
                for level in [*self.levels[col], MISSING_LEVEL]:
                    yield self._one_hot_name(col, level), (values == level).astype("float64")
            else:
                # Missing values and unseen levels leave every indicator missing.
                for level in self.levels[col]:
                    indicator = (values == level).astype("float64")
                    indicator[~known] = np.nan
                    yield self._one_hot_name(col, level), indicator
        for col in self.frequency_encoded:
            values = _values(df, col).astype(object)
            encoded = values.map(self.frequency_maps[col]).astype("float64")
            encoded[values.isna()] = self.missing_shares[col] if impute else np.nan
            encoded[values.notna() & encoded.isna()] = 0.0   # observed but unseen in training
            yield col, encoded.to_numpy()

    # ------------------------------------------------------------------
    # Column bookkeeping
    # ------------------------------------------------------------------
    @staticmethod
    def _one_hot_name(variable: str, level) -> str:
        return f"{variable}=={level}"

    def _source_variable(self, column: str) -> str:
        return column.split("==", 1)[0] if "==" in column else column

    def variable_weights(self, column_weights: np.ndarray) -> pd.Series:
        """Aggregate column weights to one weight per original variable.

        The weight of a one-hot encoded variable is the mean of the weights of
        its indicator columns, so the number of levels does not inflate it.
        Missingness pattern indicators are not original variables and are left
        out (see pattern_weights). The result is renormalised to sum to one
        and sorted in descending order.
        """
        weights = pd.Series(np.asarray(column_weights, dtype=float), index=self.columns)
        weights = weights[~weights.index.str.startswith(PATTERN_PREFIX)]
        by_variable = weights.groupby(pd.Series(self.column_variable)[weights.index]).mean()
        return (by_variable / by_variable.sum()).sort_values(ascending=False)

    def pattern_weights(self, column_weights: np.ndarray) -> pd.DataFrame:
        """Weights of the missingness pattern indicators, with the variables of each.

        "weight" is the share of the total weight of all columns, so it can be
        compared with the column weights of the variables; "rank_among_columns"
        places the indicator among all input columns.
        """
        weights = pd.Series(np.asarray(column_weights, dtype=float), index=self.columns)
        share = weights / weights.sum()
        rank = share.rank(ascending=False, method="min").astype(int)
        rows = []
        for i, group in enumerate(getattr(self, "patterns", [])):
            name = f"{PATTERN_PREFIX}{i + 1}"
            if name not in share.index:
                continue
            variables = [v for pattern in group for v in pattern]
            rows.append({"indicator": name, "weight": share[name], "rank_among_columns": rank[name],
                         "n_columns": len(self.columns), "n_patterns": len(group), "n_variables": len(variables),
                         "variables": " ".join(variables)})
        return pd.DataFrame(rows).sort_values("weight", ascending=False) if rows else pd.DataFrame(rows)

    def summary(self) -> pd.DataFrame:
        """Counts of variables and columns by treatment, for reporting."""
        one_hot_columns = sum(1 for col in self.columns if "==" in col)
        rows = [
            ("Input variables", len(self.numerical) + len(self.one_hot) + len(self.frequency_encoded)),
            (f"  numerical ({'median imputation' if self.missing == 'median' else 'missing values kept'})",
             len(self.numerical)),
            (f"  categorical, one-hot (<= {self.one_hot_max_levels} levels)", len(self.one_hot)),
            ("  categorical, frequency encoding", len(self.frequency_encoded)),
            ("Left out: too few values other than the mode", len(getattr(self, "excluded_sparse", []))),
            ("Output columns after encoding", len(self.columns)),
            ("  of which one-hot indicator columns", one_hot_columns),
            ("  of which missingness pattern indicators",
             sum(1 for col in self.columns if col.startswith(PATTERN_PREFIX))),
        ]
        return pd.DataFrame(rows, columns=["item", "count"])
