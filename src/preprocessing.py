"""Preprocessing learned on the training period and applied unchanged to later periods.

The Preprocessor decides which variables enter the model and how categorical
variables are represented. Every decision is based on training-period data
only; validation and test data are transformed with the stored rules.

Representation used for LightGBM:
    numerical variables          kept as float32, missing values left as NaN
                                 (LightGBM handles missing values natively)
    low-cardinality categoricals native LightGBM categoricals, with the levels
                                 seen in training; unseen levels become NaN
    high-cardinality categoricals frequency encoding: share of training
                                 transactions with that value; unseen values get 0

Each original variable remains a single column, so feature selection and
feature importance are always expressed in terms of the original variables.

Options (compared in run_lgbm_variants.py):
    missing_threshold, drop_near_constant
        Variable filter. The original setting removed variables with more than
        80% missing values or a near-constant distribution. Both groups turned
        out to contain strong fraud signals (e.g. D7 is observed in 6% of
        transactions with a fraud rate of 14%; a rare value of V111 has a fraud
        rate of 47%), so the filter can be switched off. Truly constant
        variables (one value in training) are always removed.
    high_cardinality_threshold
        Categoricals with more training levels are frequency-encoded. None
        means that every categorical is a native LightGBM categorical.
    add_hour
        Adds the hour of the day derived from TransactionDT (relative to the
        unknown reference time). The daily cycle is real, but the clock time of
        an hour is not known.
"""

import pandas as pd

import config
from src.eda import variable_inventory


class Preprocessor:
    """Fit on the training period, then transform any period consistently."""

    def __init__(
        self,
        missing_threshold: float = config.MISSING_THRESHOLD,
        high_cardinality_threshold: int | None = config.HIGH_CARDINALITY_THRESHOLD,
        drop_near_constant: bool = config.DROP_NEAR_CONSTANT,
        add_hour: bool = config.ADD_HOUR_FEATURE,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.drop_near_constant = drop_near_constant
        self.high_cardinality_threshold = high_cardinality_threshold
        self.add_hour = add_hour
        self.features: list[str] = []
        self.native_categoricals: list[str] = []
        self.frequency_encoded: list[str] = []
        self.category_levels: dict[str, pd.Index] = {}
        self.frequency_maps: dict[str, pd.Series] = {}
        self.inventory: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        """Learn the candidate feature set and the categorical encodings."""
        if set(train["period"].astype(str).unique()) != {"train"}:
            raise ValueError("The preprocessor must be fitted on training-period rows only.")

        inventory = variable_inventory(train)
        keep = (inventory["missing_rate_train"] <= self.missing_threshold) & (inventory["n_unique_train"] > 1)
        if self.drop_near_constant:
            keep &= ~inventory["near_constant"]
        self.inventory = inventory.assign(selected=keep)
        selected = inventory[keep]
        self.features = selected["variable"].tolist()

        categorical = selected[selected["role"] == "categorical"]
        if self.high_cardinality_threshold is None:
            high = pd.Series(False, index=categorical.index)
        else:
            high = categorical["n_unique_train"] > self.high_cardinality_threshold
        self.frequency_encoded = categorical.loc[high, "variable"].tolist()
        self.native_categoricals = categorical.loc[~high, "variable"].tolist()

        for col in self.native_categoricals:
            self.category_levels[col] = pd.Index(train[col].dropna().unique()).sort_values()
        for col in self.frequency_encoded:
            self.frequency_maps[col] = train[col].value_counts(normalize=True, dropna=True)
        if self.add_hour:
            self.features = [*self.features, "hour"]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the model input matrix for any period."""
        if not self.features:
            raise RuntimeError("Call fit() before transform().")

        columns = {}
        for col in self.features:
            if col == "hour" and self.add_hour:
                columns[col] = ((df[config.TIME_COLUMN] % config.SECONDS_PER_DAY) // 3600).astype("float32")
                continue
            values = df[col]
            if col in self.native_categoricals:
                # Values not seen in training become NaN instead of a new level.
                levels = self.category_levels[col]
                values = values.astype(object).where(values.isin(levels))
                columns[col] = pd.Categorical(values, categories=levels)
            elif col in self.frequency_encoded:
                encoded = values.astype(object).map(self.frequency_maps[col]).astype("float32")
                # Observed but unseen values receive frequency 0; missing values stay NaN.
                encoded[values.notna() & encoded.isna()] = 0.0
                columns[col] = encoded
            else:
                columns[col] = values.astype("float32")
        return pd.DataFrame(columns, index=df.index)

    def summary(self) -> pd.DataFrame:
        """Counts of variables by treatment, for reporting."""
        inventory = self.inventory
        constant = inventory["n_unique_train"] <= 1
        near_constant = inventory["near_constant"] & ~constant if self.drop_near_constant else constant & False
        too_sparse = (inventory["missing_rate_train"] > self.missing_threshold) & ~constant & ~near_constant
        derived = 1 if self.add_hour else 0
        numerical = len(self.features) - len(self.native_categoricals) - len(self.frequency_encoded)
        rows = [
            ("Predictor variables before filtering", len(inventory)),
            ("Removed: constant in training", int(constant.sum())),
            ("Removed: near-constant", int(near_constant.sum())),
            ("Removed: missing rate above threshold", int(too_sparse.sum())),
            ("Added: hour of day", derived),
            ("Model input variables", len(self.features)),
            ("  numerical", numerical),
            ("  categorical, native LightGBM encoding", len(self.native_categoricals)),
            ("  categorical, frequency encoding", len(self.frequency_encoded)),
        ]
        return pd.DataFrame(rows, columns=["item", "count"])
