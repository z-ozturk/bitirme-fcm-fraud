"""Descriptive analysis of the IEEE-CIS training data.

Dataset-level counts are computed on all labelled transactions, because they
describe the data set itself. Every statistic that could influence a modelling
decision (missing-value thresholds, near-constant variables, candidate feature
set, feature distributions) is computed on the training period only, so that
the validation and test periods do not leak into the design of the pipeline.
"""

import re

import pandas as pd

import config
from src.data import predictor_columns

# Feature groups as described by the data provider. The regular expressions are
# matched against column names in order; the first match defines the group.
FEATURE_GROUPS = [
    ("TransactionAmt", r"^TransactionAmt$"),
    ("ProductCD", r"^ProductCD$"),
    ("card", r"^card\d$"),
    ("addr", r"^addr\d$"),
    ("dist", r"^dist\d$"),
    ("email domain", r"^[PR]_emaildomain$"),
    ("C (counts)", r"^C\d+$"),
    ("D (time deltas)", r"^D\d+$"),
    ("M (match flags)", r"^M\d$"),
    ("V (Vesta features)", r"^V\d+$"),
    ("id (identity)", r"^id_\d+$"),
    ("Device", r"^Device(Type|Info)$"),
]


def feature_group(column: str) -> str:
    """Return the provider-defined feature group of a column."""
    for group, pattern in FEATURE_GROUPS:
        if re.match(pattern, column):
            return group
    return "other"


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Headline figures used to describe the data set."""
    predictors = predictor_columns(df)
    categorical = [col for col in predictors if col in config.CATEGORICAL_COLUMNS]
    stored_as_text = [col for col in predictors if isinstance(df[col].dtype, pd.CategoricalDtype)]
    numeric_coded_categorical = [col for col in categorical if col not in stored_as_text]
    missing_rate = df[predictors].isna().mean()
    span_days = (df[config.TIME_COLUMN].max() - df[config.TIME_COLUMN].min()) / config.SECONDS_PER_DAY

    rows = [
        ("Transactions", len(df)),
        ("Fraudulent transactions", int(df[config.TARGET_COLUMN].sum())),
        ("Fraud rate", df[config.TARGET_COLUMN].mean()),
        ("Transactions with identity record", int(df["has_identity"].sum())),
        ("Share with identity record", df["has_identity"].mean()),
        ("Fraud rate with identity record", df.loc[df["has_identity"], config.TARGET_COLUMN].mean()),
        ("Fraud rate without identity record", df.loc[~df["has_identity"], config.TARGET_COLUMN].mean()),
        ("Predictor variables", len(predictors)),
        ("Categorical variables (provider definition)", len(categorical)),
        ("  of which stored as text", len(categorical) - len(numeric_coded_categorical)),
        ("  of which stored as numeric codes", len(numeric_coded_categorical)),
        ("Numerical variables", len(predictors) - len(categorical)),
        ("Variables with any missing value", int((missing_rate > 0).sum())),
        ("Variables with missing rate > 50%", int((missing_rate > 0.50).sum())),
        ("Variables with missing rate > 80%", int((missing_rate > 0.80).sum())),
        ("Variables with missing rate > 90%", int((missing_rate > 0.90).sum())),
        ("Share of missing cells", float(df[predictors].isna().to_numpy().mean())),
        ("Time span (days)", span_days),
        ("Distinct days", int(df["day"].nunique())),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def numeric_coded_categoricals(df: pd.DataFrame) -> list[str]:
    """Categorical variables whose codes are stored as numbers in the CSV files."""
    return [
        col for col in config.CATEGORICAL_COLUMNS
        if col in df.columns and not isinstance(df[col].dtype, pd.CategoricalDtype)
    ]


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Size, date range and fraud rate of each chronological period."""
    summary = (
        df.groupby("period", observed=True)
        .agg(
            first_day=("day", "min"),
            last_day=("day", "max"),
            transactions=(config.TARGET_COLUMN, "size"),
            fraud_transactions=(config.TARGET_COLUMN, "sum"),
            fraud_rate=(config.TARGET_COLUMN, "mean"),
        )
        .reset_index()
    )
    summary["share_of_transactions"] = summary["transactions"] / len(df)
    return summary


def daily_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Number of transactions per day with its period label (no label information)."""
    return (
        df.groupby(["day", "period"], observed=True)
        .size()
        .rename("transactions")
        .reset_index()
    )


def weekly_fraud_rate(df: pd.DataFrame, periods: tuple[str, ...] = ("train", "validation")) -> pd.DataFrame:
    """Fraud rate per seven-day week for the selected periods.

    By default the test period is excluded so that label information from the
    test period is not inspected before the final evaluation. Weeks with fewer
    than half the median number of transactions (incomplete weeks at a period
    boundary) are dropped.
    """
    subset = df[df["period"].isin(periods)]
    week = (subset["day"] - df["day"].min()) // 7
    weekly = (
        subset.groupby(week)
        .agg(transactions=(config.TARGET_COLUMN, "size"), fraud_rate=(config.TARGET_COLUMN, "mean"))
        .rename_axis("week")
        .reset_index()
    )
    return weekly[weekly["transactions"] >= 0.5 * weekly["transactions"].median()]


def missing_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Missing rate of every predictor on the full data and on the training period."""
    predictors = predictor_columns(df)
    train = df[df["period"] == "train"]
    table = pd.DataFrame(
        {
            "variable": predictors,
            "group": [feature_group(col) for col in predictors],
            "missing_rate_all": df[predictors].isna().mean().values,
            "missing_rate_train": train[predictors].isna().mean().values,
        }
    )
    return table.sort_values("missing_rate_train", ascending=False, ignore_index=True)


def variable_inventory(df: pd.DataFrame) -> pd.DataFrame:
    """Per-variable profile computed on the training period only.

    Columns:
        role                 categorical or numerical (provider definition)
        stored_as            text or numeric code, as found in the CSV file
        missing_rate_train   share of missing values
        n_unique_train       number of distinct non-missing values
        top_value_share      share of the most frequent non-missing value
        near_constant        True if the variable is (almost) constant
    """
    train = df[df["period"] == "train"]
    records = []
    for col in predictor_columns(df):
        values = train[col]
        observed = values.dropna()
        top_share = observed.value_counts(normalize=True).iloc[0] if len(observed) else 1.0
        n_unique = int(observed.nunique())
        records.append(
            {
                "variable": col,
                "group": feature_group(col),
                "role": "categorical" if col in config.CATEGORICAL_COLUMNS else "numerical",
                "stored_as": "text" if isinstance(values.dtype, pd.CategoricalDtype) else "numeric",
                "missing_rate_train": float(values.isna().mean()),
                "n_unique_train": n_unique,
                "top_value_share": float(top_share),
                "near_constant": bool(n_unique <= 1 or top_share >= config.NEAR_CONSTANT_SHARE),
            }
        )
    return pd.DataFrame(records)


def candidate_set_sizes(inventory: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    """Number of candidate variables for each missing-rate threshold.

    A variable is a candidate if it is not near-constant and its training-period
    missing rate does not exceed the threshold.
    """
    usable = inventory[~inventory["near_constant"]]
    rows = []
    for threshold in thresholds:
        selected = usable[usable["missing_rate_train"] <= threshold]
        rows.append(
            {
                "missing_threshold": threshold,
                "candidates": len(selected),
                "categorical": int((selected["role"] == "categorical").sum()),
                "numerical": int((selected["role"] == "numerical").sum()),
            }
        )
    return pd.DataFrame(rows)


def fraud_rate_by_category(df: pd.DataFrame, column: str, period: str = "train") -> pd.DataFrame:
    """Transaction count and fraud rate for each level of a categorical variable."""
    subset = df[df["period"] == period]
    return (
        subset.groupby(column, observed=True)[config.TARGET_COLUMN]
        .agg(transactions="size", fraud_rate="mean")
        .reset_index()
        .sort_values("fraud_rate", ascending=False, ignore_index=True)
    )


# ---------------------------------------------------------------------------
# Display formatting (used for the Markdown summary and the table images)
# ---------------------------------------------------------------------------

def format_overview(overview: pd.DataFrame) -> pd.DataFrame:
    """Format counts as integers and rates as percentages for display."""
    formatted = overview.copy()
    formatted["value"] = [
        f"{value:.2%}" if metric.startswith(("Fraud rate", "Share"))
        else (f"{value:.1f}" if metric.startswith("Time span") else f"{int(value):,}")
        for metric, value in zip(overview["metric"], overview["value"])
    ]
    return formatted


def format_split(split: pd.DataFrame) -> pd.DataFrame:
    """Readable version of the chronological split table."""
    return pd.DataFrame(
        {
            "Period": split["period"].astype(str).str.capitalize(),
            "Days": [f"{a}-{b}" for a, b in zip(split["first_day"], split["last_day"])],
            "Transactions": split["transactions"].map("{:,}".format),
            "Share": split["share_of_transactions"].map("{:.1%}".format),
            "Fraud transactions": split["fraud_transactions"].map("{:,}".format),
            "Fraud rate": split["fraud_rate"].map("{:.2%}".format),
        }
    )


def format_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """Readable version of the candidate set size table."""
    return pd.DataFrame(
        {
            "Missing-rate threshold": candidates["missing_threshold"].map("{:.0%}".format),
            "Candidate variables": candidates["candidates"],
            "Categorical": candidates["categorical"],
            "Numerical": candidates["numerical"],
        }
    )
