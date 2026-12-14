"""Loading the IEEE-CIS training data and building the chronological split.

The raw CSV files are read directly from the Kaggle archive, converted to compact
data types and cached as Parquet. The Kaggle test files are not used because
their labels are not public; all experiments use the labelled training files.
"""

import zipfile

import numpy as np
import pandas as pd

import config

TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"


def _read_csv_from_zip(archive: zipfile.ZipFile, member: str) -> pd.DataFrame:
    """Read one CSV from the archive using memory-efficient data types.

    Numeric columns are stored as float32 (the precision of the original values
    is well below float32 resolution) and text columns as pandas categoricals.
    """
    with archive.open(member) as handle:
        header = pd.read_csv(handle, nrows=0).columns
    with archive.open(member) as handle:
        sample = pd.read_csv(handle, nrows=5_000)

    text_columns = set(sample.select_dtypes(include=["object", "string"]).columns)
    dtypes = {col: ("category" if col in text_columns else "float32") for col in header}
    dtypes[config.ID_COLUMN] = "int32"
    if config.TARGET_COLUMN in dtypes:
        dtypes[config.TARGET_COLUMN] = "int8"
    if config.TIME_COLUMN in dtypes:
        dtypes[config.TIME_COLUMN] = "int32"

    with archive.open(member) as handle:
        return pd.read_csv(handle, dtype=dtypes)


def load_raw_tables(use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the transaction and identity tables of the labelled training data."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    transaction_cache = config.CACHE_DIR / "train_transaction.parquet"
    identity_cache = config.CACHE_DIR / "train_identity.parquet"

    if use_cache and transaction_cache.exists() and identity_cache.exists():
        return pd.read_parquet(transaction_cache), pd.read_parquet(identity_cache)

    if not config.RAW_ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Kaggle archive not found at {config.RAW_ZIP_PATH}. "
            "Download it from the competition page and place it in the data folder."
        )

    with zipfile.ZipFile(config.RAW_ZIP_PATH) as archive:
        transactions = _read_csv_from_zip(archive, TRANSACTION_FILE)
        identity = _read_csv_from_zip(archive, IDENTITY_FILE)

    transactions.to_parquet(transaction_cache)
    identity.to_parquet(identity_cache)
    return transactions, identity


def merge_tables(transactions: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """Left-join identity information onto transactions.

    Identity data exist only for a subset of transactions; for the remaining
    rows the identity columns are missing. A boolean column records which rows
    had an identity record.
    """
    merged = transactions.merge(identity, on=config.ID_COLUMN, how="left", validate="one_to_one")
    has_identity = merged[config.ID_COLUMN].isin(identity[config.ID_COLUMN]).rename("has_identity")
    # Concatenating builds a new frame in one step; inserting a column into a frame
    # with several hundred columns triggers a fragmentation warning in pandas.
    return pd.concat([merged, has_identity], axis=1)


def predictor_columns(df: pd.DataFrame) -> list[str]:
    """Columns that are candidate model inputs.

    Excludes the row identifier, the target, the time column (used only to
    split the data) and helper columns created in this project.
    """
    excluded = {config.ID_COLUMN, config.TARGET_COLUMN, config.TIME_COLUMN, "has_identity", "day", "period"}
    return [col for col in df.columns if col not in excluded]


def add_chronological_split(df: pd.DataFrame) -> pd.DataFrame:
    """Add a day index and assign each transaction to train, validation or test.

    The boundary days are the first days at which the cumulative share of
    transactions reaches TRAIN_SHARE and TRAIN_SHARE + VALIDATION_SHARE.
    Splitting on whole days keeps every calendar day in a single period.
    """
    df = df.copy()
    df["day"] = (df[config.TIME_COLUMN] // config.SECONDS_PER_DAY).astype("int16")

    cumulative_share = df["day"].value_counts().sort_index().cumsum() / len(df)
    last_train_day = cumulative_share.index[np.argmax(cumulative_share.values >= config.TRAIN_SHARE)]
    last_validation_day = cumulative_share.index[
        np.argmax(cumulative_share.values >= config.TRAIN_SHARE + config.VALIDATION_SHARE)
    ]

    df["period"] = np.select(
        [df["day"] <= last_train_day, df["day"] <= last_validation_day],
        ["train", "validation"],
        default="test",
    )
    df["period"] = pd.Categorical(df["period"], categories=config.PERIOD_ORDER, ordered=True)
    return df


def load_dataset() -> pd.DataFrame:
    """Load, merge and split the labelled data in a single call."""
    transactions, identity = load_raw_tables()
    return add_chronological_split(merge_tables(transactions, identity))
