"""Fraud rates behind the preprocessing decisions (training and validation periods).

Usage (from the project root):
    python run_domain_checks.py

These descriptive checks motivated three decisions reported in the thesis:
keeping variables that are mostly missing or near-constant (their presence
or rare values carry fraud signal), adding the hour of the day, and keeping
missingness information in FCM. Only the training and validation periods are
used; the test period is not read.

Output: outputs/tables/domain_checks.csv
"""

import numpy as np
import pandas as pd

import config
from src.data import load_dataset


def rate(y: pd.Series) -> float:
    return float(y.mean()) if len(y) else np.nan


def main() -> None:
    df = load_dataset()
    df = df[df["period"].isin(["train", "validation"])]
    y_col = config.TARGET_COLUMN
    rows = []

    def add(check: str, period: str, group_a: str, a: pd.Series, group_b: str, b: pd.Series) -> None:
        rows.append({"check": check, "period": period,
                     "group_a": group_a, "transactions_a": len(a), "fraud_rate_a": rate(a),
                     "group_b": group_b, "transactions_b": len(b), "fraud_rate_b": rate(b)})

    for period in ["train", "validation"]:
        part = df[df["period"] == period]
        y = part[y_col]
        # Presence of mostly missing variables.
        for col in ["D7", "D12", "D13", "D14", "dist2", "R_emaildomain", "id_01"]:
            present = part[col].notna()
            add(f"{col} recorded", period, "recorded", y[present], "missing", y[~present])
        missing = part["addr1"].isna()
        add("addr1 missing", period, "missing", y[missing], "recorded", y[~missing])
        # Rare values of near-constant variables.
        for col in ["V111", "V117", "V113"]:
            values = part[col]
            mode = values.mode().iloc[0]
            rare = values.notna() & (values != mode)
            add(f"{col} value other than its mode", period, "other value", y[rare], "mode or missing", y[~rare])
        # Hour of the day (relative to the unknown reference time of TransactionDT).
        hour = (part[config.TIME_COLUMN] % config.SECONDS_PER_DAY) // 3600
        quiet = hour.between(7, 10)
        add("hour 7-10 (quietest hours)", period, "hours 7-10", y[quiet], "other hours", y[~quiet])
        # Product families.
        w = part["ProductCD"].astype(str) == "W"
        add("product family", period, "W", y[w], "C, H, R, S", y[~w])

    table = pd.DataFrame(rows)
    shown = table.copy()
    for col in ["fraud_rate_a", "fraud_rate_b"]:
        shown[col] = (100 * shown[col]).map("{:.1f}%".format)
    print(shown.to_string(index=False))
    table.to_csv(config.TABLE_DIR / "domain_checks.csv", index=False)


if __name__ == "__main__":
    main()
