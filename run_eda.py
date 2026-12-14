"""Run the exploratory data analysis and write all tables and figures.

Usage (from the project root):
    python run_eda.py

Inputs:  data/ieee-fraud-detection.zip (downloaded from Kaggle)
Outputs: outputs/tables/*.csv, outputs/eda_summary.md, outputs/figures/*.png
         (figures 09-11 are the main tables rendered as images)
"""

import time

import config
from src import eda, plots
from src.data import load_dataset


def main() -> None:
    start = time.perf_counter()
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    df = load_dataset()

    print("Computing tables ...")
    overview = eda.dataset_overview(df)
    split = eda.split_summary(df)
    volume = eda.daily_volume(df)
    weekly = eda.weekly_fraud_rate(df)
    missing = eda.missing_rate_table(df)
    inventory = eda.variable_inventory(df)
    candidates = eda.candidate_set_sizes(inventory, config.MISSING_THRESHOLDS)
    product = eda.fraud_rate_by_category(df, "ProductCD")

    tables = {
        "dataset_overview": overview,
        "chronological_split": split,
        "weekly_fraud_rate_train_validation": weekly,
        "missing_rates": missing,
        "variable_inventory": inventory,
        "candidate_set_sizes": candidates,
        "fraud_rate_by_product_train": product,
    }
    for name, table in tables.items():
        table.to_csv(config.TABLE_DIR / f"{name}.csv", index=False)

    print("Drawing figures ...")
    plots.apply_style()
    train_fraud_rate = df.loc[df["period"] == "train", config.TARGET_COLUMN].mean()
    plots.class_balance(df)
    plots.daily_volume(volume, split)
    plots.weekly_fraud_rate(weekly)
    plots.missing_rate_distribution(missing)
    plots.missing_by_group(missing)
    plots.categorical_cardinality(inventory)
    plots.amount_by_class(df)
    plots.fraud_rate_by_product(product, train_fraud_rate)

    # Tables rendered as images for the presentation
    plots.table_image(eda.format_overview(overview), "Dataset overview", "09_table_dataset_overview",
                      column_labels=["Metric", "Value"])
    plots.table_image(eda.format_split(split), "Chronological split", "10_table_chronological_split")
    plots.table_image(eda.format_candidates(candidates), "Candidate variables by missing-rate threshold",
                      "11_table_candidate_set_sizes",
                      note="Training period; near-constant variables removed")

    write_summary(overview, split, weekly, inventory, candidates, eda.numeric_coded_categoricals(df))
    print(f"Done in {time.perf_counter() - start:.0f} s. Results are in {config.OUTPUT_DIR}")


def write_summary(overview, split, weekly, inventory, candidates, numeric_coded) -> None:
    """Write a short Markdown summary of the key figures."""
    near_constant = inventory.loc[inventory["near_constant"], "variable"].tolist()
    lines = [
        "# EDA summary",
        "",
        "## Dataset overview",
        eda.format_overview(overview).to_markdown(index=False),
        "",
        "## Chronological split",
        eda.format_split(split).to_markdown(index=False),
        "",
        "## Weekly fraud rate (train and validation periods)",
        f"Range: {weekly['fraud_rate'].min():.2%} to {weekly['fraud_rate'].max():.2%} "
        f"over {len(weekly)} complete weeks.",
        "",
        "## Candidate feature set (training period)",
        candidates.to_markdown(index=False),
        "",
        f"Near-constant variables ({len(near_constant)}): {', '.join(near_constant)}",
        "",
        f"Categorical variables stored as numeric codes ({len(numeric_coded)}): {', '.join(numeric_coded)}",
        "",
    ]
    (config.OUTPUT_DIR / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
