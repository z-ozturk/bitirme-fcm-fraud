"""Figures describing the data set, intended for the report and the presentation.

All figures share one visual style: a light surface, recessive grid lines,
a single y-axis per chart and a fixed colour for each entity
(legitimate = blue, fraud = orange) across every figure.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files without requiring a display
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import config

# Colour roles
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
LEGITIMATE = "#2a78d6"
FRAUD = "#eb6834"
SECONDARY_SERIES = "#1baf7a"
PERIOD_SHADES = {"train": "#f1f0ec", "validation": "#e4e3df", "test": "#d6d5cf"}
PERIOD_LABELS = {"train": "Train", "validation": "Validation", "test": "Test"}


def apply_style() -> None:
    """Set matplotlib defaults shared by every figure."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, name: str) -> Path:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def class_balance(df: pd.DataFrame) -> Path:
    """Bar chart of legitimate versus fraudulent transactions."""
    counts = df[config.TARGET_COLUMN].value_counts().sort_index()
    labels = ["Legitimate", "Fraud"]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar(labels, counts.values, color=[LEGITIMATE, FRAUD], width=0.55)
    for bar, value in zip(bars, counts.values):
        ax.annotate(
            f"{value:,}\n({value / counts.sum():.1%})",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", color=TEXT_PRIMARY,
        )
    ax.set_title("Class distribution")
    ax.set_ylabel("Transactions")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    return _save(fig, "01_class_balance")


def _shade_periods(ax: plt.Axes, split: pd.DataFrame) -> None:
    """Shade the background of a day-indexed axis by chronological period."""
    for row in split.itertuples():
        ax.axvspan(row.first_day - 0.5, row.last_day + 0.5, color=PERIOD_SHADES[row.period], zorder=0, lw=0)
        ax.text(
            (row.first_day + row.last_day) / 2, 1.01, PERIOD_LABELS[row.period],
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9,
        )


def daily_volume(volume: pd.DataFrame, split: pd.DataFrame) -> Path:
    """Daily transaction counts with the chronological split marked."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    _shade_periods(ax, split)
    ax.plot(volume["day"], volume["transactions"], color=LEGITIMATE, lw=1.6)
    ax.set_title("Daily transaction volume and chronological split", pad=18)
    ax.set_xlabel("Day index (from TransactionDT)")
    ax.set_ylabel("Transactions per day")
    ax.set_xlim(volume["day"].min() - 0.5, volume["day"].max() + 0.5)
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    return _save(fig, "02_daily_volume_split")


def weekly_fraud_rate(weekly: pd.DataFrame) -> Path:
    """Weekly fraud rate over the training and validation periods."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(weekly["week"] + 1, weekly["fraud_rate"], color=FRAUD, lw=2, marker="o", ms=4)
    mean_rate = np.average(weekly["fraud_rate"], weights=weekly["transactions"])
    ax.axhline(mean_rate, color=TEXT_SECONDARY, lw=1, ls="--")
    ax.annotate(f"mean {mean_rate:.2%}", (weekly["week"].max() + 1, mean_rate),
                xytext=(4, 4), textcoords="offset points", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title("Weekly fraud rate (train and validation periods)")
    ax.set_xlabel("Week")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylabel("Fraud rate")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=1))
    ax.set_ylim(0, weekly["fraud_rate"].max() * 1.2)
    return _save(fig, "03_weekly_fraud_rate")


def missing_rate_distribution(missing: pd.DataFrame) -> Path:
    """Histogram of per-variable missing rates with the candidate thresholds."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.hist(missing["missing_rate_train"], bins=np.linspace(0, 1, 21), color=LEGITIMATE,
            edgecolor=SURFACE, linewidth=2)
    for threshold in config.MISSING_THRESHOLDS:
        ax.axvline(threshold, color=TEXT_SECONDARY, lw=1, ls="--")
        ax.text(threshold, 1.01, f"{threshold:.0%}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title("Missing rate per variable (training period)", pad=18)
    ax.set_xlabel("Share of missing values")
    ax.set_ylabel("Number of variables")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    return _save(fig, "04_missing_rate_distribution")


def missing_by_group(missing: pd.DataFrame) -> Path:
    """Mean missing rate and size of each feature group."""
    groups = (
        missing.groupby("group")
        .agg(variables=("variable", "size"), mean_missing=("missing_rate_train", "mean"))
        .sort_values("mean_missing")
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(groups.index, groups["mean_missing"], color=LEGITIMATE, height=0.6)
    for i, (rate, n) in enumerate(zip(groups["mean_missing"], groups["variables"])):
        ax.text(rate + 0.01, i, f"{rate:.0%}  (n={n})", va="center", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title("Mean missing rate by feature group (training period)")
    ax.set_xlabel("Mean share of missing values")
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    return _save(fig, "05_missing_by_group")


def categorical_cardinality(inventory: pd.DataFrame) -> Path:
    """Number of distinct values of each categorical variable, by storage type."""
    cats = inventory[inventory["role"] == "categorical"].sort_values("n_unique_train")
    colors = np.where(cats["stored_as"] == "text", LEGITIMATE, FRAUD)
    fig, ax = plt.subplots(figsize=(7.5, 9))
    ax.barh(cats["variable"], cats["n_unique_train"], color=colors, height=0.65)
    ax.set_xscale("log")
    ax.set_title("Distinct values of categorical variables (training period)")
    ax.set_xlabel("Distinct non-missing values (log scale)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=LEGITIMATE), plt.Rectangle((0, 0), 1, 1, color=FRAUD)]
    ax.legend(handles, ["Stored as text", "Stored as numeric codes"], loc="lower right")
    return _save(fig, "06_categorical_cardinality")


def amount_by_class(df: pd.DataFrame) -> Path:
    """Distribution of the transaction amount by class (training period)."""
    train = df[df["period"] == "train"]
    log_amount = np.log10(train["TransactionAmt"].clip(lower=0.01))
    bins = np.linspace(log_amount.quantile(0.001), log_amount.quantile(0.999), 60)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for label, color, name in [(0, LEGITIMATE, "Legitimate"), (1, FRAUD, "Fraud")]:
        ax.hist(log_amount[train[config.TARGET_COLUMN] == label], bins=bins, density=True,
                histtype="step", lw=2, color=color, label=name)
    ax.set_title("Transaction amount by class (training period)")
    ax.set_xlabel("Transaction amount (USD, log scale)")
    ax.set_ylabel("Density")
    tick_values = [1, 3, 10, 30, 100, 300, 1000, 3000]
    ax.set_xticks(np.log10(tick_values), [f"{v:,}" for v in tick_values])
    ax.legend(loc="upper right")
    return _save(fig, "07_amount_by_class")


def fraud_rate_by_product(table: pd.DataFrame, overall_rate: float) -> Path:
    """Fraud rate for each product code (training period)."""
    table = table.sort_values("fraud_rate")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(table["ProductCD"].astype(str), table["fraud_rate"], color=FRAUD, height=0.55)
    ax.axvline(overall_rate, color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
    ax.text(overall_rate, 1.01, f"overall {overall_rate:.1%}", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    for i, (rate, n) in enumerate(zip(table["fraud_rate"], table["transactions"])):
        ax.text(rate + 0.002, i, f"{rate:.1%}  ({n:,} tx)", va="center", color=TEXT_SECONDARY, fontsize=9,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5}, zorder=3)
    ax.set_title("Fraud rate by product code (training period)", pad=18)
    ax.set_xlabel("Fraud rate")
    ax.set_ylabel("ProductCD")
    ax.set_xlim(0, table["fraud_rate"].max() * 1.45)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    return _save(fig, "08_fraud_rate_by_product")


def table_image(
    table: pd.DataFrame,
    title: str,
    name: str,
    column_labels: list[str] | None = None,
    note: str | None = None,
) -> Path:
    """Render a small table as an image for slides.

    The table should already be formatted for display (strings or integers).
    The first column is left-aligned and all other columns are right-aligned,
    which keeps numbers easy to compare. Rows are separated by thin rules
    instead of a full grid. Column widths and figure size follow the length of
    the content, so the image has no empty margins.
    """
    labels = column_labels or list(table.columns)
    text = table.astype(str).to_numpy()
    n_rows, n_cols = text.shape

    char_width_in = 0.085          # approximate width of one character at font size 10
    row_height_in = 0.34
    title_height_in = 0.55 if note is None else 0.8
    col_chars = [max(len(labels[j]), *(len(v) for v in text[:, j])) + 4 for j in range(n_cols)]
    table_width_in = char_width_in * sum(col_chars)
    table_height_in = row_height_in * (n_rows + 1)

    fig = plt.figure(figsize=(table_width_in + 0.3, table_height_in + title_height_in + 0.15))
    fig_w, fig_h = fig.get_size_inches()
    ax = fig.add_axes([0.15 / fig_w, 0.1 / fig_h, table_width_in / fig_w, table_height_in / fig_h])
    ax.axis("off")
    fig.text(0.15 / fig_w, 1 - 0.12 / fig_h, title, ha="left", va="top", fontsize=12, weight="bold",
             color=TEXT_PRIMARY)
    if note is not None:
        fig.text(0.15 / fig_w, 1 - 0.42 / fig_h, note, ha="left", va="top", fontsize=9, color=TEXT_SECONDARY)

    cell_table = ax.table(
        cellText=text,
        colLabels=labels,
        colWidths=[c / sum(col_chars) for c in col_chars],
        bbox=[0, 0, 1, 1],
        cellLoc="right",
        colLoc="right",
    )
    cell_table.auto_set_font_size(False)
    cell_table.set_fontsize(10)

    for (row, col), cell in cell_table.get_celld().items():
        cell.set_facecolor(SURFACE)
        cell.set_edgecolor(GRID)
        cell.visible_edges = "B"                      # horizontal rule under each row only
        cell.PAD = 0.03
        if col == 0:
            cell.set_text_props(ha="left")
        if row == 0:
            cell.set_text_props(weight="bold", color=TEXT_PRIMARY)
            cell.set_edgecolor(TEXT_SECONDARY)
        else:
            cell.set_text_props(color=TEXT_PRIMARY)

    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / f"{name}.png"
    fig.savefig(path)                                 # layout is set manually; no tight cropping needed
    plt.close(fig)
    return path


def precision_recall_curve_plot(y_true: np.ndarray, scores: np.ndarray, title: str, name: str) -> Path:
    """Precision-recall curve with the no-skill line (the fraud rate)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    base_rate = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.step(recall, precision, where="post", color=LEGITIMATE, lw=2, label=f"Model (AP = {ap:.3f})")
    ax.axhline(base_rate, color=TEXT_SECONDARY, lw=1, ls="--", label=f"No skill (fraud rate {base_rate:.1%})")
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    return _save(fig, name)


def top_feature_importance(importance: pd.DataFrame, title: str, name: str, top_n: int = 20,
                           xlabel: str = "Share of total gain") -> Path:
    """Horizontal bar chart of the most important variables (share of total gain)."""
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.28 * top_n + 1.2))
    ax.barh(top["variable"], top["gain_share"], color=LEGITIMATE, height=0.65)
    for i, share in enumerate(top["gain_share"]):
        ax.text(share + 0.002, i, f"{share:.1%}", va="center", color=TEXT_SECONDARY, fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, top["gain_share"].max() * 1.18)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="y", visible=False)
    return _save(fig, name)


def synthetic_weights(weights: pd.DataFrame, name: str) -> Path:
    """Feature weights learned on synthetic data: informative versus noise columns."""
    colors = np.where(weights["informative"], LEGITIMATE, GRID)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(weights["column"], weights["weight"], color=colors, width=0.6, edgecolor=TEXT_SECONDARY, linewidth=0.5)
    ax.axhline(1 / len(weights), color=TEXT_SECONDARY, lw=1, ls="--")
    ax.text(len(weights) - 0.5, 1 / len(weights), "equal weights", ha="right", va="bottom",
            color=TEXT_SECONDARY, fontsize=9)
    ax.set_title("Feature weights learned on synthetic data")
    ax.set_ylabel("Weight")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=LEGITIMATE), plt.Rectangle((0, 0), 1, 1, color=GRID)]
    ax.legend(handles, ["Carries cluster structure", "Pure noise"], loc="upper right")
    return _save(fig, name)


def fuzzifier_sweep(sweep: pd.DataFrame, bound: float, n_clusters: int, name: str) -> Path:
    """Partition coefficient against the fuzzifier m, with the theoretical upper bound."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(sweep["m"], sweep["partition_coefficient"], color=LEGITIMATE, lw=2, marker="o", ms=5)
    ax.axhline(1 / n_clusters, color=TEXT_SECONDARY, lw=1, ls=":")
    ax.text(sweep["m"].min(), 1 / n_clusters, f"  1/c = {1 / n_clusters:.2f} (all centres at the mean)",
            va="bottom", color=TEXT_SECONDARY, fontsize=9)
    ax.axvline(bound, color=FRAUD, lw=1.5, ls="--")
    ax.text(bound, 1.01, f"upper bound m = {bound:.2f}", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=FRAUD, fontsize=9)
    ax.set_title("Effect of the fuzzifier m on synthetic data", pad=18)
    ax.set_xlabel("Fuzzifier m")
    ax.set_ylabel("Partition coefficient")
    ax.set_ylim(0, 1.05)
    return _save(fig, name)


def stability_by_beta(stability: pd.DataFrame, name: str) -> Path:
    """Mean pairwise Jaccard similarity of top-k sets for each beta, one line per k."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = [LEGITIMATE, FRAUD, SECONDARY_SERIES]
    for color, (k, part) in zip(colors, stability.groupby("k")):
        part = part.sort_values("beta")
        ax.plot(part["beta"].astype(str), part["mean_jaccard"], color=color, lw=2, marker="o", ms=5,
                label=f"top {k}")
    ax.set_title("Stability of the FCM variable ranking across training samples")
    ax.set_xlabel("Weight exponent beta")
    ax.set_ylabel("Mean pairwise Jaccard")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    return _save(fig, name)


def overlap_curve(overlap: pd.DataFrame, spearman: float, name: str) -> Path:
    """Top-k Jaccard similarity of the FCM and SHAP rankings against random expectation."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(overlap["k"], overlap["jaccard"], color=LEGITIMATE, lw=2, marker="o", ms=4, label="FCM vs SHAP")
    ax.plot(overlap["k"], overlap["random_expectation"], color=TEXT_SECONDARY, lw=1, ls="--",
            label="Two random rankings")
    ax.set_title(f"Overlap of the FCM and SHAP top-k sets (Spearman rho = {spearman:.2f})")
    ax.set_xlabel("k (number of top variables)")
    ax.set_ylabel("Jaccard similarity")
    ax.set_ylim(0, max(0.5, overlap["jaccard"].max() * 1.2))
    ax.legend(loc="upper left")
    return _save(fig, name)


def variant_comparison(runs: pd.DataFrame, name: str) -> Path:
    """Validation average precision of each preprocessing variant, one dot per seed."""
    order = list(dict.fromkeys(runs["variant"]))
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(order) + 1.4))
    for i, variant in enumerate(order):
        values = runs.loc[runs["variant"] == variant, "average_precision"]
        ax.scatter(values, np.full(len(values), i), color=LEGITIMATE, s=36, zorder=3)
        ax.plot([values.mean()] * 2, [i - 0.25, i + 0.25], color=TEXT_PRIMARY, lw=2, zorder=4)
        ax.text(values.max() + 0.001, i, f"{values.mean():.3f}", va="center", color=TEXT_SECONDARY, fontsize=9)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_title("Validation average precision by preprocessing variant (dots: seeds, bar: mean)")
    ax.set_xlabel("Average precision (validation period)")
    ax.grid(axis="y", visible=False)
    return _save(fig, name)


TERTIARY_SERIES = "#8a63d2"


def selection_curve(table: pd.DataFrame, x: str, series: str | None, chosen: dict, title: str, xlabel: str,
                    name: str, reference: float | None = None) -> Path:
    """Validation average precision against k (or c); the chosen value of each series is circled."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = [LEGITIMATE, SECONDARY_SERIES, TERTIARY_SERIES]
    groups = table.groupby(series, sort=False) if series else [(None, table)]
    for color, (label, part) in zip(colors, groups):
        part = part.sort_values(x)
        ax.plot(part[x], part["average_precision"], color=color, lw=2, marker="o", ms=4, label=label)
        value = chosen.get(label)
        if value is not None:
            point = part[part[x] == value]
            ax.scatter(point[x], point["average_precision"], s=120, facecolors="none", edgecolors=color,
                       linewidths=2, zorder=4)
    if reference is not None:
        ax.axhline(reference, color=TEXT_SECONDARY, lw=1, ls="--", label="all variables (baseline)")
    ax.set_xticks(sorted(table[x].unique()))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Average precision (validation)")
    ax.legend(loc="best")
    return _save(fig, name)


def random_control_curve(rankings: pd.DataFrame, random_summary: pd.DataFrame, name: str,
                         reference: float | None = None) -> Path:
    """Validation AP of the top-k variables of each ranking against random rankings (mean, min-max band)."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    band = random_summary.sort_values("k")
    ax.fill_between(band["k"], band["ap_min"], band["ap_max"], color=TEXT_SECONDARY, alpha=0.18, lw=0,
                    label="random rankings (min-max)")
    ax.plot(band["k"], band["ap_mean"], color=TEXT_SECONDARY, lw=1.5, ls="--", marker="s", ms=3,
            label="random rankings (mean)")
    colors = [LEGITIMATE, SECONDARY_SERIES, TERTIARY_SERIES]
    for color, (label, part) in zip(colors, rankings.groupby("ranking", sort=False)):
        part = part.sort_values("k")
        ax.plot(part["k"], part["average_precision"], color=color, lw=2, marker="o", ms=4, label=label)
    if reference is not None:
        ax.axhline(reference, color=TEXT_SECONDARY, lw=1, ls=":", label="all variables (baseline)")
    ax.set_xticks(sorted(band["k"].unique()))
    ax.set_title("Top-k variables of each ranking against random rankings")
    ax.set_xlabel("k (number of top variables)")
    ax.set_ylabel("Average precision (validation)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, name)


def interval_plot(table: pd.DataFrame, label: str, value: str, low: str, high: str, title: str, xlabel: str,
                  name: str, zero_line: bool = False) -> Path:
    """Point estimates with confidence intervals, one row per entry (top to bottom in table order)."""
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(table) + 1.4))
    y = np.arange(len(table))
    ax.hlines(y, table[low], table[high], color=LEGITIMATE, lw=2)
    ax.scatter(table[value], y, color=LEGITIMATE, s=36, zorder=3)
    if zero_line:
        ax.axvline(0, color=TEXT_SECONDARY, lw=1, ls="--")
    fmt = "{:+.3f}" if zero_line else "{:.3f}"
    ax.set_yticks(y, [f"{text}  ({fmt.format(v)})" for text, v in zip(table[label], table[value])])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return _save(fig, name)
