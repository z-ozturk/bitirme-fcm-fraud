"""Evaluate every model once on the test period, with day-block bootstrap intervals.

Usage (from the project root), only after every modelling decision is final:
    1. set EVALUATE_TEST = True in config.py
    2. python run_test_evaluation.py

The test period (days 142-182) has not been used for any choice. This script
scores it with the saved models and records that it did so
(outputs/models/test_evaluation_record.json). A second run is refused unless
--repeat is given; the record then counts the runs, so the report can state
how often the test period was looked at.

What it computes:
    1. Test metrics of each model: average precision, ROC-AUC, and precision
       and recall when the top 1%, 2% and 5% of transactions are reviewed.
    2. 95% intervals for each model's average precision and for paired
       differences between models (src/evaluation.py): whole days are
       resampled with replacement, config.BOOTSTRAP_RESAMPLES times, and all
       models are scored on the same resampled days.
    3. The same by product code (W, C, H, R, S): average precision of each
       model and its difference from the baseline with a day-block interval.
       Products with few fraud cases give wide intervals.

Outputs: outputs/tables/test_*.csv, outputs/predictions/*_test.parquet,
         outputs/figures/27-30.
"""

import argparse
import datetime as dt
import hashlib
import json
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from run_models import MODELS
from src import evaluation, model_inputs, modeling, plots
from src.data import load_dataset
from src.preprocessing import Preprocessor

LABELS = {"baseline": "Baseline (all variables)", **MODELS}
PAIRS = [("shap", "baseline"), ("fcm", "baseline"), ("fcm_family", "baseline"),
         ("fcm_membership", "baseline"), ("all_membership", "baseline"),
         ("shap", "fcm"), ("shap", "fcm_family"), ("fcm_family", "fcm"), ("fcm_membership", "fcm")]
RECORD_PATH = config.MODEL_DIR / "test_evaluation_record.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", action="store_true", help="allow a further evaluation (it is recorded)")
    return parser.parse_args()


def file_digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    args = parse_args()
    if not config.EVALUATE_TEST:
        raise SystemExit("The test period is closed: set EVALUATE_TEST = True in config.py once every "
                         "modelling decision is final, then run this script again.")
    record = json.loads(RECORD_PATH.read_text()) if RECORD_PATH.exists() else {"runs": []}
    if record["runs"] and not args.repeat:
        raise SystemExit(f"The test period was already evaluated ({record['runs'][-1]['time']}). "
                         "Use --repeat only if a further evaluation is justified; it will be recorded.")
    start = time.perf_counter()
    available = [name for name in LABELS if (config.MODEL_DIR / f"{name}_lightgbm.txt").exists()]
    print("Models:", ", ".join(LABELS[name] for name in available))

    print("Loading data ...")
    df = load_dataset()
    train, test = df[df["period"] == "train"], df[df["period"] == "test"]
    del df
    preprocessor = Preprocessor().fit(train)
    X_test = preprocessor.transform(test)
    if {"fcm_membership", "all_membership"} & set(available):
        choices = model_inputs.load_choices()
        with open(model_inputs.membership_model_path(choices["membership_c"]), "rb") as handle:
            fcm = pickle.load(handle)
        fcm_pre = model_inputs.load_fcm_preprocessor()
        X_test = pd.concat([X_test, model_inputs.memberships(fcm, fcm_pre.transform(test), X_test.index)], axis=1)
    del train
    y = test[config.TARGET_COLUMN].to_numpy()
    days = test["day"].to_numpy()
    products = test["ProductCD"].astype(str).to_numpy()

    print("Scoring the test period ...")
    scores, rows = {}, []
    for name in available:
        booster = lgb.Booster(model_file=str(config.MODEL_DIR / f"{name}_lightgbm.txt"))
        columns = booster.feature_name()
        scores[name] = booster.predict(X_test[columns])
        rows.append({"model": LABELS[name], "key": name, "n_variables": len(columns),
                     **modeling.evaluate(y, scores[name])})
        pd.DataFrame({config.ID_COLUMN: test[config.ID_COLUMN].to_numpy(), "day": days, "ProductCD": products,
                      config.TARGET_COLUMN: y, "score": scores[name]}).to_parquet(
            config.PREDICTION_DIR / f"{name}_test.parquet", index=False)
    metrics = pd.DataFrame(rows)
    print(metrics.drop(columns="key").to_string(index=False, float_format="{:.4f}".format))

    print(f"Day-block bootstrap ({config.BOOTSTRAP_RESAMPLES} resamples of {len(np.unique(days))} days) ...")
    point = {name: average_precision_score(y, scores[name]) for name in available}
    replicates = evaluation.bootstrap_average_precision(y, scores, days, config.BOOTSTRAP_RESAMPLES,
                                                        config.RANDOM_SEED)
    intervals = evaluation.summarise(replicates, point, config.BOOTSTRAP_LEVEL)
    pairs = [(a, b) for a, b in PAIRS if a in available and b in available]
    differences = evaluation.paired_differences(replicates, point, pairs, config.BOOTSTRAP_LEVEL)
    for table in (intervals, differences):
        table.insert(0, "label", table["model"].map(LABELS))
    differences["compared_label"] = differences["compared_with"].map(LABELS)
    print(intervals.to_string(index=False, float_format="{:.4f}".format))
    print(differences.drop(columns=["model", "compared_with"]).to_string(index=False, float_format="{:.4f}".format))

    print("By product ...")
    by_product, product_diffs = [], []
    for product in sorted(np.unique(products)):
        mask = products == product
        y_p = y[mask]
        for name in available:
            by_product.append({"product": product, "model": LABELS[name], "key": name,
                               "transactions": int(mask.sum()), "frauds": int(y_p.sum()),
                               "average_precision": average_precision_score(y_p, scores[name][mask]),
                               "roc_auc": roc_auc_score(y_p, scores[name][mask])})
        reps = evaluation.bootstrap_average_precision(y_p, {n: scores[n][mask] for n in available}, days[mask],
                                                      config.BOOTSTRAP_RESAMPLES, config.RANDOM_SEED)
        point_p = {n: average_precision_score(y_p, scores[n][mask]) for n in available}
        vs_base = [(n, "baseline") for n in available if n != "baseline"]
        diff = evaluation.paired_differences(reps, point_p, vs_base, config.BOOTSTRAP_LEVEL)
        diff.insert(0, "product", product)
        product_diffs.append(diff)
    by_product = pd.DataFrame(by_product)
    product_diffs = pd.concat(product_diffs, ignore_index=True)
    product_diffs.insert(1, "label", product_diffs["model"].map(LABELS))
    print(by_product.pivot(index="model", columns="product", values="average_precision")
          .loc[[LABELS[n] for n in available]].to_string(float_format="{:.3f}".format))

    metrics.to_csv(config.TABLE_DIR / "test_metrics.csv", index=False)
    intervals.to_csv(config.TABLE_DIR / "test_average_precision_intervals.csv", index=False)
    differences.to_csv(config.TABLE_DIR / "test_paired_differences.csv", index=False)
    replicates.to_csv(config.TABLE_DIR / "test_bootstrap_replicates.csv", index=False)
    by_product.to_csv(config.TABLE_DIR / "test_by_product.csv", index=False)
    product_diffs.to_csv(config.TABLE_DIR / "test_by_product_differences.csv", index=False)

    plots.apply_style()
    plots.interval_plot(intervals, "label", "average_precision", "ci_low", "ci_high",
                        "Test average precision with 95% day-block bootstrap intervals",
                        "Average precision (test period)", "27_test_average_precision")
    differences["pair"] = differences["label"] + "  vs  " + differences["compared_label"]
    plots.interval_plot(differences, "pair", "difference", "ci_low", "ci_high",
                        "Paired differences in test average precision (95% intervals)",
                        "Difference in average precision", "28_test_paired_differences", zero_line=True)
    shown = pd.DataFrame({"Model": metrics["model"], "Inputs": metrics["n_variables"].astype(int)})
    shown["Average precision"] = [f"{r.average_precision:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"
                                  for r in intervals.itertuples()]
    shown["ROC-AUC"] = metrics["roc_auc"].map("{:.3f}".format)
    for rate in config.REVIEW_RATES:
        label = f"{rate:.0%}"
        shown[f"Precision@{label}"] = metrics[f"precision_at_{label}"].map("{:.3f}".format)
        shown[f"Recall@{label}"] = metrics[f"recall_at_{label}"].map("{:.3f}".format)
    plots.table_image(shown, "Test metrics of the compared models", "29_table_test_metrics",
                      note=f"Test period (days 142-182); 95% day-block bootstrap interval for average precision, "
                           f"{config.BOOTSTRAP_RESAMPLES} resamples")
    product_table = by_product.pivot(index="model", columns="product", values="average_precision")
    product_table = product_table.loc[[LABELS[n] for n in available]]
    counts = by_product.drop_duplicates("product").set_index("product")
    product_table.columns = [f"{p} ({counts.loc[p, 'frauds']} frauds)" for p in product_table.columns]
    plots.table_image(product_table.map("{:.3f}".format).reset_index().rename(columns={"model": "Model"}),
                      "Test average precision by product code", "30_table_test_by_product",
                      note="Test period; number of fraudulent test transactions per product in brackets")

    record["runs"].append({"time": dt.datetime.now().isoformat(timespec="seconds"),
                           "models": {n: file_digest(config.MODEL_DIR / f"{n}_lightgbm.txt") for n in available}})
    RECORD_PATH.write_text(json.dumps(record, indent=2))
    print(f"Recorded as test evaluation number {len(record['runs'])}. "
          f"Done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
