"""Overlap between all variable rankings of the study, in one table.

Usage (from the project root, after run_fcm_selection.py, run_fcm_family.py
and run_shap_selection.py):
    python run_ranking_overlap.py

Rankings compared (outputs/tables):
    SHAP                         shap_variable_ranking.csv
    SHAP, fraud only             shap_variable_ranking_fraud_only.csv
    FCM (global)                 fcm_variable_ranking.csv
    FCM (global, no patterns)    fcm_variable_ranking_nopatterns.csv
    FCM (product families)       fcm_family_ranking.csv, combined weight
    FCM (family W)               fcm_family_ranking.csv, weight within W
    FCM (other products)         fcm_family_ranking.csv, weight within C, H, R, S

Each pair is compared on the variables both rankings contain: Jaccard
similarity of the top-k sets (k = 20, 50, 100) with its expectation for two
random rankings, and the Spearman correlation of the full rankings. Variables
that a ranking lists with weight 0 (left out of that FCM input) are kept and
tie at the bottom. No labels are used here.

Output: outputs/tables/ranking_overlap_all.csv
"""

import pandas as pd

import config
from src.shap_selection import ranking_overlap

KS = config.FCM_STABILITY_K


def load() -> dict[str, pd.Series]:
    table = config.TABLE_DIR
    shap = pd.read_csv(table / "shap_variable_ranking.csv").set_index("variable")["shap_share"]
    fraud = pd.read_csv(table / "shap_variable_ranking_fraud_only.csv").set_index("variable")["shap_share"]
    fcm = pd.read_csv(table / "fcm_variable_ranking.csv").set_index("variable")["weight"]
    rankings = {"SHAP": shap, "SHAP, fraud only": fraud, "FCM (global)": fcm}
    no_patterns = table / "fcm_variable_ranking_nopatterns.csv"
    if no_patterns.exists():
        rankings["FCM (global, no patterns)"] = pd.read_csv(no_patterns).set_index("variable")["weight"]
    family = pd.read_csv(table / "fcm_family_ranking.csv").set_index("variable")
    rankings["FCM (product families)"] = family["weight"]
    rankings["FCM (family W)"] = family["weight_W"]
    rankings["FCM (other products)"] = family["weight_other"]
    return rankings


def main() -> None:
    rankings = load()
    pairs = [("SHAP", other) for other in rankings if other != "SHAP"]
    pairs += [("SHAP, fraud only", "FCM (global)"), ("SHAP, fraud only", "FCM (product families)"),
              ("FCM (global)", "FCM (global, no patterns)"), ("FCM (global)", "FCM (product families)"),
              ("FCM (family W)", "FCM (other products)")]
    rows = []
    for a, b in pairs:
        if a not in rankings or b not in rankings:
            continue
        overlap, rho = ranking_overlap(rankings[a], rankings[b], KS)
        row = {"first": a, "second": b, "shared_variables": len(rankings[a].index.intersection(rankings[b].index)),
               "spearman": rho}
        for r in overlap.itertuples():
            row[f"jaccard_top{r.k}"] = r.jaccard
            row[f"random_top{r.k}"] = r.random_expectation
        rows.append(row)
    result = pd.DataFrame(rows)
    print(result.to_string(index=False, float_format="{:.3f}".format))
    result.to_csv(config.TABLE_DIR / "ranking_overlap_all.csv", index=False)


if __name__ == "__main__":
    main()
