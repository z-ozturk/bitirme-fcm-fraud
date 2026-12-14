"""Input matrices of the compared models: top-k variable subsets and FCM memberships.

Models (validation and test periods are scored with the same rules):
    baseline          all candidate variables
    shap              the k_shap variables with the highest mean |SHAP|
    fcm               the k_fcm variables with the highest global FCM weight
    fcm_family        the k_fcm_family variables with the highest weight in the
                      product-family FCM (weights averaged over W and the other
                      products by their share of training transactions)
    fcm_membership    the fcm variables plus the FCM memberships
    all_membership    all candidate variables plus the FCM memberships

The memberships are the degrees to which a transaction belongs to each of the
c clusters of a global feature-weighted FCM (beta and m as chosen by
run_fcm_selection.py, c chosen by run_select_k.py). They are computed with
the centres, weights and cluster shares learned on the training period held
fixed, so validation and test transactions are scored without refitting.
"""

import json
import pickle

import numpy as np
import pandas as pd

import config

MEMBERSHIP_PREFIX = "fcm_u"
CHOICES_PATH = config.MODEL_DIR / "selection_choices.json"


def load_rankings() -> dict[str, list[str]]:
    """Ordered variable lists of the three rankings (variables FCM could not assess are left out)."""
    shap = pd.read_csv(config.TABLE_DIR / "shap_variable_ranking.csv").sort_values("rank")
    fcm = pd.read_csv(config.TABLE_DIR / "fcm_variable_ranking.csv").sort_values("rank")
    if "fcm_input" in fcm.columns:
        fcm = fcm[fcm["fcm_input"].astype(bool)]
    family = pd.read_csv(config.TABLE_DIR / "fcm_family_ranking.csv").sort_values("rank")
    family = family[family["weight"] > 0]
    return {"shap": shap["variable"].tolist(), "fcm": fcm["variable"].tolist(),
            "fcm_family": family["variable"].tolist()}


def fcm_setting() -> dict:
    """beta and m of the global FCM chosen by run_fcm_selection.py."""
    summary = pd.read_csv(config.TABLE_DIR / "fcm_final_summary.csv").set_index("item")["value"]
    return {"beta": float(summary["beta"]), "m": float(summary["m"]), "c_xie_beni": int(float(summary["c"]))}


def load_fcm_preprocessor():
    """The FCM input representation fitted on the training period by run_fcm_selection.py."""
    with open(config.MODEL_DIR / "fcm_final.pkl", "rb") as handle:
        return pickle.load(handle)["preprocessor"]


def membership_model_path(c: int):
    return config.MODEL_DIR / f"membership_fcm_c{c}.pkl"


def memberships(fcm_model, fcm_matrix: np.ndarray, index: pd.Index) -> pd.DataFrame:
    """Membership columns fcm_u1 ... fcm_uc for the rows of an FCM input matrix."""
    u = fcm_model.predict_memberships(fcm_matrix).astype("float32")
    return pd.DataFrame(u, index=index, columns=[f"{MEMBERSHIP_PREFIX}{j + 1}" for j in range(u.shape[1])])


def save_choices(choices: dict) -> None:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CHOICES_PATH.write_text(json.dumps(choices, indent=2))


def load_choices() -> dict:
    if not CHOICES_PATH.exists():
        raise FileNotFoundError("Run run_select_k.py first (outputs/models/selection_choices.json is missing).")
    return json.loads(CHOICES_PATH.read_text())


def smallest_within_tolerance(table: pd.DataFrame, by: str, tolerance: float = config.SELECTION_TOLERANCE):
    """Smallest value of `by` whose validation AP is within `tolerance` of the best."""
    best = table["average_precision"].max()
    eligible = table[table["average_precision"] >= best - tolerance]
    return eligible[by].min()
