"""LightGBM training, hyperparameter search and evaluation metrics.

All models in the comparison use the functions in this module, so that every
model receives the same search space, the same tuning budget and the same
evaluation procedure.

Metric definitions:
    average precision  sklearn.metrics.average_precision_score, i.e. the
                       step-wise sum over thresholds of
                       (R_n - R_{n-1}) * P_n. It is not the trapezoidal area
                       under the precision-recall curve.
    ROC-AUC            area under the ROC curve (reported for completeness).
    precision@r,       transactions are ranked by score and the top share r
    recall@r           (the review rate) is flagged for manual review.
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def review_rate_metrics(y_true: np.ndarray, scores: np.ndarray, rate: float) -> tuple[float, float, int]:
    """Precision and recall when the top `rate` share of transactions is reviewed."""
    y_true = np.asarray(y_true)
    n_review = int(np.ceil(rate * len(y_true)))
    # Stable sort keeps the result deterministic when scores are tied.
    top = np.argsort(-np.asarray(scores), kind="stable")[:n_review]
    caught = y_true[top].sum()
    return float(caught / n_review), float(caught / y_true.sum()), n_review


def evaluate(y_true: np.ndarray, scores: np.ndarray, review_rates: list[float] = config.REVIEW_RATES) -> dict:
    """All evaluation metrics for one set of predictions."""
    result = {
        "average_precision": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
    }
    for rate in review_rates:
        precision, recall, _ = review_rate_metrics(y_true, scores, rate)
        result[f"precision_at_{rate:.0%}"] = precision
        result[f"recall_at_{rate:.0%}"] = recall
    return {name: float(value) for name, value in result.items()}


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------

FIXED_PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "boosting_type": "gbdt",
    "n_estimators": config.MAX_BOOSTING_ROUNDS,
    "bagging_freq": 1,
    "verbose": -1,
    "n_jobs": -1,
    # Reproducibility across machines: without these two settings LightGBM picks
    # row-wise or column-wise histogram construction from a speed test on the
    # current machine, which changes floating-point summation order and can
    # change the fitted model.
    "deterministic": True,
    "force_row_wise": True,
}


def sample_params(rng: np.random.Generator) -> dict:
    """Draw one configuration from the shared search space."""
    return {
        "learning_rate": float(np.exp(rng.uniform(np.log(0.02), np.log(0.1)))),
        "num_leaves": int(rng.choice([31, 63, 127, 255])),
        "min_child_samples": int(rng.choice([20, 50, 100, 200])),
        "colsample_bytree": float(rng.uniform(0.4, 1.0)),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "reg_lambda": float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0)))),
    }


def fit_lightgbm(
    params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    seed: int = config.RANDOM_SEED,
) -> lgb.LGBMClassifier:
    """Train one model with early stopping on validation average precision."""
    model = lgb.LGBMClassifier(**FIXED_PARAMS, **params, random_state=seed)
    model.fit(
        X_train,
        y_train,
        eval_X=(X_valid,),
        eval_y=(y_valid,),
        callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    n_trials: int = config.N_TUNING_TRIALS,
    seed: int = config.RANDOM_SEED,
    verbose: bool = True,
) -> tuple[lgb.LGBMClassifier, pd.DataFrame]:
    """Random search over the shared space; the best trial on validation AP wins.

    The same seed gives the same sequence of configurations for every model,
    so all compared models are tuned with identical candidate settings.
    Returns the best fitted model and a table of all trials.
    """
    rng = np.random.default_rng(seed)
    trials, best_model, best_score = [], None, -np.inf
    for trial in range(1, n_trials + 1):
        params = sample_params(rng)
        start = time.perf_counter()
        model = fit_lightgbm(params, X_train, y_train, X_valid, y_valid, seed=seed)
        score = average_precision_score(y_valid, model.predict_proba(X_valid)[:, 1])
        elapsed = time.perf_counter() - start
        trials.append({"trial": trial, **params, "best_iteration": model.best_iteration_,
                       "valid_average_precision": score, "fit_seconds": elapsed})
        if verbose:
            print(f"  trial {trial:2d}/{n_trials}: AP={score:.4f}  rounds={model.best_iteration_:4d}  {elapsed:5.0f} s")
        if score > best_score:
            best_model, best_score = model, score
    return best_model, pd.DataFrame(trials)


def feature_importance(model: lgb.LGBMClassifier) -> pd.DataFrame:
    """Gain-based importance of each input variable, normalised to sum to one."""
    gain = model.booster_.feature_importance(importance_type="gain")
    table = pd.DataFrame({"variable": model.booster_.feature_name(), "gain": gain})
    table["gain_share"] = table["gain"] / table["gain"].sum()
    return table.sort_values("gain", ascending=False, ignore_index=True)
