"""
Model training and cross-validation.

Benchmarks four regression approaches on the crop yield prediction task
and persists the best model.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import CV_FOLDS, MODELS_DIR, RANDOM_STATE, RESULTS_DIR

logger = logging.getLogger(__name__)

# ── Model registry ────────────────────────────────────────────────────────────

def _build_models() -> Dict:
    """Return a fresh dictionary of (name → estimator) pairs."""
    return {
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    LinearRegression()),
        ]),
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    Ridge(alpha=10.0)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
    }


# Metrics passed to sklearn cross_validate
_CV_SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae":  "neg_mean_absolute_error",
    "r2":   "r2",
}


def train_all(
    X: pd.DataFrame,
    y: pd.Series,
) -> Tuple[Dict, object, str]:
    """
    K-fold cross-validate every model; re-fit the winner on the full dataset.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix — must contain no missing values.
    y : pd.Series
        Target (``yield_bu_acre``).

    Returns
    -------
    results : dict
        CV metrics for every model plus ``_meta`` key.
    best_model : fitted estimator
        Best model (by mean CV RMSE) fitted on the full training set.
    best_name : str
        Key in ``results`` corresponding to ``best_model``.
    """
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models  = _build_models()
    results: Dict = {}

    for name, model in models.items():
        logger.info("Cross-validating: %s", name)

        # GradientBoosting is internally sequential; n_jobs at outer CV level
        outer_jobs = 1 if name == "gradient_boosting" else -1

        cv = cross_validate(
            model, X, y,
            cv=kf,
            scoring=_CV_SCORING,
            return_train_score=True,
            n_jobs=outer_jobs,
        )

        results[name] = {
            "cv_rmse_mean":  float(-cv["test_rmse"].mean()),
            "cv_rmse_std":   float( cv["test_rmse"].std()),
            "cv_mae_mean":   float(-cv["test_mae"].mean()),
            "cv_r2_mean":    float( cv["test_r2"].mean()),
            "cv_r2_std":     float( cv["test_r2"].std()),
            "train_rmse_mean": float(-cv["train_rmse"].mean()),
            "train_r2_mean":   float( cv["train_r2"].mean()),
        }

        logger.info(
            "  %-25s  RMSE=%6.2f (±%.2f)  R²=%.3f",
            name,
            results[name]["cv_rmse_mean"],
            results[name]["cv_rmse_std"],
            results[name]["cv_r2_mean"],
        )

    # Select winner
    best_name  = min(results, key=lambda k: results[k]["cv_rmse_mean"])
    best_rmse  = results[best_name]["cv_rmse_mean"]
    logger.info("Best model: %s  (CV RMSE=%.2f)", best_name, best_rmse)

    # Re-fit on the full training set
    best_model = models[best_name]
    best_model.fit(X, y)

    results["_meta"] = {
        "best_model":   best_name,
        "n_samples":    int(len(X)),
        "n_features":   int(X.shape[1]),
        "feature_names": list(X.columns),
        "cv_folds":     CV_FOLDS,
    }

    return results, best_model, best_name


def save_results(results: Dict, path: Optional[Path] = None) -> Path:
    """Write cross-validation metrics to ``results/metrics.json``."""
    if path is None:
        path = RESULTS_DIR / "metrics.json"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2)
    logger.info("Saved metrics → %s", path)
    return path


def save_model(model: object, name: str, path: Optional[Path] = None) -> Path:
    """Persist a fitted estimator with pickle."""
    if path is None:
        path = MODELS_DIR / f"{name}.pkl"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(model, fh)
    logger.info("Saved model → %s", path)
    return path


def load_model(path: Path) -> object:
    """Load a pickled model from disk."""
    with open(path, "rb") as fh:
        return pickle.load(fh)
