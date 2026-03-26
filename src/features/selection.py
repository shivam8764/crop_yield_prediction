"""
Feature selection utilities.

Three complementary strategies:
  1. Variance threshold — drop near-constant columns.
  2. Correlation filter — drop one of each highly-collinear pair.
  3. Random-Forest importance ranking — for exploratory analysis.
"""

import logging
from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

logger = logging.getLogger(__name__)


def variance_threshold_filter(
    df: pd.DataFrame,
    feature_cols: List[str],
    threshold: float = 0.01,
) -> List[str]:
    """
    Drop features whose variance falls below *threshold*.

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : list of str
    threshold : float
        Features with ``var < threshold`` are removed.

    Returns
    -------
    List[str]
        Filtered feature column names.
    """
    variances  = df[feature_cols].var()
    low_var    = variances[variances < threshold].index.tolist()
    if low_var:
        logger.info("Dropping low-variance features: %s", low_var)
    return [c for c in feature_cols if c not in low_var]


def correlation_filter(
    df: pd.DataFrame,
    feature_cols: List[str],
    threshold: float = 0.95,
) -> List[str]:
    """
    Remove one column from each highly-correlated pair.

    Uses the upper triangle of the absolute Pearson correlation matrix.
    When ``|r| > threshold``, the *later* column (alphabetically) is removed.

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : list of str
    threshold : float

    Returns
    -------
    List[str]
    """
    corr  = df[feature_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    if to_drop:
        logger.info(
            "Dropping correlated features (|r| > %.2f): %s", threshold, to_drop
        )
    return [c for c in feature_cols if c not in to_drop]


def rf_importance_ranking(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Rank features by mean-decrease-in-impurity from a Random Forest.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (no missing values).
    y : pd.Series
        Target.
    n_estimators : int
    random_state : int

    Returns
    -------
    pd.DataFrame
        Columns ``feature`` and ``importance``, sorted descending.
    """
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y)
    return (
        pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
