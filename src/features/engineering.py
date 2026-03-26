"""
Feature engineering for crop yield prediction.

Takes the merged ETL output (fips + year + commodity + weather + soil)
and derives a richer feature set for modelling.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive the full feature matrix from the merged ETL DataFrame.

    New columns added:

    - ``soil_quality_index``   Composite soil productivity score [0, 1].
    - ``crop_corn``            1 = CORN, 0 = SOYBEANS.
    - ``gs_temp_range``        Growing-season mean diurnal range (°F).
    - ``precip_deviation``     County-level anomaly from multi-year mean (in).
    - ``heat_stress``          Degrees above 77 °F (corn optimum) during GS.
    - ``yield_lag1``           Previous-year yield for same (fips, commodity).

    Parameters
    ----------
    df : pd.DataFrame
        Merged dataset from :func:`src.etl.pipeline.run`.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional feature columns appended.
    """
    df = df.copy()

    # ── Soil quality index ────────────────────────────────────────────────────
    # Weighted composite: organic matter dominates, followed by drainage
    # and silt content; high clay is penalised.
    df["soil_quality_index"] = (
        0.40 * _minmax(df["om_pct"])
        + 0.30 * df["drainage_score"]
        + 0.15 * _minmax(df["silt_pct"])
        - 0.15 * _minmax(df["clay_pct"])
    ).clip(0, 1)

    # ── Crop indicator ────────────────────────────────────────────────────────
    df["crop_corn"] = (df["commodity"] == "CORN").astype(int)

    # ── Temperature range ─────────────────────────────────────────────────────
    df["gs_temp_range"] = df["gs_tmax_f"] - df["gs_tmin_f"]

    # ── Precipitation anomaly (county-level) ──────────────────────────────────
    county_mean_precip = df.groupby("fips")["gs_precip_in"].transform("mean")
    df["precip_deviation"] = df["gs_precip_in"] - county_mean_precip

    # ── Heat stress proxy ─────────────────────────────────────────────────────
    # Corn photosynthesis peaks ~77 °F and declines above that.
    df["heat_stress"] = (df["gs_tmax_f"] - 77.0).clip(lower=0.0)

    # ── Lag-1 yield (yield momentum) ─────────────────────────────────────────
    df = df.sort_values(["fips", "commodity", "year"])
    df["yield_lag1"] = (
        df.groupby(["fips", "commodity"])["yield_bu_acre"].shift(1)
    )

    logger.info("Feature engineering complete. Shape: %s", df.shape)
    return df


# ── Column lists ──────────────────────────────────────────────────────────────

WEATHER_FEATURES = [
    "gs_tavg_f",
    "gs_tmax_f",
    "gs_tmin_f",
    "gs_precip_in",
    "gs_gdd",
    "gs_precip_variance",
    "gs_temp_variance",
    "gs_temp_range",
    "precip_deviation",
    "heat_stress",
]

SOIL_FEATURES = [
    "om_pct",
    "sand_pct",
    "silt_pct",
    "clay_pct",
    "ph",
    "cec",
    "k_sat",
    "soil_quality_index",
    "drainage_score",
]

BASE_FEATURES = WEATHER_FEATURES + SOIL_FEATURES + ["crop_corn", "year"]
LAG_FEATURES  = ["yield_lag1"]


def get_feature_columns(
    df: pd.DataFrame,
    include_lag: bool = True,
) -> List[str]:
    """
    Return the ordered list of feature columns present in *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix (after :func:`build_features`).
    include_lag : bool
        If ``True`` and ``yield_lag1`` is present, append it.

    Returns
    -------
    List[str]
    """
    cols = BASE_FEATURES + (LAG_FEATURES if include_lag else [])
    available = [c for c in cols if c in df.columns]
    missing   = [c for c in cols if c not in df.columns]
    if missing:
        logger.warning("Feature columns not in DataFrame: %s", missing)
    return available


def save_features(df: pd.DataFrame, path=None) -> None:
    """Persist the engineered feature set as a Parquet file."""
    from pathlib import Path
    from config.settings import PROCESSED_DATA_DIR
    if path is None:
        path = PROCESSED_DATA_DIR / "features.parquet"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved feature set → %s  (%d rows)", path, len(df))


# ── Internal helpers ──────────────────────────────────────────────────────────

def _minmax(s: pd.Series) -> pd.Series:
    """Min-max scale a Series to [0, 1]."""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)
