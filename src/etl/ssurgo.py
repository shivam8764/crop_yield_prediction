"""
SSURGO Soil Data ETL module.

Loads and cleans SSURGO (Soil Survey Geographic Database) tabular exports.
Soil properties are static at the county level (no year dimension).

Real data portal: https://websoilsurvey.sc.egov.usda.gov/App/HomePage.htm
Bulk downloads:   https://nrcs.app.box.com/v/soils
"""

import logging

import pandas as pd

from config.settings import SAMPLE_DATA_DIR

logger = logging.getLogger(__name__)

# Drainage class → numeric productivity score
# Source: USDA-NRCS drainage class definitions
_DRAINAGE_SCORES = {
    "Excessively drained":          0.50,
    "Somewhat excessively drained": 0.70,
    "Well drained":                 1.00,
    "Moderately well drained":      0.85,
    "Somewhat poorly drained":      0.60,
    "Poorly drained":               0.30,
    "Very poorly drained":          0.10,
}


def load_sample() -> pd.DataFrame:
    """Load soil data from the bundled sample CSV."""
    path = SAMPLE_DATA_DIR / "ssurgo_soil.csv"
    logger.info("Loading sample SSURGO data from %s", path)
    return pd.read_csv(path, dtype={"fips": str})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw SSURGO soil data.

    Expected input columns::

        fips, om_pct, drainage_class, sand_pct, silt_pct, clay_pct,
        ph, cec, k_sat

    Steps:

    1. Normalise column names.
    2. Cast numeric columns; apply plausibility bounds.
    3. Normalise sand / silt / clay fractions to sum to 100 %.
    4. Map drainage class to a numeric ``drainage_score``.
    5. Deduplicate on ``fips``.

    Returns
    -------
    pd.DataFrame
        One row per county (``fips``).
    """
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()

    df["fips"] = df["fips"].astype(str).str.zfill(5)

    numeric_cols = ["om_pct", "sand_pct", "silt_pct", "clay_pct", "ph", "cec", "k_sat"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Plausibility bounds
    df = df[
        df["om_pct"].between(0.0, 20.0)
        & df["ph"].between(3.0,   9.0)
        & df["sand_pct"].between(0, 100)
        & df["silt_pct"].between(0, 100)
        & df["clay_pct"].between(0, 100)
    ]

    # Renormalise texture fractions to exactly 100 %
    texture_sum = df[["sand_pct", "silt_pct", "clay_pct"]].sum(axis=1)
    texture_sum = texture_sum.replace(0, 1)          # avoid div-by-zero
    df["sand_pct"] = df["sand_pct"] / texture_sum * 100.0
    df["silt_pct"] = df["silt_pct"] / texture_sum * 100.0
    df["clay_pct"] = df["clay_pct"] / texture_sum * 100.0

    # Map drainage class to numeric score
    df["drainage_score"] = (
        df["drainage_class"].str.strip().map(_DRAINAGE_SCORES).fillna(0.50)
    )

    df = df.drop_duplicates(subset=["fips"])
    df = df.reset_index(drop=True)

    logger.info("SSURGO clean: %d county records", len(df))
    return df
