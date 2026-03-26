"""
USDA NASS Quick Stats ETL module.

Handles ingestion and cleaning of USDA National Agricultural Statistics
Service county-level crop yield data.

Real API: https://quickstats.nass.usda.gov/api
  GET /api_GET/?key=<KEY>&source_desc=SURVEY&commodity_desc=CORN&
      statisticcat_desc=YIELD&unit_desc=BU+/+ACRE&agg_level_desc=COUNTY&
      year=2022&format=JSON
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from config.settings import (
    CROPS,
    SAMPLE_DATA_DIR,
    USDA_NASS_API_KEY,
    USDA_NASS_BASE_URL,
)

logger = logging.getLogger(__name__)

# Maps raw API / sample-CSV column names → project convention
_RENAME = {
    "state_fips_code": "state_fips",
    "county_code":     "county_fips_3",
    "state_alpha":     "state",
    "county_name":     "county",
    "commodity_desc":  "commodity",
    "value":           "yield_bu_acre",
}

# Columns to keep from a full API response before renaming
_API_KEEP = list(_RENAME.keys()) + ["year"]


def fetch_from_api(
    crop: str,
    year: int,
    state_fips: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch county-level yield data from USDA NASS Quick Stats API.

    Parameters
    ----------
    crop : str
        Commodity descriptor, e.g. ``"CORN"`` or ``"SOYBEANS"``.
    year : int
        Survey year.
    state_fips : str, optional
        Two-digit state FIPS to restrict query (e.g. ``"17"`` for Illinois).

    Returns
    -------
    pd.DataFrame
        Raw API response flattened to a DataFrame.

    Raises
    ------
    ValueError
        If ``USDA_NASS_API_KEY`` is not set.
    requests.HTTPError
        On a non-2xx API response.
    """
    if not USDA_NASS_API_KEY:
        raise ValueError(
            "USDA_NASS_API_KEY is not set. "
            "Register at https://quickstats.nass.usda.gov/api "
            "and export the key, or pass --sample to use bundled data."
        )

    params = {
        "key":               USDA_NASS_API_KEY,
        "source_desc":       "SURVEY",
        "sector_desc":       "CROPS",
        "group_desc":        "FIELD CROPS",
        "commodity_desc":    crop,
        "statisticcat_desc": "YIELD",
        "unit_desc":         "BU / ACRE",
        "agg_level_desc":    "COUNTY",
        "year":              year,
        "format":            "JSON",
    }
    if state_fips:
        params["state_fips_code"] = state_fips

    logger.info("USDA NASS API fetch: %s %d", crop, year)
    resp = requests.get(
        f"{USDA_NASS_BASE_URL}/api_GET/", params=params, timeout=30
    )
    resp.raise_for_status()

    records = resp.json().get("data", [])
    if not records:
        logger.warning("USDA API returned 0 records for %s %d", crop, year)
        return pd.DataFrame()

    return pd.DataFrame(records)


def load_sample(crop: Optional[str] = None) -> pd.DataFrame:
    """
    Load yield data from the bundled sample CSV.

    Parameters
    ----------
    crop : str, optional
        If supplied, filter to that commodity (case-insensitive).

    Returns
    -------
    pd.DataFrame
    """
    path = SAMPLE_DATA_DIR / "usda_yields.csv"
    logger.info("Loading sample USDA data from %s", path)
    df = pd.read_csv(path, dtype={"state_fips_code": str, "county_code": str})
    if crop:
        df = df[df["commodity_desc"].str.upper() == crop.upper()]
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and normalise raw USDA NASS yield data.

    Handles both live API responses and sample CSVs.  Steps:

    1. Lowercase / strip column names.
    2. Rename API columns to project convention.
    3. Build a 5-digit FIPS code from state + county FIPS parts.
    4. Parse numeric yield values; drop suppressed ``(D)`` entries.
    5. Filter to known crops and plausible yield bounds.
    6. Deduplicate on ``(fips, year, commodity)``.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data from :func:`fetch_from_api` or :func:`load_sample`.

    Returns
    -------
    pd.DataFrame
        Columns: ``fips``, ``state``, ``county``, ``year``,
        ``commodity``, ``yield_bu_acre``.
    """
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()

    # Detect and rename API/sample format columns
    if "value" in df.columns and "yield_bu_acre" not in df.columns:
        # API or sample CSV that carries raw API column names
        if "commodity_desc" in df.columns:
            keep = [c for c in _API_KEEP if c in df.columns]
            df = df[keep]
        df = df.rename(columns=_RENAME)
    # else: assume columns are already in project convention

    # Build 5-digit FIPS
    if "state_fips" in df.columns and "county_fips_3" in df.columns:
        df["state_fips"]    = df["state_fips"].astype(str).str.zfill(2)
        df["county_fips_3"] = df["county_fips_3"].astype(str).str.zfill(3)
        df["fips"] = df["state_fips"] + df["county_fips_3"]
    elif "fips" in df.columns:
        df["fips"] = df["fips"].astype(str).str.zfill(5)
    else:
        raise ValueError("Cannot determine FIPS code — expected 'fips' or 'state_fips'+'county_fips_3'")

    # Parse yield — remove commas, drop suppressed / missing values
    df["yield_bu_acre"] = (
        df["yield_bu_acre"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    suppressed = {"(D)", "(Z)", "(NA)", "(L)", "nan", "", "N/A"}
    df = df[~df["yield_bu_acre"].isin(suppressed)]
    df["yield_bu_acre"] = pd.to_numeric(df["yield_bu_acre"], errors="coerce")
    df = df.dropna(subset=["yield_bu_acre"])

    # Normalise commodity
    df["commodity"] = df["commodity"].str.upper().str.strip()
    df = df[df["commodity"].isin(CROPS)]

    # Year
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    # Plausibility filter: county-level yields outside [10, 400] bu/acre are errors
    df = df[(df["yield_bu_acre"] > 10) & (df["yield_bu_acre"] < 400)]

    df = df[["fips", "state", "county", "year", "commodity", "yield_bu_acre"]]
    df = df.drop_duplicates(subset=["fips", "year", "commodity"])
    df = df.reset_index(drop=True)

    logger.info(
        "USDA clean: %d records | %d unique (fips, year, crop) combos",
        len(df),
        df.drop_duplicates(["fips", "year", "commodity"]).shape[0],
    )
    return df
