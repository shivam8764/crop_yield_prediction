"""
NOAA Climate Data Online (CDO) ETL module.

Downloads monthly weather summaries (GSOM dataset) for US counties and
computes growing-season aggregate features.

API docs: https://www.ncdc.noaa.gov/cdo-web/webservices/v2
Token:    https://www.ncdc.noaa.gov/cdo-web/token
"""

import logging
from typing import Optional

import pandas as pd
import requests

from config.settings import (
    GROWING_SEASON_MONTHS,
    NOAA_CDO_BASE_URL,
    NOAA_CDO_TOKEN,
    SAMPLE_DATA_DIR,
)

logger = logging.getLogger(__name__)

# GDD constants for corn (°F)
GDD_BASE_F: float = 50.0
GDD_MAX_F:  float = 86.0   # upper stress threshold


def fetch_from_api(
    fips: str,
    year: int,
    dataset_id: str = "GSOM",
) -> pd.DataFrame:
    """
    Fetch monthly weather summaries from NOAA CDO for a single county-year.

    The GSOM (Global Summary of Month) dataset provides station-aggregated
    monthly values for TAVG, TMAX, TMIN, and PRCP.

    Parameters
    ----------
    fips : str
        5-digit county FIPS code.
    year : int
        Data year.
    dataset_id : str
        CDO dataset identifier (default ``"GSOM"``).

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        If ``NOAA_CDO_TOKEN`` is not set.
    """
    if not NOAA_CDO_TOKEN:
        raise ValueError(
            "NOAA_CDO_TOKEN is not set. "
            "Request a token at https://www.ncdc.noaa.gov/cdo-web/token "
            "or use --sample."
        )

    headers = {"token": NOAA_CDO_TOKEN}
    params = {
        "datasetid":  dataset_id,
        "locationid": f"FIPS:{fips}",
        "startdate":  f"{year}-01-01",
        "enddate":    f"{year}-12-31",
        "datatypeid": "TAVG,TMAX,TMIN,PRCP",
        "units":      "standard",
        "limit":      1000,
    }
    logger.info("NOAA CDO fetch: fips=%s year=%d", fips, year)
    resp = requests.get(
        f"{NOAA_CDO_BASE_URL}/data",
        headers=headers,
        params=params,
        timeout=30,
    )
    resp.raise_for_status()
    return pd.DataFrame(resp.json().get("results", []))


def load_sample() -> pd.DataFrame:
    """Load monthly weather data from the bundled sample CSV."""
    path = SAMPLE_DATA_DIR / "noaa_weather.csv"
    logger.info("Loading sample NOAA data from %s", path)
    return pd.read_csv(path, dtype={"fips": str})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw NOAA weather data and append a monthly GDD estimate.

    Expects at minimum: ``fips``, ``year``, ``month``,
    ``tmax_f``, ``tmin_f``, ``tavg_f``, ``precip_in``.

    Returns
    -------
    pd.DataFrame
        One row per ``(fips, year, month)`` with a ``gdd_monthly`` column.
    """
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()

    required = ["fips", "year", "month", "tmax_f", "tmin_f", "tavg_f", "precip_in"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"NOAA data missing required columns: {missing}")

    df["fips"]  = df["fips"].astype(str).str.zfill(5)
    df["year"]  = pd.to_numeric(df["year"],  errors="coerce").astype("Int64")
    df["month"] = pd.to_numeric(df["month"], errors="coerce").astype("Int64")

    for col in ["tmax_f", "tmin_f", "tavg_f", "precip_in"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Plausibility filters
    df = df[
        df["tmax_f"].between(-60, 130)
        & df["tmin_f"].between(-60, 120)
        & (df["precip_in"] >= 0)
        & (df["precip_in"] < 30)
    ]

    # Monthly GDD estimate: daily-avg × days-in-month (capped temps)
    eff_max = df["tmax_f"].clip(upper=GDD_MAX_F)
    eff_min = df["tmin_f"].clip(lower=GDD_BASE_F)
    df["gdd_daily"] = ((eff_max + eff_min) / 2.0 - GDD_BASE_F).clip(lower=0)

    date_str = (
        df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2) + "-01"
    )
    days_in_month = pd.to_datetime(date_str, errors="coerce").dt.days_in_month
    df["gdd_monthly"] = df["gdd_daily"] * days_in_month

    df = df.dropna(subset=["fips", "year", "month"])
    df = df.drop_duplicates(subset=["fips", "year", "month"])
    df = df.reset_index(drop=True)

    logger.info("NOAA clean: %d monthly records", len(df))
    return df


def aggregate_growing_season(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate cleaned monthly NOAA data to growing-season summaries.

    Growing season is defined as April – September
    (``GROWING_SEASON_MONTHS`` in settings).

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`clean`.

    Returns
    -------
    pd.DataFrame
        One row per ``(fips, year)`` with columns:

        - ``gs_tavg_f``          — mean growing-season avg temperature
        - ``gs_tmax_f``          — mean growing-season max temperature
        - ``gs_tmin_f``          — mean growing-season min temperature
        - ``gs_precip_in``       — total growing-season precipitation
        - ``gs_gdd``             — cumulative growing-season GDD
        - ``gs_precip_variance`` — month-to-month precip variance
        - ``gs_temp_variance``   — month-to-month avg-temp variance
    """
    gs = df[df["month"].isin(GROWING_SEASON_MONTHS)].copy()

    agg = (
        gs.groupby(["fips", "year"])
        .agg(
            gs_tavg_f=("tavg_f",      "mean"),
            gs_tmax_f=("tmax_f",      "mean"),
            gs_tmin_f=("tmin_f",      "mean"),
            gs_precip_in=("precip_in", "sum"),
            gs_gdd=("gdd_monthly",     "sum"),
            gs_precip_variance=("precip_in", "var"),
            gs_temp_variance=("tavg_f",      "var"),
            _n_months=("month",        "count"),
        )
        .reset_index()
    )

    # Drop county-years with fewer than 6 growing months (incomplete records)
    n_expected = len(GROWING_SEASON_MONTHS)
    agg = agg[agg["_n_months"] == n_expected].drop(columns=["_n_months"])

    logger.info(
        "NOAA growing-season aggregation: %d (fips, year) records", len(agg)
    )
    return agg
