"""
ETL orchestration pipeline.

Runs: ingest → clean → join for all three data sources, producing a single
merged Parquet file ready for feature engineering.

Usage (Python API):
    from src.etl.pipeline import run
    merged = run(use_sample=True)

CLI entry point delegates here via main.py.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import CROPS, PROCESSED_DATA_DIR, YEARS
from src.etl import noaa_cdo, ssurgo, usda_nass

logger = logging.getLogger(__name__)


def run(
    use_sample: bool = True,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Execute the full ETL pipeline.

    Parameters
    ----------
    use_sample : bool
        If ``True`` (default), load from bundled sample CSVs.
        If ``False``, call the live APIs (requires API keys in environment).
    output_path : Path, optional
        Destination for the merged Parquet file.
        Defaults to ``data/processed/merged.parquet``.

    Returns
    -------
    pd.DataFrame
        Merged dataset with columns from all three sources.
    """
    if output_path is None:
        output_path = PROCESSED_DATA_DIR / "merged.parquet"

    # ── Ingest ────────────────────────────────────────────────────────────────
    logger.info("=== [1/4] USDA NASS ingest ===")
    raw_usda = usda_nass.load_sample() if use_sample else _fetch_usda_api()

    logger.info("=== [2/4] NOAA CDO ingest ===")
    raw_noaa = noaa_cdo.load_sample() if use_sample else _fetch_noaa_api()

    logger.info("=== [3/4] SSURGO ingest ===")
    raw_soil = ssurgo.load_sample()        # always file-based

    # ── Clean ─────────────────────────────────────────────────────────────────
    logger.info("=== [4/4] Clean & transform ===")
    yields      = usda_nass.clean(raw_usda)
    weather_mo  = noaa_cdo.clean(raw_noaa)
    soil        = ssurgo.clean(raw_soil)

    weather_gs  = noaa_cdo.aggregate_growing_season(weather_mo)

    # ── Join ──────────────────────────────────────────────────────────────────
    logger.info("Joining on FIPS + year ...")

    n_yields = len(yields)
    merged = (
        yields
        .merge(weather_gs, on=["fips", "year"], how="inner")
        .merge(soil,       on="fips",            how="left")
    )

    n_dropped = n_yields - len(merged)
    logger.info(
        "Join: %d yield rows → %d merged (%d dropped / %.1f%% without weather match)",
        n_yields, len(merged), n_dropped,
        n_dropped / max(n_yields, 1) * 100,
    )

    # ── Quality checks ────────────────────────────────────────────────────────
    _assert_quality(merged)

    # ── Persist ───────────────────────────────────────────────────────────────
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info(
        "Saved merged dataset → %s  (%d rows × %d cols)",
        output_path, *merged.shape,
    )
    return merged


# ── Private helpers ────────────────────────────────────────────────────────────

def _assert_quality(df: pd.DataFrame) -> None:
    """Raise or warn on obvious data quality issues in the merged frame."""
    assert "yield_bu_acre" in df.columns, "Target column missing after join"
    assert df["yield_bu_acre"].isna().sum() == 0, "NaN values in target column"
    assert df["fips"].str.len().eq(5).all(), "FIPS codes must be exactly 5 digits"

    null_frac = df.isnull().mean()
    high_null = null_frac[null_frac > 0.30]
    if not high_null.empty:
        logger.warning(
            "Columns with >30%% null values (consider imputation): %s",
            high_null.to_dict(),
        )


def _fetch_usda_api() -> pd.DataFrame:
    """Batch-fetch all crops × years from the USDA NASS API."""
    frames = []
    for crop in CROPS:
        for year in YEARS:
            try:
                df = usda_nass.fetch_from_api(crop=crop, year=year)
                if not df.empty:
                    frames.append(df)
            except Exception as exc:
                logger.error(
                    "USDA API error (crop=%s, year=%d): %s", crop, year, exc
                )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fetch_noaa_api() -> pd.DataFrame:
    """
    Fetch weather data from NOAA CDO for all counties and years.

    In a production system this iterates over every unique FIPS × year
    pair found in the USDA dataset and pages through the CDO API.
    Implement pagination (offset / limit) and county-level station
    aggregation as needed.
    """
    raise NotImplementedError(
        "Live NOAA CDO batch fetch is not yet implemented. "
        "Run with --sample, or implement county-year iteration with CDO pagination."
    )
