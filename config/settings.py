"""Project-wide configuration and settings."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Root paths ────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = RAW_DATA_DIR / "sample"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# ── API credentials (from environment) ───────────────────────────────────────
USDA_NASS_API_KEY: str = os.getenv("USDA_NASS_API_KEY", "")
NOAA_CDO_TOKEN: str = os.getenv("NOAA_CDO_TOKEN", "")

# ── API base URLs ─────────────────────────────────────────────────────────────
USDA_NASS_BASE_URL = "https://quickstats.nass.usda.gov/api"
NOAA_CDO_BASE_URL = "https://www.ncdc.noaa.gov/cdo-web/api/v2"

# ── Domain constants ──────────────────────────────────────────────────────────
CROPS = ["CORN", "SOYBEANS"]
YEARS = list(range(2010, 2023))          # 2010 – 2022 inclusive
ALL_MONTHS = list(range(1, 13))
GROWING_SEASON_MONTHS = [4, 5, 6, 7, 8, 9]  # April – September

# ── Model hyper-parameters ────────────────────────────────────────────────────
RANDOM_STATE = 42
CV_FOLDS = 5
TEST_SIZE = 0.20

# ── Column conventions ────────────────────────────────────────────────────────
TARGET_COLUMN = "yield_bu_acre"
ID_COLUMNS = ["fips", "state", "county", "year", "commodity"]
