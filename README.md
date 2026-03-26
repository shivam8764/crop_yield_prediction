# Crop Yield Prediction

> County-level corn and soybean yield forecasting for the US Corn Belt using
> a reproducible data-engineering and ML pipeline built on three public
> government data sources.

## Overview

This project predicts annual crop yields (bushels per acre) at the US county
level by combining:

| Source | What it provides |
|--------|-----------------|
| **USDA NASS Quick Stats** | Historical county-level corn & soybean yields |
| **NOAA CDO (GSOM)** | Monthly weather: temperature, precipitation |
| **SSURGO** | Soil composition, drainage class, organic matter |

All three sources are joined on a 5-digit county FIPS code, engineered into a
feature matrix, and fed into four scikit-learn regression models evaluated
with 5-fold cross-validation.

**Best model (Gradient Boosting): CV RMSE ≈ 7.8 bu/acre, R² ≈ 0.984**

---

## Table of Contents

- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Data Sources & Sample Data](#data-sources--sample-data)
- [Pipeline Architecture](#pipeline-architecture)
- [Feature Engineering](#feature-engineering)
- [Models & Results](#models--results)
- [Running Tests](#running-tests)
- [Using Live APIs](#using-live-apis)
- [Configuration](#configuration)
- [License](#license)

---

## Project Structure

```
crop_yield_prediction/
│
├── config/
│   └── settings.py               # Paths, API endpoints, global constants
│
├── data/
│   ├── raw/
│   │   └── sample/               # Bundled synthetic CSVs (60 counties, 2010-2022)
│   │       ├── usda_yields.csv   # 1,560 yield records — USDA API column format
│   │       ├── noaa_weather.csv  # 9,360 monthly weather records
│   │       └── ssurgo_soil.csv   # 60 county soil records
│   └── processed/                # Generated Parquet files (git-ignored)
│
├── models/                       # Pickled trained models (git-ignored)
│
├── results/
│   ├── figures/                  # Evaluation plots (git-ignored)
│   └── metrics.json              # CV results (git-ignored)
│
├── scripts/
│   └── generate_sample_data.py   # Regenerates sample CSVs from scratch
│
├── src/
│   ├── etl/
│   │   ├── usda_nass.py          # USDA Quick Stats: fetch_from_api / load_sample / clean
│   │   ├── noaa_cdo.py           # NOAA CDO: fetch, clean, growing-season aggregation, GDD
│   │   ├── ssurgo.py             # SSURGO soil: load, clean, drainage scoring
│   │   └── pipeline.py           # Orchestrator: ingest → clean → join → Parquet
│   │
│   ├── features/
│   │   ├── engineering.py        # Derived features (GDD, soil index, lag yield, …)
│   │   └── selection.py          # Variance filter, correlation filter, RF importance
│   │
│   └── models/
│       ├── train.py              # k-fold CV benchmark + model persistence
│       └── evaluate.py           # Metrics, RMSE/R² comparison, residual & trend plots
│
├── tests/
│   ├── test_etl.py               # 23 ETL unit + integration tests
│   ├── test_features.py          # 14 feature engineering & selection tests
│   └── test_models.py            # 15 training, evaluation, serialisation tests
│
├── main.py                       # CLI entry point
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

---

## Quick Start

### 1 — Clone and install

```bash
git clone https://github.com/shivam8764/crop_yield_prediction.git
cd crop_yield_prediction

# pip
pip install -r requirements.txt

# or Poetry
poetry install
```

### 2 — Run the full pipeline on bundled sample data

```bash
python main.py run-all
```

This runs all four stages in sequence and takes about 15–30 seconds:

```
[ETL]      1,560 rows × 22 cols  → data/processed/merged.parquet
[FEATURES] 22 feature columns    → data/processed/features.parquet
[TRAIN]    52-pass CV benchmark
[PLOTS]    7 figures             → results/figures/
```

### 3 — Run individual stages

```bash
python main.py etl                  # Ingest + clean + merge only
python main.py features             # Feature engineering only
python main.py train                # Train all models (corn + soybeans combined)
python main.py train --crop CORN    # Train on corn only
python main.py run-all --log-level DEBUG   # Verbose output
```

---

## Data Sources & Sample Data

### Bundled sample data

Since API keys are required for the live endpoints, the repository ships with
pre-generated realistic synthetic CSVs in `data/raw/sample/`.  The generator
(`scripts/generate_sample_data.py`) uses a response-surface yield model that
encodes:

- National yield trend (+1.8 bu/acre/year for corn since 2010)
- Known climate shocks (2012 Corn Belt drought: −28 bu/acre)
- State-level base yield differences (IL > IN > IA > OH > NE > MN)
- County-level random effects (persistent soil/microclimate signal)
- Month-level temperature and precipitation variability

Regenerate with a different seed:
```bash
python scripts/generate_sample_data.py --seed 99 --output data/raw/sample
```

### Live API access

| Service | Free key | Docs |
|---------|----------|------|
| USDA NASS Quick Stats | [quickstats.nass.usda.gov/api](https://quickstats.nass.usda.gov/api#param_definition) | REST JSON |
| NOAA CDO | [ncdc.noaa.gov/cdo-web/token](https://www.ncdc.noaa.gov/cdo-web/token) | REST JSON |
| SSURGO | [websoilsurvey.sc.egov.usda.gov](https://websoilsurvey.sc.egov.usda.gov) | CSV download |

Set keys in a `.env` file (see [Using Live APIs](#using-live-apis)).

---

## Pipeline Architecture

```
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  USDA NASS   │   │   NOAA CDO   │   │   SSURGO     │
│  Quick Stats │   │  (GSOM data) │   │  Soil DB     │
└──────┬───────┘   └──────┬───────┘   └──────┬───────┘
       │ fetch/load        │ fetch/load        │ load
       ▼                   ▼                   ▼
  usda_nass.clean()   noaa_cdo.clean()    ssurgo.clean()
       │              + aggregate_gs()         │
       │  (fips,year,commodity,yield)          │
       │              (fips,year,gs_*)    (fips,soil_*)
       └──────────────────┬────────────────────┘
                          │  INNER JOIN on fips+year
                          │  LEFT  JOIN on fips
                          ▼
                   merged.parquet
                          │
                 engineering.build_features()
                          │
              ┌───────────┴──────────────┐
              │  Feature selection       │
              │  (variance + corr)       │
              └───────────┬──────────────┘
                          │
              ┌───────────┴──────────────────────────┐
              │   5-fold cross-validation             │
              │                                       │
              │  LinearRegression  Ridge              │
              │  RandomForest      GradientBoosting   │
              └───────────┬──────────────────────────┘
                          │
               results/metrics.json
               models/<best>.pkl
               results/figures/*.png
```

---

## Feature Engineering

| Feature | Source | Description |
|---------|--------|-------------|
| `gs_tavg_f` | NOAA | Mean temperature during growing season (Apr–Sep), °F |
| `gs_tmax_f` | NOAA | Mean daily max temperature, growing season, °F |
| `gs_tmin_f` | NOAA | Mean daily min temperature, growing season, °F |
| `gs_precip_in` | NOAA | Total precipitation, growing season, inches |
| `gs_gdd` | NOAA | Cumulative growing degree days (base 50 °F, cap 86 °F) |
| `gs_temp_range` | NOAA | Mean diurnal temperature range (tmax − tmin) |
| `gs_precip_variance` | NOAA | Month-to-month precipitation variance |
| `gs_temp_variance` | NOAA | Month-to-month average temperature variance |
| `precip_deviation` | NOAA | Precipitation anomaly from county multi-year mean |
| `heat_stress` | NOAA | Degrees above 77 °F corn optimum (clipped at 0) |
| `om_pct` | SSURGO | Soil organic matter percentage |
| `sand_pct` / `silt_pct` / `clay_pct` | SSURGO | Texture fractions (normalised to 100 %) |
| `ph` | SSURGO | Soil pH |
| `cec` | SSURGO | Cation exchange capacity |
| `k_sat` | SSURGO | Saturated hydraulic conductivity |
| `drainage_score` | SSURGO | Numeric productivity score mapped from drainage class |
| `soil_quality_index` | SSURGO | Composite: 0.4×OM + 0.3×drainage + 0.15×silt − 0.15×clay |
| `crop_corn` | USDA | Binary indicator: 1 = CORN, 0 = SOYBEANS |
| `year` | USDA | Calendar year (captures national trend) |
| `yield_lag1` | USDA | Previous-year yield for same county + crop |

---

## Models & Results

All models evaluated with **5-fold cross-validation** on the combined
corn + soybean dataset (n = 1,440 after dropping lag-NaN rows).

| Model | CV RMSE (bu/acre) | CV R² | Train R² |
|-------|:-----------------:|:-----:|:--------:|
| Linear Regression | 9.84 ± 0.40 | 0.974 | 0.978 |
| Ridge (α = 10) | 9.86 ± 0.39 | 0.974 | 0.978 |
| Random Forest (200 trees) | 8.00 ± 0.59 | 0.983 | 0.997 |
| **Gradient Boosting** ✓ | **7.83 ± 0.56** | **0.984** | **0.999** |

Saved artifacts:
- `results/metrics.json` — full CV results for all models
- `models/gradient_boosting.pkl` — best model, ready for inference
- `results/figures/` — 7 evaluation plots (RMSE/R² comparison, actual vs
  predicted, residuals, feature importances, yield trends by state)

**Inference example:**

```python
import pickle, pandas as pd

model = pickle.load(open("models/gradient_boosting.pkl", "rb"))
X_new = pd.DataFrame([{
    "gs_tavg_f": 72.5, "gs_precip_in": 21.0, "gs_gdd": 2450,
    "gs_temp_range": 18.0, "gs_precip_variance": 1.2, "gs_temp_variance": 5.0,
    "precip_deviation": -1.0, "heat_stress": 2.5,
    "om_pct": 4.0, "sand_pct": 22.0, "silt_pct": 56.0, "clay_pct": 22.0,
    "ph": 6.7, "cec": 22.0, "k_sat": 1.8,
    "soil_quality_index": 0.75, "drainage_score": 1.0,
    "crop_corn": 1, "year": 2023,
}])
print(model.predict(X_new))   # → [~175 bu/acre]
```

---

## Running Tests

```bash
# All 52 tests
pytest

# Verbose with coverage
pytest --cov=src --cov-report=term-missing

# One module at a time
pytest tests/test_etl.py -v
pytest tests/test_features.py -v
pytest tests/test_models.py -v
```

All tests run without network access (sample data only).

---

## Using Live APIs

1. Create a `.env` file in the project root:

```ini
USDA_NASS_API_KEY=your_usda_key_here
NOAA_CDO_TOKEN=your_noaa_token_here
```

2. Run with `--no-sample`:

```bash
python main.py run-all --no-sample
```

**Note:** The NOAA CDO batch-fetch helper (`src/etl/pipeline._fetch_noaa_api`)
is scaffolded but not fully implemented — the county × year × pagination loop
should be added to match your specific use case (rate limits: 1,000
requests/day on the free tier).

---

## Configuration

All tuneable constants live in `config/settings.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `CROPS` | `["CORN", "SOYBEANS"]` | Commodities to process |
| `YEARS` | `2010–2022` | Year range |
| `GROWING_SEASON_MONTHS` | `[4,5,6,7,8,9]` | Apr–Sep |
| `RANDOM_STATE` | `42` | Global RNG seed |
| `CV_FOLDS` | `5` | Cross-validation folds |
| `GDD_BASE_F` | `50 °F` | Corn GDD base temperature |
| `GDD_MAX_F` | `86 °F` | Corn GDD upper stress threshold |

---

## License

MIT — see [LICENSE](LICENSE) if present, or use freely with attribution.
