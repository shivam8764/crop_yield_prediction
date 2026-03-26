"""
Generate realistic synthetic sample data for the crop yield prediction project.

Produces three CSV files in ``data/raw/sample/``:

  - ``usda_yields.csv``   — county-level CORN and SOYBEANS yields (2010-2022)
  - ``noaa_weather.csv``  — monthly weather records (all 12 months)
  - ``ssurgo_soil.csv``   — static soil composition per county

All values are based on real Corn Belt statistics with added controlled noise
so that the ML pipeline produces sensible, non-trivial results.

Usage:
    python scripts/generate_sample_data.py
    python scripts/generate_sample_data.py --seed 123 --output data/raw/sample
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── County metadata ───────────────────────────────────────────────────────────
# (state_fips, county_fips_3, state_alpha, county_name,
#  lat_approx, corn_base_adj, precip_base_in, temp_base_f)
COUNTIES = [
    # Iowa (IA) — major corn/soy producer
    ("19", "001", "IA", "Adair",       41.3,  2.0, 3.6, 72.0),
    ("19", "003", "IA", "Adams",       41.0,  2.2, 3.7, 72.5),
    ("19", "005", "IA", "Allamakee",   43.3, -1.0, 3.4, 70.0),
    ("19", "007", "IA", "Appanoose",   40.7,  1.8, 3.8, 73.0),
    ("19", "009", "IA", "Audubon",     41.7,  2.5, 3.5, 71.5),
    ("19", "011", "IA", "Benton",      42.1,  3.0, 3.7, 71.8),
    ("19", "013", "IA", "Black Hawk",  42.5,  2.8, 3.6, 71.0),
    ("19", "015", "IA", "Boone",       42.1,  4.0, 3.8, 72.2),
    ("19", "017", "IA", "Bremer",      42.8,  2.5, 3.5, 70.8),
    ("19", "019", "IA", "Buchanan",    42.5,  3.2, 3.6, 71.2),
    # Illinois (IL) — highest corn yields
    ("17", "001", "IL", "Adams",       40.0,  5.5, 4.0, 74.0),
    ("17", "007", "IL", "Boone",       42.3,  4.0, 3.8, 72.5),
    ("17", "011", "IL", "Bureau",      41.3,  5.0, 3.9, 73.5),
    ("17", "019", "IL", "Champaign",   40.1,  8.0, 4.1, 75.0),
    ("17", "021", "IL", "Christian",   39.5,  7.5, 4.0, 75.5),
    ("17", "039", "IL", "De Kalb",     41.9,  6.0, 3.9, 73.0),
    ("17", "041", "IL", "De Witt",     40.2,  7.0, 4.0, 74.5),
    ("17", "053", "IL", "Ford",        40.6,  7.8, 4.0, 74.8),
    ("17", "057", "IL", "Fulton",      40.5,  6.0, 3.9, 74.0),
    ("17", "073", "IL", "Henry",       41.3,  5.5, 3.9, 73.5),
    # Indiana (IN)
    ("18", "001", "IN", "Adams",       40.7,  3.5, 3.8, 73.5),
    ("18", "005", "IN", "Bartholomew", 39.2,  4.0, 4.0, 74.5),
    ("18", "007", "IN", "Benton",      40.6,  6.5, 3.8, 73.8),
    ("18", "011", "IN", "Boone",       40.0,  5.0, 3.9, 74.0),
    ("18", "015", "IN", "Carroll",     40.6,  5.5, 3.8, 73.5),
    ("18", "017", "IN", "Cass",        40.8,  5.0, 3.7, 73.0),
    ("18", "023", "IN", "Clinton",     40.3,  5.5, 3.9, 73.8),
    ("18", "033", "IN", "DeKalb",      41.4,  4.0, 3.8, 72.5),
    ("18", "039", "IN", "Elkhart",     41.7,  2.5, 3.6, 71.5),
    ("18", "049", "IN", "Fulton",      41.0,  4.5, 3.7, 73.0),
    # Minnesota (MN) — cooler, shorter season
    ("27", "013", "MN", "Blue Earth",  43.9, -3.0, 3.4, 68.5),
    ("27", "015", "MN", "Brown",       44.2, -3.5, 3.3, 68.0),
    ("27", "019", "MN", "Carver",      44.8, -2.0, 3.5, 69.0),
    ("27", "027", "MN", "Clay",        46.9, -8.0, 3.0, 65.5),
    ("27", "037", "MN", "Dakota",      44.7, -2.0, 3.4, 69.0),
    ("27", "053", "MN", "Hubbard",     47.1,-12.0, 2.8, 63.0),
    ("27", "063", "MN", "Kandiyohi",   45.1, -4.0, 3.3, 68.0),
    ("27", "079", "MN", "Le Sueur",    44.4, -2.5, 3.4, 68.5),
    ("27", "103", "MN", "Nobles",      43.7, -4.0, 3.2, 68.0),
    ("27", "111", "MN", "Olmsted",     44.0, -1.5, 3.5, 69.5),
    # Ohio (OH)
    ("39", "003", "OH", "Allen",       40.8,  3.5, 3.7, 73.5),
    ("39", "011", "OH", "Auglaize",    40.6,  4.5, 3.8, 74.0),
    ("39", "023", "OH", "Crawford",    40.8,  3.8, 3.7, 73.5),
    ("39", "033", "OH", "Crawford",    41.2,  3.0, 3.7, 73.0),
    ("39", "041", "OH", "Delaware",    40.3,  4.0, 3.8, 74.0),
    ("39", "065", "OH", "Hardin",      40.7,  4.5, 3.8, 73.8),
    ("39", "083", "OH", "Knox",        40.4,  3.0, 3.8, 73.5),
    ("39", "109", "OH", "Miami",       39.9,  5.0, 3.9, 74.5),
    ("39", "125", "OH", "Paulding",    41.1,  4.5, 3.7, 73.5),
    ("39", "147", "OH", "Seneca",      41.1,  3.8, 3.7, 73.5),
    # Nebraska (NE) — drier western conditions
    ("31", "001", "NE", "Adams",       40.5, -2.0, 2.8, 74.0),
    ("31", "003", "NE", "Antelope",    42.2, -5.0, 2.5, 72.5),
    ("31", "011", "NE", "Boone",       41.8, -3.5, 2.6, 73.0),
    ("31", "021", "NE", "Burt",        41.9, -1.0, 3.0, 73.5),
    ("31", "025", "NE", "Colfax",      41.5, -1.5, 3.0, 74.0),
    ("31", "035", "NE", "Cuming",      42.0, -2.0, 2.9, 73.5),
    ("31", "053", "NE", "Dodge",       41.5,  0.0, 3.1, 74.0),
    ("31", "055", "NE", "Douglas",     41.3,  1.0, 3.2, 74.5),
    ("31", "077", "NE", "Greeley",     41.5, -6.0, 2.5, 73.0),
    ("31", "109", "NE", "Lancaster",   40.8,  0.5, 3.1, 74.5),
]

# Known year effects (national): 2012 drought, 2019 wet spring
YEAR_EFFECTS_CORN = {
    2010: 0,   2011: -5,  2012: -28,  2013: 5,
    2014: 10,  2015: 8,   2016: 12,   2017: 10,
    2018: 3,   2019: -8,  2020: 5,    2021: 4,
    2022: 0,
}
YEAR_EFFECTS_SOY = {y: v * 0.45 for y, v in YEAR_EFFECTS_CORN.items()}

# Base yields (2010 start), national trend
CORN_BASE_2010  = 160.0   # bu/acre
CORN_TREND      = 1.8     # bu/acre/year
SOY_BASE_2010   = 44.5
SOY_TREND       = 0.45

# Monthly temperature profiles (deviation from July peak, °F)
# Index 0 = January
_MONTHLY_TEMP_DELTA = np.array([
    -45, -42, -30, -12,  4,  15,  20,  18,   8,  -5, -22, -38
])
# Monthly precipitation factor (relative to mean)
_MONTHLY_PRECIP_FACTOR = np.array([
    0.60, 0.62, 0.75, 0.88, 1.05, 1.10, 1.08, 1.00, 0.90, 0.78, 0.70, 0.62
])


def _build_fips(state_fips: str, county_fips_3: str) -> str:
    return state_fips.zfill(2) + county_fips_3.zfill(3)


def generate_soil(rng: np.random.Generator) -> pd.DataFrame:
    """One row per county: static soil properties."""
    rows = []
    for sf, cf, state, county, lat, *_ in COUNTIES:
        fips = _build_fips(sf, cf)

        # Base soil quality varies by state
        state_om   = {"IA": 4.5, "IL": 3.8, "IN": 3.5, "MN": 4.2, "OH": 3.0, "NE": 2.8}
        base_om    = state_om.get(state, 3.5)
        om_pct     = float(np.clip(rng.normal(base_om, 0.6), 1.0, 8.0))

        # Texture: Corn Belt soils are silt-loam dominated
        sand       = float(np.clip(rng.normal(22, 8), 5, 65))
        clay       = float(np.clip(rng.normal(22, 6), 8, 40))
        silt       = 100.0 - sand - clay
        if silt < 10:
            silt, sand = 10.0, 90.0 - clay

        ph         = float(np.clip(rng.normal(6.6, 0.4), 5.5, 7.5))
        cec        = float(np.clip(rng.normal(18 + om_pct * 1.5, 3), 8, 40))
        k_sat      = float(np.clip(rng.normal(1.8, 0.6), 0.2, 5.0))

        drainage_probs = {
            "IA": ["Well drained", "Moderately well drained"],
            "IL": ["Well drained", "Moderately well drained", "Somewhat poorly drained"],
            "IN": ["Well drained", "Moderately well drained"],
            "MN": ["Moderately well drained", "Somewhat poorly drained", "Well drained"],
            "OH": ["Moderately well drained", "Somewhat poorly drained"],
            "NE": ["Well drained", "Somewhat excessively drained"],
        }
        drainage_opts = drainage_probs.get(state, ["Well drained", "Moderately well drained"])
        drainage = rng.choice(drainage_opts)

        rows.append({
            "fips": fips, "om_pct": round(om_pct, 2),
            "drainage_class": drainage,
            "sand_pct": round(sand, 1), "silt_pct": round(silt, 1),
            "clay_pct": round(clay, 1), "ph": round(ph, 2),
            "cec": round(cec, 1), "k_sat": round(k_sat, 2),
        })

    return pd.DataFrame(rows)


def generate_weather(years: range, rng: np.random.Generator) -> pd.DataFrame:
    """Monthly weather for every county-year combination."""
    rows = []
    for sf, cf, state, county, lat, _, precip_base, temp_base in COUNTIES:
        fips = _build_fips(sf, cf)

        # County-level random effect on temperature and precipitation
        temp_offset   = rng.normal(0, 1.5)
        precip_offset = rng.normal(0, 0.2)

        for year in years:
            # Year-level random effects
            yr_temp_anom   = rng.normal(0, 1.0)
            yr_precip_mult = rng.lognormal(0, 0.12)   # multiplicative noise

            for month in range(1, 13):
                m_idx  = month - 1
                tavg_f = (
                    temp_base
                    + _MONTHLY_TEMP_DELTA[m_idx]
                    + temp_offset
                    + yr_temp_anom
                    + rng.normal(0, 0.8)
                )
                tmax_f = tavg_f + rng.uniform(8, 14)
                tmin_f = tavg_f - rng.uniform(8, 14)

                precip_in = float(np.clip(
                    precip_base
                    * _MONTHLY_PRECIP_FACTOR[m_idx]
                    * yr_precip_mult
                    + precip_offset
                    + rng.normal(0, 0.3),
                    0.0, 12.0,
                ))

                # 2012 drought — halve July/August precip for most counties
                if year == 2012 and month in (6, 7, 8):
                    precip_in *= rng.uniform(0.2, 0.55)
                    tavg_f    += rng.uniform(2, 5)
                    tmax_f    += rng.uniform(2, 5)

                rows.append({
                    "fips": fips, "year": year, "month": month,
                    "tmax_f": round(tmax_f, 1),
                    "tmin_f": round(tmin_f, 1),
                    "tavg_f": round(tavg_f, 1),
                    "precip_in": round(precip_in, 2),
                })

    return pd.DataFrame(rows)


def generate_yields(
    weather: pd.DataFrame,
    soil: pd.DataFrame,
    years: range,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Generate corn and soybean yields using a simple response-surface model.

    yield = base + trend × (year − 2010)
            + year_effect
            + county_effect   [fixed, drawn once per county]
            + β_rain × (gs_precip − 22)      # 22 in is optimal GS precip
            + β_temp × (gs_tavg − 72)         # 72°F is optimal GS avg temp
            + β_om × (om − 3.5)
            + ε
    """
    # Compute growing-season aggregates from monthly weather
    gs_months = [4, 5, 6, 7, 8, 9]
    gs = weather[weather["month"].isin(gs_months)].copy()
    gs_agg = (
        gs.groupby(["fips", "year"])
        .agg(gs_precip=("precip_in", "sum"), gs_tavg=("tavg_f", "mean"))
        .reset_index()
    )

    # County-level random effect (persistent across years)
    county_list = soil["fips"].unique()
    county_fx   = {
        fips: rng.normal(0, 8) for fips in county_list
    }

    rows = []
    for sf, cf, state, county, *_ in COUNTIES:
        fips = _build_fips(sf, cf)
        soil_row = soil[soil["fips"] == fips]
        if soil_row.empty:
            continue
        om_pct = float(soil_row["om_pct"].iloc[0])
        c_fx   = county_fx.get(fips, 0.0)

        for year in years:
            gs_row = gs_agg[(gs_agg["fips"] == fips) & (gs_agg["year"] == year)]
            if gs_row.empty:
                continue
            gs_precip = float(gs_row["gs_precip"].iloc[0])
            gs_tavg   = float(gs_row["gs_tavg"].iloc[0])

            trend_offset = year - 2010

            for crop in ("CORN", "SOYBEANS"):
                if crop == "CORN":
                    base        = CORN_BASE_2010
                    trend       = CORN_TREND
                    yr_fx       = YEAR_EFFECTS_CORN[year]
                    b_rain, b_temp, b_om = 1.4, -0.8, 3.5
                    noise_sd    = 9.0
                else:
                    base        = SOY_BASE_2010
                    trend       = SOY_TREND
                    yr_fx       = YEAR_EFFECTS_SOY[year]
                    b_rain, b_temp, b_om = 0.5, -0.3, 1.2
                    noise_sd    = 3.0
                    c_fx_scaled = c_fx * 0.30
                    c_fx        = c_fx_scaled      # scale county effect for soy

                yield_val = (
                    base
                    + trend * trend_offset
                    + yr_fx
                    + c_fx
                    + b_rain * (gs_precip - 22.0)
                    + b_temp * (gs_tavg   - 72.0)
                    + b_om   * (om_pct    - 3.5)
                    + rng.normal(0, noise_sd)
                )

                # Realistic clipping
                lo = 30.0  if crop == "CORN" else 15.0
                hi = 250.0 if crop == "CORN" else 70.0
                yield_val = float(np.clip(yield_val, lo, hi))

                rows.append({
                    "state_fips_code": sf.zfill(2),
                    "county_code":     cf.zfill(3),
                    "state_alpha":     state,
                    "county_name":     county,
                    "year":            year,
                    "commodity_desc":  crop,
                    "statisticcat_desc": "YIELD",
                    "unit_desc":       "BU / ACRE",
                    "source_desc":     "SURVEY",
                    "agg_level_desc":  "COUNTY",
                    "value":           round(yield_val, 1),
                })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample CSV data")
    parser.add_argument("--seed",   type=int,  default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "raw" / "sample",
    )
    args = parser.parse_args()

    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    rng   = np.random.default_rng(args.seed)
    years = range(2010, 2023)

    print("Generating soil data …")
    soil = generate_soil(rng)
    soil.to_csv(output_dir / "ssurgo_soil.csv", index=False)
    print(f"  → {len(soil)} county records")

    print("Generating weather data …")
    weather = generate_weather(years, rng)
    weather.to_csv(output_dir / "noaa_weather.csv", index=False)
    print(f"  → {len(weather)} monthly records")

    print("Generating yield data …")
    yields = generate_yields(weather, soil, years, rng)
    yields.to_csv(output_dir / "usda_yields.csv", index=False)
    print(f"  → {len(yields)} yield records")

    print(f"\nSample data written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
