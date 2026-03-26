"""
Tests for src/etl — ingest and clean functions.

Runs against the bundled sample CSVs and against small inline DataFrames
so tests stay fast and deterministic without network access.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make project root importable from tests/
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.etl import noaa_cdo, ssurgo, usda_nass
from src.etl.pipeline import _assert_quality, run


# ── USDA NASS ─────────────────────────────────────────────────────────────────

class TestUsdaNassClean:
    def _make_raw(self) -> pd.DataFrame:
        """Minimal raw dataframe mimicking API / sample format."""
        return pd.DataFrame({
            "state_fips_code": ["17",   "17",    "19"],
            "county_code":     ["001",  "001",   "001"],
            "state_alpha":     ["IL",   "IL",    "IA"],
            "county_name":     ["Adams","Adams", "Adair"],
            "year":            [2020,    2020,    2021],
            "commodity_desc":  ["CORN", "SOYBEANS", "CORN"],
            "statisticcat_desc": ["YIELD"] * 3,
            "unit_desc":       ["BU / ACRE"] * 3,
            "value":           ["180.5",  "52.1",  "(D)"],
            "source_desc":     ["SURVEY"] * 3,
            "agg_level_desc":  ["COUNTY"] * 3,
        })

    def test_fips_construction(self):
        df = usda_nass.clean(self._make_raw())
        assert (df["fips"].str.len() == 5).all(), "FIPS must be 5 chars"
        assert "17001" in df["fips"].values

    def test_suppressed_values_dropped(self):
        """Rows with '(D)' yield should be dropped."""
        df = usda_nass.clean(self._make_raw())
        assert len(df) == 2            # only the two numeric rows survive

    def test_yield_is_numeric(self):
        df = usda_nass.clean(self._make_raw())
        assert pd.api.types.is_float_dtype(df["yield_bu_acre"])

    def test_required_columns_present(self):
        df = usda_nass.clean(self._make_raw())
        for col in ["fips", "state", "county", "year", "commodity", "yield_bu_acre"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_commodity_uppercase(self):
        raw = self._make_raw()
        raw["commodity_desc"] = raw["commodity_desc"].str.lower()
        df = usda_nass.clean(raw)
        assert df["commodity"].str.isupper().all()

    def test_plausibility_filter(self):
        """Yields outside [10, 400] bu/acre should be dropped."""
        raw = self._make_raw()
        raw.loc[0, "value"] = "5"     # below min
        raw.loc[1, "value"] = "500"   # above max
        # row 2 is suppressed — so result should be empty
        df = usda_nass.clean(raw)
        assert len(df) == 0

    def test_dedup_on_fips_year_crop(self):
        raw = pd.concat([self._make_raw(), self._make_raw()], ignore_index=True)
        raw["value"] = "160.0"        # make all rows valid
        df = usda_nass.clean(raw)
        assert df.duplicated(["fips", "year", "commodity"]).sum() == 0


class TestUsdaNassLoadSample:
    def test_sample_loads(self):
        df = usda_nass.load_sample()
        assert len(df) > 0

    def test_sample_cleans(self):
        raw = usda_nass.load_sample()
        cleaned = usda_nass.clean(raw)
        assert len(cleaned) > 0
        assert cleaned["yield_bu_acre"].notna().all()


# ── NOAA CDO ──────────────────────────────────────────────────────────────────

class TestNoaaCdoClean:
    def _make_raw(self) -> pd.DataFrame:
        rows = []
        for month in range(1, 13):
            rows.append({
                "fips": "17001", "year": 2020, "month": month,
                "tmax_f": 60 + month, "tmin_f": 40 + month,
                "tavg_f": 50 + month, "precip_in": 3.0,
            })
        return pd.DataFrame(rows)

    def test_fips_zero_padded(self):
        raw = self._make_raw()
        raw["fips"] = "1001"   # 4 digits
        df = noaa_cdo.clean(raw)
        assert (df["fips"].str.len() == 5).all()

    def test_gdd_column_created(self):
        df = noaa_cdo.clean(self._make_raw())
        assert "gdd_monthly" in df.columns
        assert (df["gdd_monthly"] >= 0).all()

    def test_out_of_range_temps_dropped(self):
        raw = self._make_raw()
        raw.loc[0, "tmax_f"] = 999    # impossible
        df = noaa_cdo.clean(raw)
        assert len(df) == 11           # one row removed

    def test_growing_season_aggregation(self):
        raw = self._make_raw()
        clean = noaa_cdo.clean(raw)
        agg = noaa_cdo.aggregate_growing_season(clean)
        assert len(agg) == 1
        expected_cols = [
            "fips", "year", "gs_tavg_f", "gs_tmax_f", "gs_tmin_f",
            "gs_precip_in", "gs_gdd",
        ]
        for col in expected_cols:
            assert col in agg.columns

    def test_incomplete_season_dropped(self):
        """A county-year with only 5 growing months should be excluded."""
        raw = self._make_raw()
        # Remove one growing-season month
        raw = raw[raw["month"] != 7].reset_index(drop=True)
        clean = noaa_cdo.clean(raw)
        agg   = noaa_cdo.aggregate_growing_season(clean)
        assert len(agg) == 0

    def test_sample_loads_and_cleans(self):
        raw   = noaa_cdo.load_sample()
        clean = noaa_cdo.clean(raw)
        agg   = noaa_cdo.aggregate_growing_season(clean)
        assert len(agg) > 0


# ── SSURGO ────────────────────────────────────────────────────────────────────

class TestSsurgoClean:
    def _make_raw(self) -> pd.DataFrame:
        return pd.DataFrame({
            "fips":           ["17001", "19001"],
            "om_pct":         [3.5,     4.2],
            "drainage_class": ["Well drained", "Moderately well drained"],
            "sand_pct":       [25.0,    20.0],
            "silt_pct":       [55.0,    60.0],
            "clay_pct":       [20.0,    20.0],
            "ph":             [6.8,     6.5],
            "cec":            [22.5,    24.0],
            "k_sat":          [1.8,     2.1],
        })

    def test_drainage_score_created(self):
        df = ssurgo.clean(self._make_raw())
        assert "drainage_score" in df.columns
        assert (df["drainage_score"].between(0, 1)).all()

    def test_texture_normalised(self):
        raw = self._make_raw()
        raw.loc[0, "sand_pct"] = 50.0  # will not sum to 100
        raw.loc[0, "silt_pct"] = 40.0
        raw.loc[0, "clay_pct"] = 40.0  # total = 130
        df = ssurgo.clean(raw)
        texture_sums = df[["sand_pct", "silt_pct", "clay_pct"]].sum(axis=1)
        assert (texture_sums.round(1) == 100.0).all()

    def test_fips_padded(self):
        raw = self._make_raw()
        raw["fips"] = raw["fips"].apply(lambda x: str(int(x)))  # strip leading zeros
        df = ssurgo.clean(raw)
        assert (df["fips"].str.len() == 5).all()

    def test_sample_loads_and_cleans(self):
        raw = ssurgo.load_sample()
        df  = ssurgo.clean(raw)
        assert len(df) > 0
        assert df.duplicated("fips").sum() == 0


# ── Pipeline integration ──────────────────────────────────────────────────────

class TestPipelineRun:
    def test_run_sample(self, tmp_path):
        output = tmp_path / "merged.parquet"
        merged = run(use_sample=True, output_path=output)

        assert output.exists(), "Parquet file not created"
        assert len(merged) > 0
        assert "yield_bu_acre" in merged.columns
        assert merged["yield_bu_acre"].notna().all()
        assert (merged["fips"].str.len() == 5).all()

    def test_merged_has_weather_columns(self, tmp_path):
        merged = run(use_sample=True, output_path=tmp_path / "m.parquet")
        for col in ["gs_tavg_f", "gs_precip_in", "gs_gdd"]:
            assert col in merged.columns, f"Missing weather column: {col}"

    def test_merged_has_soil_columns(self, tmp_path):
        merged = run(use_sample=True, output_path=tmp_path / "m.parquet")
        for col in ["om_pct", "drainage_score"]:
            assert col in merged.columns, f"Missing soil column: {col}"

    def test_assert_quality_passes(self, tmp_path):
        merged = run(use_sample=True, output_path=tmp_path / "m.parquet")
        _assert_quality(merged)   # should not raise
