"""Tests for src/features — engineering and selection."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.features.engineering import build_features, get_feature_columns
from src.features.selection import (
    correlation_filter,
    rf_importance_ranking,
    variance_threshold_filter,
)


def _make_merged() -> pd.DataFrame:
    """Minimal merged DataFrame for feature engineering tests."""
    n = 80
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "fips":             [f"170{i:02d}" for i in range(10)] * 8,
        "state":            ["IL"] * n,
        "county":           ["TestCounty"] * n,
        "year":             sorted(list(range(2015, 2023)) * 10),
        "commodity":        (["CORN", "SOYBEANS"] * (n // 2)),
        "yield_bu_acre":    rng.uniform(120, 200, n),
        # weather
        "gs_tavg_f":        rng.uniform(68, 76, n),
        "gs_tmax_f":        rng.uniform(80, 90, n),
        "gs_tmin_f":        rng.uniform(55, 65, n),
        "gs_precip_in":     rng.uniform(15, 28, n),
        "gs_gdd":           rng.uniform(2000, 2800, n),
        "gs_precip_variance": rng.uniform(0.5, 3, n),
        "gs_temp_variance": rng.uniform(2, 8, n),
        # soil
        "om_pct":           rng.uniform(2, 6, n),
        "drainage_score":   rng.uniform(0.5, 1, n),
        "sand_pct":         rng.uniform(10, 40, n),
        "silt_pct":         rng.uniform(40, 70, n),
        "clay_pct":         rng.uniform(10, 30, n),
        "ph":               rng.uniform(6, 7.5, n),
        "cec":              rng.uniform(15, 30, n),
        "k_sat":            rng.uniform(0.5, 3, n),
    })


class TestBuildFeatures:
    def test_soil_quality_index_bounded(self):
        df = build_features(_make_merged())
        assert df["soil_quality_index"].between(0, 1).all()

    def test_crop_corn_binary(self):
        df = build_features(_make_merged())
        assert set(df["crop_corn"].unique()).issubset({0, 1})

    def test_temp_range_positive(self):
        df = build_features(_make_merged())
        assert (df["gs_temp_range"] > 0).all()

    def test_yield_lag1_present(self):
        df = build_features(_make_merged())
        assert "yield_lag1" in df.columns

    def test_lag1_is_shifted(self):
        """The lag-1 value for year Y should equal the actual yield for year Y-1."""
        df = build_features(_make_merged())
        # Check for one county-commodity pair
        sub = df[(df["fips"] == "17000") & (df["commodity"] == "CORN")].sort_values("year")
        if len(sub) >= 2:
            expected = sub["yield_bu_acre"].iloc[0]
            actual   = sub["yield_lag1"].iloc[1]
            assert abs(expected - actual) < 1e-9

    def test_precip_deviation_zero_mean_per_county(self):
        """County-level precip_deviation should sum to ~0 across years."""
        df = build_features(_make_merged())
        county_dev_means = df.groupby("fips")["precip_deviation"].mean()
        assert (county_dev_means.abs() < 1e-9).all()

    def test_heat_stress_non_negative(self):
        df = build_features(_make_merged())
        assert (df["heat_stress"] >= 0).all()


class TestGetFeatureColumns:
    def test_returns_list(self):
        df = build_features(_make_merged())
        cols = get_feature_columns(df)
        assert isinstance(cols, list)
        assert len(cols) > 0

    def test_all_columns_in_dataframe(self):
        df   = build_features(_make_merged())
        cols = get_feature_columns(df)
        for c in cols:
            assert c in df.columns

    def test_lag_optional(self):
        df       = build_features(_make_merged())
        with_lag    = get_feature_columns(df, include_lag=True)
        without_lag = get_feature_columns(df, include_lag=False)
        assert "yield_lag1" in with_lag
        assert "yield_lag1" not in without_lag


class TestFeatureSelection:
    def _data(self) -> pd.DataFrame:
        rng = np.random.default_rng(1)
        return pd.DataFrame({
            "a": rng.normal(0, 1, 100),
            "b": rng.normal(0, 1, 100),
            "c": [1.0] * 100,            # zero variance
            "d": rng.normal(0, 1, 100),
        })

    def test_variance_threshold_removes_constant(self):
        df   = self._data()
        cols = variance_threshold_filter(df, ["a", "b", "c", "d"])
        assert "c" not in cols

    def test_variance_threshold_keeps_varying(self):
        df   = self._data()
        cols = variance_threshold_filter(df, ["a", "b", "c", "d"])
        assert "a" in cols
        assert "b" in cols

    def test_correlation_filter_removes_duplicate(self):
        rng = np.random.default_rng(2)
        x   = rng.normal(0, 1, 200)
        df  = pd.DataFrame({"a": x, "b": x * 1.001, "c": rng.normal(0, 1, 200)})
        cols = correlation_filter(df, ["a", "b", "c"], threshold=0.95)
        # One of a or b should be dropped (they are ~perfectly correlated)
        assert not ("a" in cols and "b" in cols)

    def test_correlation_filter_keeps_unrelated(self):
        rng = np.random.default_rng(3)
        df  = pd.DataFrame({
            "x": rng.normal(0, 1, 200),
            "y": rng.normal(0, 1, 200),
        })
        cols = correlation_filter(df, ["x", "y"], threshold=0.95)
        assert "x" in cols and "y" in cols

    def test_rf_importance_returns_dataframe(self):
        rng = np.random.default_rng(4)
        X   = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(0, 1, 100)})
        y   = pd.Series(X["a"] * 2 + rng.normal(0, 0.1, 100))
        imp = rf_importance_ranking(X, y, n_estimators=20)
        assert set(imp.columns) == {"feature", "importance"}
        assert imp["importance"].sum() == pytest.approx(1.0, abs=1e-6)
        # 'a' should be the most important feature
        assert imp.iloc[0]["feature"] == "a"
