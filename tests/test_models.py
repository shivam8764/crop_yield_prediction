"""Tests for src/models — training, evaluation, and serialisation."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.models.evaluate import compute_metrics, plot_model_comparison
from src.models.train import load_model, save_model, save_results, train_all


def _regression_data(n: int = 200, seed: int = 42):
    """Toy regression dataset with a clear linear signal."""
    rng = np.random.default_rng(seed)
    X   = pd.DataFrame({
        "temperature":  rng.normal(72,  5, n),
        "precipitation": rng.normal(22, 4, n),
        "soil_quality": rng.uniform(0,  1, n),
        "year":         rng.integers(2010, 2023, n),
        "crop_corn":    rng.integers(0,   2, n),
    })
    y = (
        160
        + 1.5  * (X["temperature"]   - 72)
        + 2.0  * (X["precipitation"] - 22)
        + 10.0 *  X["soil_quality"]
        + rng.normal(0, 8, n)
    )
    return X, pd.Series(y, name="yield_bu_acre")


class TestTrainAll:
    def test_returns_tuple_of_three(self):
        X, y = _regression_data()
        result = train_all(X, y)
        assert len(result) == 3

    def test_results_has_all_models(self):
        X, y   = _regression_data()
        results, _, _ = train_all(X, y)
        expected = {"linear_regression", "ridge", "random_forest", "gradient_boosting"}
        assert expected.issubset(set(results.keys()))

    def test_results_has_meta(self):
        X, y   = _regression_data()
        results, _, _ = train_all(X, y)
        assert "_meta" in results
        assert "best_model" in results["_meta"]
        assert "feature_names" in results["_meta"]

    def test_best_model_is_one_of_registered(self):
        X, y         = _regression_data()
        results, _, best_name = train_all(X, y)
        assert best_name in {"linear_regression", "ridge", "random_forest", "gradient_boosting"}

    def test_best_model_can_predict(self):
        X, y          = _regression_data()
        _, best_model, _ = train_all(X, y)
        preds = best_model.predict(X)
        assert preds.shape == (len(X),)
        assert np.isfinite(preds).all()

    def test_rmse_metrics_positive(self):
        X, y   = _regression_data()
        results, _, _ = train_all(X, y)
        for name, m in results.items():
            if name.startswith("_"):
                continue
            assert m["cv_rmse_mean"] > 0
            assert m["cv_mae_mean"]  > 0

    def test_r2_plausible_on_easy_data(self):
        """On a clean linear dataset, best model should achieve R² > 0.5."""
        X, y          = _regression_data(n=400)
        results, _, _ = train_all(X, y)
        best = results["_meta"]["best_model"]
        assert results[best]["cv_r2_mean"] > 0.5, \
            f"CV R² too low on clean data: {results[best]['cv_r2_mean']:.3f}"


class TestSaveLoad:
    def test_save_results_creates_json(self, tmp_path):
        X, y = _regression_data()
        results, _, _ = train_all(X, y)
        path = save_results(results, tmp_path / "metrics.json")
        assert path.exists()
        loaded = json.loads(path.read_text())
        assert "_meta" in loaded

    def test_save_model_creates_pkl(self, tmp_path):
        X, y          = _regression_data()
        _, model, name = train_all(X, y)
        path = save_model(model, name, tmp_path / f"{name}.pkl")
        assert path.exists()
        assert path.suffix == ".pkl"

    def test_load_model_round_trips(self, tmp_path):
        X, y           = _regression_data()
        _, model, name  = train_all(X, y)
        path = save_model(model, name, tmp_path / "model.pkl")

        loaded = load_model(path)
        orig_preds   = model.predict(X)
        loaded_preds = loaded.predict(X)
        np.testing.assert_array_almost_equal(orig_preds, loaded_preds)


class TestComputeMetrics:
    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = compute_metrics(y, y)
        assert m["rmse"] == pytest.approx(0.0)
        assert m["mae"]  == pytest.approx(0.0)
        assert m["r2"]   == pytest.approx(1.0)

    def test_metrics_are_floats(self):
        y_true = np.array([100.0, 150.0, 130.0])
        y_pred = np.array([105.0, 145.0, 128.0])
        m = compute_metrics(y_true, y_pred)
        for key in ("rmse", "mae", "r2"):
            assert isinstance(m[key], float)

    def test_rmse_greater_than_or_equal_mae(self):
        rng    = np.random.default_rng(99)
        y_true = rng.uniform(100, 200, 50)
        y_pred = rng.uniform(100, 200, 50)
        m = compute_metrics(y_true, y_pred)
        assert m["rmse"] >= m["mae"]


class TestPlots:
    def test_plot_model_comparison_no_save(self):
        """Should return a figure without writing to disk."""
        X, y    = _regression_data()
        results, _, _ = train_all(X, y)
        fig = plot_model_comparison(results, save=False)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)
