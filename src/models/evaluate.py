"""
Model evaluation and result visualisation.

All plot functions save PNG files to ``results/figures/`` and return the
``matplotlib.figure.Figure`` for optional interactive display.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")          # non-interactive backend; must come before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config.settings import FIGURES_DIR

logger = logging.getLogger(__name__)

# ── Palette ───────────────────────────────────────────────────────────────────
MODEL_COLORS = {
    "linear_regression": "#4C72B0",
    "ridge":             "#55A868",
    "random_forest":     "#C44E52",
    "gradient_boosting": "#8172B2",
}
_DEFAULT_COLOR = "#888888"


# ── Metric helpers ────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Return ``rmse``, ``mae``, and ``r2`` for a single prediction."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "r2":   float(r2_score(y_true, y_pred)),
    }


# ── Comparison plots ──────────────────────────────────────────────────────────

def plot_model_comparison(
    results: Dict,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Horizontal bar chart comparing CV RMSE across models.

    Parameters
    ----------
    results : dict
        Output of :func:`src.models.train.train_all`.
    save : bool
        Write PNG to ``results/figures/``.
    output_dir : Path, optional
        Override save directory.

    Returns
    -------
    plt.Figure
    """
    model_names = [k for k in results if not k.startswith("_")]
    rmse_means  = [results[m]["cv_rmse_mean"] for m in model_names]
    rmse_stds   = [results[m]["cv_rmse_std"]  for m in model_names]
    colors      = [MODEL_COLORS.get(m, _DEFAULT_COLOR) for m in model_names]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        model_names, rmse_means, xerr=rmse_stds,
        color=colors, alpha=0.85, capsize=5, ecolor="gray",
    )
    ax.axvline(
        min(rmse_means), color="red",
        linestyle="--", linewidth=0.9, label="Best model",
    )
    ax.set_xlabel("CV RMSE (bu / acre)", fontsize=12)
    ax.set_title("Model Comparison — Cross-Validated RMSE", fontsize=14)
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save:
        _save_fig(fig, "model_comparison_rmse.png", output_dir)
    return fig


def plot_r2_comparison(
    results: Dict,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """Horizontal bar chart comparing CV R² across models."""
    model_names = [k for k in results if not k.startswith("_")]
    r2s    = [results[m]["cv_r2_mean"] for m in model_names]
    colors = [MODEL_COLORS.get(m, _DEFAULT_COLOR) for m in model_names]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(model_names, r2s, color=colors, alpha=0.85)
    ax.axvline(max(r2s), color="red", linestyle="--", linewidth=0.9, label="Best model")
    ax.set_xlabel("CV R²", fontsize=12)
    ax.set_xlim(0, 1.05)
    ax.set_title("Model Comparison — Cross-Validated R²", fontsize=14)
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save:
        _save_fig(fig, "model_comparison_r2.png", output_dir)
    return fig


# ── Diagnostic plots ──────────────────────────────────────────────────────────

def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """Scatter plot: actual vs predicted yields with 1:1 reference line."""
    metrics = compute_metrics(y_true, y_pred)
    color   = MODEL_COLORS.get(model_name, _DEFAULT_COLOR)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.35, s=14, color=color, edgecolors="none")

    lo = min(y_true.min(), y_pred.min()) * 0.95
    hi = max(y_true.max(), y_pred.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="Perfect prediction")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual Yield (bu / acre)", fontsize=12)
    ax.set_ylabel("Predicted Yield (bu / acre)", fontsize=12)
    ax.set_title(
        f"{model_name}\n"
        f"RMSE={metrics['rmse']:.1f}   MAE={metrics['mae']:.1f}   R²={metrics['r2']:.3f}",
        fontsize=12,
    )
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save:
        _save_fig(fig, f"actual_vs_predicted_{model_name}.png", output_dir)
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """Side-by-side: residuals vs predicted + residual histogram."""
    residuals = y_true - y_pred
    color     = MODEL_COLORS.get(model_name, _DEFAULT_COLOR)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.30, s=10, color=color, edgecolors="none")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=0.9)
    axes[0].set_xlabel("Predicted (bu / acre)")
    axes[0].set_ylabel("Residual (actual − predicted)")
    axes[0].set_title(f"{model_name} — Residuals vs Fitted")

    axes[1].hist(residuals, bins=35, color=color, alpha=0.70, edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=0.9)
    axes[1].set_xlabel("Residual (bu / acre)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    if save:
        _save_fig(fig, f"residuals_{model_name}.png", output_dir)
    return fig


def plot_feature_importance(
    importances: pd.DataFrame,
    top_n: int = 15,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """Horizontal bar chart of the top-N Random Forest feature importances."""
    top = importances.head(top_n).copy()
    top = top.sort_values("importance", ascending=True)   # ascending for barh

    fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.45)))
    ax.barh(top["feature"], top["importance"], color="#4C72B0", alpha=0.85)
    ax.set_xlabel("Mean Decrease in Impurity", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)", fontsize=14)
    plt.tight_layout()

    if save:
        _save_fig(fig, "feature_importances.png", output_dir)
    return fig


def plot_yield_trends(
    df: pd.DataFrame,
    commodity: str = "CORN",
    top_n_states: int = 4,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """Line chart: state-median yield trend over years."""
    sub = df[df["commodity"] == commodity].copy()
    state_medians = (
        sub.groupby(["state", "year"])["yield_bu_acre"]
        .median()
        .reset_index()
    )

    # Keep only the top-N states by overall median yield
    top_states = (
        state_medians.groupby("state")["yield_bu_acre"]
        .median()
        .nlargest(top_n_states)
        .index.tolist()
    )
    state_medians = state_medians[state_medians["state"].isin(top_states)]

    fig, ax = plt.subplots(figsize=(10, 5))
    for state, grp in state_medians.groupby("state"):
        ax.plot(grp["year"], grp["yield_bu_acre"], marker="o", markersize=4, label=state)

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Median Yield (bu / acre)", fontsize=12)
    ax.set_title(f"{commodity} — State Median Yield Trends", fontsize=14)
    ax.legend(title="State", fontsize=9)
    plt.tight_layout()

    if save:
        _save_fig(fig, f"yield_trends_{commodity.lower()}.png", output_dir)
    return fig


# ── Internal ──────────────────────────────────────────────────────────────────

def _save_fig(
    fig: plt.Figure,
    filename: str,
    output_dir: Optional[Path] = None,
) -> None:
    directory = Path(output_dir) if output_dir else FIGURES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    logger.info("Saved figure → %s", path)
    plt.close(fig)
