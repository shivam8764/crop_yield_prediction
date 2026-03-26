"""
Crop Yield Prediction — CLI entry point.

Runs each stage of the pipeline independently or all at once.

Examples
--------
# Full pipeline on sample data (default)
python main.py run-all

# Only ETL
python main.py etl

# Feature engineering (loads ETL output from disk if present)
python main.py features

# Train models, corn only
python main.py train --crop CORN

# Use live APIs instead of sample data (requires API keys in .env)
python main.py run-all --no-sample
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure project root is importable regardless of how the script is invoked
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ── Logging ───────────────────────────────────────────────────────────────────

def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)-30s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


# ── Stage: ETL ────────────────────────────────────────────────────────────────

def cmd_etl(args: argparse.Namespace) -> pd.DataFrame:
    from src.etl.pipeline import run
    merged = run(use_sample=args.sample)
    _print_summary("ETL", merged)
    return merged


# ── Stage: Feature engineering ────────────────────────────────────────────────

def cmd_features(
    args: argparse.Namespace,
    merged: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    from config.settings import PROCESSED_DATA_DIR
    from src.etl.pipeline import run as etl_run
    from src.features.engineering import build_features, get_feature_columns, save_features

    if merged is None:
        parquet = PROCESSED_DATA_DIR / "merged.parquet"
        if parquet.exists():
            logging.getLogger(__name__).info("Loading existing merged.parquet")
            merged = pd.read_parquet(parquet)
        else:
            merged = etl_run(use_sample=args.sample)

    features = build_features(merged)
    save_features(features)
    cols = get_feature_columns(features, include_lag=True)
    print(f"\n[FEATURES] {len(cols)} feature columns ready.")
    return features


# ── Stage: Train & evaluate ───────────────────────────────────────────────────

def cmd_train(
    args: argparse.Namespace,
    features: Optional[pd.DataFrame] = None,
) -> None:
    from config.settings import PROCESSED_DATA_DIR
    from src.etl.pipeline import run as etl_run
    from src.features.engineering import build_features, get_feature_columns
    from src.features.selection import (
        correlation_filter,
        rf_importance_ranking,
        variance_threshold_filter,
    )
    from src.models.evaluate import (
        plot_actual_vs_predicted,
        plot_feature_importance,
        plot_model_comparison,
        plot_r2_comparison,
        plot_residuals,
        plot_yield_trends,
    )
    from src.models.train import save_model, save_results, train_all

    if features is None:
        parquet = PROCESSED_DATA_DIR / "features.parquet"
        if parquet.exists():
            logging.getLogger(__name__).info("Loading existing features.parquet")
            features = pd.read_parquet(parquet)
        else:
            merged   = etl_run(use_sample=args.sample)
            features = build_features(merged)

    # Optional: filter to one crop
    if args.crop:
        features = features[features["commodity"] == args.crop.upper()]
        print(f"\n[TRAIN] Filtering to {args.crop.upper()} only.")

    feature_cols = get_feature_columns(features, include_lag=True)
    df_model     = features[feature_cols + ["yield_bu_acre"]].dropna()
    feature_cols = [c for c in feature_cols if c in df_model.columns]

    print(f"\n[TRAIN] Dataset: {len(df_model):,} rows × {len(feature_cols)} features")

    # Feature selection
    feature_cols = variance_threshold_filter(df_model, feature_cols)
    feature_cols = correlation_filter(df_model,        feature_cols)

    X = df_model[feature_cols]
    y = df_model["yield_bu_acre"]

    # Cross-validate and fit
    results, best_model, best_name = train_all(X, y)
    save_results(results)
    model_path = save_model(best_model, best_name)

    # Plots
    plot_model_comparison(results)
    plot_r2_comparison(results)
    importances = rf_importance_ranking(X, y)
    plot_feature_importance(importances)
    best_preds = best_model.predict(X)
    plot_actual_vs_predicted(y.values, best_preds, best_name)
    plot_residuals(y.values,           best_preds, best_name)

    if "commodity" in features.columns:
        for crop in features["commodity"].unique():
            plot_yield_trends(features, commodity=crop)

    # Summary
    print(f"\n{'Model':<25}  {'CV RMSE':>9}  {'CV R²':>8}")
    print("-" * 47)
    for name, m in results.items():
        if name.startswith("_"):
            continue
        marker = " ◀ best" if name == results["_meta"]["best_model"] else ""
        print(
            f"{name:<25}  {m['cv_rmse_mean']:>9.2f}  {m['cv_r2_mean']:>8.3f}{marker}"
        )
    print(f"\nBest model saved → {model_path}")
    print(f"Metrics saved    → results/metrics.json")
    print(f"Figures saved    → results/figures/")


# ── Stage: run-all ────────────────────────────────────────────────────────────

def cmd_run_all(args: argparse.Namespace) -> None:
    merged   = cmd_etl(args)
    features = cmd_features(args, merged)
    cmd_train(args, features)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _print_summary(stage: str, df: pd.DataFrame) -> None:
    print(f"\n[{stage}] {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(df.dtypes.to_string())
    if "yield_bu_acre" in df.columns:
        print(f"\n  yield_bu_acre stats:\n{df['yield_bu_acre'].describe().round(2).to_string()}")


# ── Argument parser ───────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python main.py",
        description="Crop Yield Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "command",
        choices=["etl", "features", "train", "run-all"],
        help="Pipeline stage to execute",
    )
    p.add_argument(
        "--sample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use bundled sample CSVs (default). Pass --no-sample to call live APIs.",
    )
    p.add_argument(
        "--crop",
        choices=["CORN", "SOYBEANS"],
        default=None,
        help="Restrict model training to a single commodity.",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        dest="log_level",
        help="Logging verbosity (default: INFO).",
    )
    return p


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()
    _setup_logging(args.log_level)

    dispatch = {
        "etl":      cmd_etl,
        "features": cmd_features,
        "train":    cmd_train,
        "run-all":  cmd_run_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
