"""timeseries-forecasting — classical + ML forecasting, backtested honestly.

A small but rigorous forecasting benchmark on a real monthly demand series:
seasonal-naive baselines, exponential smoothing, Theta, and an ML reduction model,
all scored with temporal cross-validation (MASE / sMAPE) behind a quality gate —
plus leakage-safe feature engineering for the supervised-learning view.

Runs fully offline; the dataset is committed as CSV.
"""

from __future__ import annotations

from ts_forecasting.backtest import (
    THRESHOLDS,
    BenchmarkReport,
    ScoreCard,
    evaluate_feature_model,
    run_benchmark,
)
from ts_forecasting.data import load_series
from ts_forecasting.features import calendar_features, make_supervised
from ts_forecasting.models import build_feature_pipeline, build_forecasters

__version__ = "0.1.0"

__all__ = [
    "THRESHOLDS",
    "BenchmarkReport",
    "ScoreCard",
    "build_feature_pipeline",
    "build_forecasters",
    "calendar_features",
    "evaluate_feature_model",
    "load_series",
    "make_supervised",
    "run_benchmark",
    "__version__",
]
