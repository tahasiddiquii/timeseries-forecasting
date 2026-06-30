"""Backtesting + the benchmark gate.

Forecasters are scored with **expanding-window temporal cross-validation** (no peeking
into the future): on each fold the model trains on all data up to a cutoff and forecasts
the next 12 months, scored by MASE and sMAPE and averaged across folds. The gate
requires the best model to beat the seasonal-naive baseline by a margin — anything less
isn't worth the extra complexity.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sktime.forecasting.model_evaluation import evaluate
from sktime.performance_metrics.forecasting import (
    MeanAbsolutePercentageError,
    MeanAbsoluteScaledError,
)
from sktime.split import ExpandingWindowSplitter

from ts_forecasting.data import load_series
from ts_forecasting.features import make_supervised
from ts_forecasting.models import NAIVE_BASELINES, SP, build_feature_pipeline, build_forecasters

INITIAL_WINDOW = 72  # 6 years of history before the first forecast
STEP = 12
HORIZON = list(range(1, 13))  # forecast 12 months ahead

THRESHOLDS = {
    "best_mase_max": 1.0,  # best model must beat in-sample seasonal naive (MASE < 1)
    "min_improvement_over_naive": 0.10,  # and beat the best naive baseline by >= 10%
}


@dataclass
class ScoreCard:
    name: str
    mase: float
    smape: float

    @property
    def is_baseline(self) -> bool:
        return self.name in NAIVE_BASELINES


@dataclass
class BenchmarkReport:
    scores: list[ScoreCard]
    aggregate: dict = field(default_factory=dict)

    def by_name(self, name: str) -> ScoreCard:
        return next(s for s in self.scores if s.name == name)

    def best(self) -> ScoreCard:
        return min(self.scores, key=lambda s: s.mase)

    def best_naive(self) -> ScoreCard:
        return min((s for s in self.scores if s.is_baseline), key=lambda s: s.mase)

    def passed(self) -> bool:
        return not self.failures()

    def failures(self) -> list[str]:
        out: list[str] = []
        best = self.best()
        if best.is_baseline:
            out.append(f"best model is a naive baseline ({best.name})")
        if best.mase >= THRESHOLDS["best_mase_max"]:
            out.append(f"best_mase={best.mase:.3f} >= {THRESHOLDS['best_mase_max']:.2f}")
        improvement = self.aggregate.get("improvement_over_naive", 0.0)
        if improvement < THRESHOLDS["min_improvement_over_naive"]:
            out.append(
                f"improvement_over_naive={improvement:.3f} < {THRESHOLDS['min_improvement_over_naive']:.2f}"
            )
        return out


def run_benchmark(y: pd.Series | None = None, models: dict | None = None) -> BenchmarkReport:
    """Backtest every model with expanding-window CV and score MASE + sMAPE."""
    y = load_series() if y is None else y
    models = build_forecasters() if models is None else models
    cv = ExpandingWindowSplitter(initial_window=INITIAL_WINDOW, step_length=STEP, fh=HORIZON)
    mase = MeanAbsoluteScaledError(sp=SP)
    smape = MeanAbsolutePercentageError(symmetric=True)

    scores: list[ScoreCard] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, forecaster in models.items():
            res = evaluate(forecaster=forecaster, y=y, cv=cv, scoring=[mase, smape], error_score="raise")
            scores.append(
                ScoreCard(
                    name=name,
                    mase=round(float(res["test_MeanAbsoluteScaledError"].mean()), 4),
                    smape=round(float(res["test_MeanAbsolutePercentageError"].mean()), 4),
                )
            )

    report = BenchmarkReport(scores=scores)
    best, best_naive = report.best(), report.best_naive()
    improvement = (best_naive.mase - best.mase) / best_naive.mase if best_naive.mase else 0.0
    report.aggregate = {
        "best_model": best.name,
        "best_mase": best.mase,
        "best_smape": best.smape,
        "naive_mase": best_naive.mase,
        "improvement_over_naive": round(improvement, 4),
    }
    return report


@dataclass
class FeatureEvalResult:
    n_train: int
    n_test: int
    mae: float
    rmse: float
    baseline_mae: float

    @property
    def beats_baseline(self) -> bool:
        return self.mae < self.baseline_mae


def evaluate_feature_model(
    series: pd.Series | None = None, test_size: int = 24, model: str = "ridge"
) -> FeatureEvalResult:
    """The supervised feature-engineering view: fit a sklearn pipeline on lag/rolling/
    calendar features and score one-step MAE/RMSE on a held-out tail vs a seasonal-naive
    baseline (the lag-12 feature)."""
    series = load_series() if series is None else series
    x, y = make_supervised(series)
    split = len(x) - test_size
    x_train, x_test = x.iloc[:split], x.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    pipe = build_feature_pipeline(model)
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    baseline_mae = mean_absolute_error(y_test, x_test["lag_12"].to_numpy())
    return FeatureEvalResult(
        n_train=len(x_train),
        n_test=len(x_test),
        mae=round(float(mae), 2),
        rmse=round(float(rmse), 2),
        baseline_mae=round(float(baseline_mae), 2),
    )
