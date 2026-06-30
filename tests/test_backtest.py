"""Backtest, gate, and the supervised feature-model evaluation."""

from __future__ import annotations

import pytest

from ts_forecasting.backtest import evaluate_feature_model, run_benchmark


@pytest.fixture(scope="module")
def report():
    return run_benchmark()


def test_gate_passes(report):
    assert report.passed(), f"gate failed on: {report.failures()}"


def test_best_model_beats_naive(report):
    best = report.best()
    assert not best.is_baseline
    assert best.mase < report.best_naive().mase


def test_ets_wins_on_this_series(report):
    # Deterministic on the airline series: classical exponential smoothing is best.
    assert report.best().name == "ets"


def test_aggregate_keys(report):
    for key in ("best_model", "best_mase", "naive_mase", "improvement_over_naive"):
        assert key in report.aggregate


def test_honest_finding_gbr_loses_to_classical(report):
    # Documented finding: the tree-based reduction loses to ETS and Theta, and at
    # MASE > 1 it doesn't beat the in-sample seasonal-naive benchmark either.
    gbr = report.by_name("gbr_reduction").mase
    assert gbr > report.by_name("ets").mase
    assert gbr > report.by_name("theta").mase
    assert gbr > 1.0


def test_feature_model_beats_seasonal_naive():
    res = evaluate_feature_model()
    assert res.beats_baseline
    assert res.mae < res.baseline_mae
