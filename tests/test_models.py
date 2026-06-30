"""Model registry."""

from __future__ import annotations

from sklearn.pipeline import Pipeline

from ts_forecasting.models import build_feature_pipeline, build_forecasters


def test_registry_contains_expected_models():
    models = build_forecasters()
    assert {"naive_last", "naive_seasonal", "ets", "theta", "gbr_reduction"} <= set(models)


def test_feature_pipeline_structure():
    pipe = build_feature_pipeline("ridge")
    assert isinstance(pipe, Pipeline)
    assert [step[0] for step in pipe.steps] == ["scaler", "model"]
