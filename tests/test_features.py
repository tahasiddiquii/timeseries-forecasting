"""Leakage-safe feature engineering."""

from __future__ import annotations

import numpy as np

from ts_forecasting.data import load_series
from ts_forecasting.features import calendar_features, make_supervised


def test_supervised_shapes_and_no_nan():
    y = load_series()
    x, target = make_supervised(y)
    assert len(x) == len(target)
    assert not x.isna().any().any()
    assert "lag_1" in x.columns and "rollmean_3" in x.columns


def test_features_are_past_only():
    y = load_series()
    x, _ = make_supervised(y)
    t = x.index[10]
    pos = y.index.get_loc(t)
    # lag_1 is the immediately preceding actual
    assert np.isclose(x.loc[t, "lag_1"], y.iloc[pos - 1])
    # rollmean_3 averages the three values strictly before t (no leakage of y[t])
    assert np.isclose(x.loc[t, "rollmean_3"], y.iloc[pos - 3 : pos].mean())


def test_calendar_encoding_on_unit_circle():
    cal = calendar_features(load_series().index)
    radius = cal["month_sin"] ** 2 + cal["month_cos"] ** 2
    assert np.allclose(radius, 1.0)
