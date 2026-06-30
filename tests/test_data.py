"""Dataset loading."""

from __future__ import annotations

import pandas as pd

from ts_forecasting.data import load_series


def test_load_series_shape_and_index():
    y = load_series()
    assert isinstance(y, pd.Series)
    assert len(y) == 144
    assert isinstance(y.index, pd.PeriodIndex)
    assert y.index.freqstr == "M"
    assert not y.isna().any()
    assert y.iloc[0] == 112.0
