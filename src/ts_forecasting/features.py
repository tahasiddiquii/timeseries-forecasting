"""Leakage-safe feature engineering (the supervised-learning view).

Turns a univariate series into a tabular (X, y) problem the way you would for any
sklearn regressor: lag features, rolling statistics, and cyclical calendar
encodings. Every feature is built from *past-only* information — rolling windows are
shifted by one step — so there is no target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LAGS: tuple[int, ...] = (1, 2, 3, 12)
DEFAULT_ROLLING: tuple[int, ...] = (3, 12)


def calendar_features(index: pd.PeriodIndex) -> pd.DataFrame:
    """Cyclical month-of-year encoding (sin/cos) — no leakage, purely from the index."""
    months = np.asarray(index.month, dtype=float)
    return pd.DataFrame(
        {
            "month_sin": np.sin(2 * np.pi * months / 12.0),
            "month_cos": np.cos(2 * np.pi * months / 12.0),
        },
        index=index,
    )


def make_supervised(
    series: pd.Series,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolling: tuple[int, ...] = DEFAULT_ROLLING,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build a leakage-safe (X, y) supervised dataset from a univariate series."""
    y = series.astype(float)
    feats = pd.DataFrame(index=series.index)
    for lag in lags:
        feats[f"lag_{lag}"] = y.shift(lag)
    for window in rolling:
        past = y.shift(1)  # exclude the current value
        feats[f"rollmean_{window}"] = past.rolling(window).mean()
        feats[f"rollstd_{window}"] = past.rolling(window).std()
    x = pd.concat([feats, calendar_features(series.index)], axis=1)
    valid = x.dropna().index
    return x.loc[valid], y.loc[valid]
