"""Dataset loading.

The classic Box-Jenkins airline-passengers series (monthly totals, 1949-1960) —
a small, strongly seasonal demand series that's a standard forecasting benchmark.
Committed as CSV so the repo is self-contained and reproducible offline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _csv_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "airline.csv"


def load_series(path: Path | None = None) -> pd.Series:
    """Return the demand series as a pandas Series indexed by a monthly PeriodIndex."""
    df = pd.read_csv(path or _csv_path())
    index = pd.PeriodIndex(df["month"], freq="M")
    return pd.Series(df["passengers"].to_numpy(dtype=float), index=index, name="passengers")
