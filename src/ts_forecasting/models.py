"""Model registry.

Classical/statistical forecasters (sktime) for the temporal-CV benchmark, plus a
plain sklearn pipeline for the feature-engineering view. Seasonal period is 12
(monthly data). All models are deterministic given the data.
"""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sktime.forecasting.compose import make_reduction
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.theta import ThetaForecaster

SP = 12  # seasonal period for monthly data
NAIVE_BASELINES: tuple[str, ...] = ("naive_last", "naive_seasonal")


def build_forecasters() -> dict[str, object]:
    """The models entered into the backtest, baselines first."""
    return {
        "naive_last": NaiveForecaster(strategy="last"),
        "naive_seasonal": NaiveForecaster(strategy="last", sp=SP),
        "ets": ExponentialSmoothing(trend="add", seasonal="mul", sp=SP),
        "theta": ThetaForecaster(sp=SP),
        "gbr_reduction": make_reduction(
            GradientBoostingRegressor(random_state=0), window_length=24, strategy="recursive"
        ),
    }


def build_feature_pipeline(model: str = "ridge") -> Pipeline:
    """sklearn pipeline for the supervised feature-engineering view."""
    regressor = Ridge(alpha=1.0) if model == "ridge" else GradientBoostingRegressor(random_state=0)
    return Pipeline([("scaler", StandardScaler()), ("model", regressor)])
