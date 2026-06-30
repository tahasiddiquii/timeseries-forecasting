# timeseries-forecasting — benchmark report

Monthly airline-passengers demand series (144 points). Models are scored with **expanding-window temporal cross-validation** — each fold trains on history only and forecasts 12 months ahead. Metrics are averaged across folds. Lower is better; MASE < 1 means the model beats the in-sample seasonal-naive forecast.

| model | MASE | sMAPE |
| --- | --- | --- |
| ets 🏆 | 0.545 | 0.041 |
| theta | 0.910 | 0.067 |
| gbr_reduction | 1.098 | 0.082 |
| naive_seasonal (baseline) | 1.438 | 0.114 |
| naive_last (baseline) | 2.316 | 0.177 |

**Best model: `ets`** at MASE 0.545 — 62.1% better than the best naive baseline (MASE 1.438).

**Gate: PASSED**

### Honest finding

The gradient-boosting reduction model loses to both classical models (and at MASE > 1 it doesn't beat the seasonal-naive benchmark). On a short, strongly seasonal univariate series, well-specified statistical methods (exponential smoothing, Theta) are hard to beat — a tree-based learner buys nothing here. Knowing *when not* to reach for heavier ML is the point.

### Supervised feature-engineering view

A sklearn pipeline on lag/rolling/calendar features (one-step, 24-month holdout) scores **MAE 16.98** / RMSE 20.71, versus a seasonal-naive MAE of 47.58 — beating the baseline.
