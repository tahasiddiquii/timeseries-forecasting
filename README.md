# timeseries-forecasting

> **Time-series forecasting done right.** Classical + ML models backtested with
> **expanding-window temporal cross-validation** (MASE / sMAPE), leakage-safe feature
> engineering, an honest result (the fancy model loses), and a benchmark gate in CI.
> **Fully offline** — the dataset is committed.

[![CI](https://github.com/tahasiddiquii/timeseries-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/tahasiddiquii/timeseries-forecasting/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![sktime](https://img.shields.io/badge/sktime-1.x-orange)
![license](https://img.shields.io/badge/license-MIT-green)

Most time-series "tutorials" leak the future, score on a single split, and never compare
to a naive baseline. This repo does the boring, correct things: forward-only backtesting,
a scale-free metric with a clear pass/fail meaning, and a baseline you actually have to
beat — wrapped in the same engineering rigor (tests, CI gate, reproducible numbers) as
the rest of my portfolio.

## What this demonstrates

| Skill | Where |
| --- | --- |
| Temporal cross-validation (no leakage) | [backtest.py](src/ts_forecasting/backtest.py) · `ExpandingWindowSplitter` |
| Classical/statistical forecasting (sktime) | [models.py](src/ts_forecasting/models.py) · ETS, Theta, seasonal-naive |
| ML reduction (sklearn regressor → forecaster) | `make_reduction(GradientBoosting…)` |
| Leakage-safe feature engineering | [features.py](src/ts_forecasting/features.py) · lags, rolling stats, cyclical calendar |
| Proper metrics (MASE / sMAPE / MAE) | scored per fold, averaged |
| Quality gate + honest reporting | [report.py](src/ts_forecasting/report.py) |

## The benchmark

`ts-forecast benchmark` backtests every model with expanding-window CV
([full report](reports/benchmark_report_example.md)):

| model | MASE | sMAPE |
| --- | --- | --- |
| **ets** 🏆 | **0.545** | **0.041** |
| theta | 0.910 | 0.067 |
| gbr_reduction | 1.098 | 0.082 |
| naive_seasonal *(baseline)* | 1.438 | 0.114 |
| naive_last *(baseline)* | 2.316 | 0.177 |

**Exponential smoothing wins at MASE 0.545 — 62% better than the best naive baseline.**
MASE < 1 means a model beats the in-sample seasonal-naive forecast; only ETS and Theta
clear that bar.

### The honest finding

The gradient-boosting reduction (**MASE 1.10 > 1**) **loses to both classical models** and
doesn't beat the seasonal-naive benchmark. On a short, strongly seasonal univariate
series, well-specified statistical methods are hard to beat and a tree-based learner buys
nothing. **Knowing when *not* to reach for heavier ML is the skill** — and the CI gate
enforces it: the best model has to beat naive by ≥ 10%, or the build fails.

## Quickstart

```bash
make dev                         # venv + install -e ".[dev]"  (sktime, scikit-learn, statsmodels)

ts-forecast benchmark            # backtest all models + the gate
ts-forecast forecast --model ets --steps 12   # forecast the next 12 months
ts-forecast features             # the supervised feature-engineering view
ts-forecast demo
```

## Two views of the same series

**1 · Forecasting (the benchmark above)** — seasonal-naive, exponential smoothing, Theta,
and an ML reduction, scored with temporal CV.

**2 · Supervised feature engineering** — `make_supervised` turns the series into a tabular
problem with **leakage-safe** lag features, rolling mean/std (shifted so they never see
the current value), and cyclical month encodings (`sin`/`cos`), fed to a scaled sklearn
regressor:

```
ridge on engineered features — train 108 / test 24:
  MAE 16.98   RMSE 20.71   (seasonal-naive MAE 47.58 → beats baseline)
```

This is the standard "sequence → samples" transform you reach for when you have exogenous
covariates or many related series.

## Methodology notes (why you can trust the numbers)

- **No leakage.** Every feature is past-only; rolling windows are `shift(1)`-ed. There's a
  test that proves `rollmean_3[t]` equals the mean of the three values *strictly before* `t`.
- **Forward-only evaluation.** Expanding-window CV — train on the past, test on the future,
  repeat. Never a random split.
- **A baseline you must beat.** Seasonal-naive is in the table and in the gate. A model
  that can't beat it isn't a model.
- **Reproducible.** Dataset committed as CSV; seasonal period fixed; the only stochastic
  model is seeded. `make report` regenerates every number — nothing is hand-written.

## Dataset

The classic Box-Jenkins **airline-passengers** series (monthly totals, 1949–1960) — a small,
strongly seasonal demand series that's a standard forecasting benchmark, committed as
[data/airline.csv](data/airline.csv).

## Layout

```
src/ts_forecasting/
  data.py · features.py · models.py · backtest.py · report.py · cli.py
data/airline.csv
reports/benchmark_report_example.md
```

## Related repositories

Part of a broader portfolio on production ML & LLM engineering:

- [ai-harness](https://github.com/tahasiddiquii/ai-harness) — multi-stage agent harness.
- [llm-eval-observability](https://github.com/tahasiddiquii/llm-eval-observability) — RAG evaluation + observability.
- [llm-guardrails-redteam](https://github.com/tahasiddiquii/llm-guardrails-redteam) — guardrails + red-teaming.
- [hybrid-graph-rag](https://github.com/tahasiddiquii/hybrid-graph-rag) — hybrid + graph retrieval benchmark.
- [support-copilot](https://github.com/tahasiddiquii/support-copilot) — customer-support agentic workflow.
- **timeseries-forecasting** — this repo: classic ML, done with the same rigor.

## License

MIT © 2026 Taha Siddiqui
