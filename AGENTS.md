# Agent / contributor guide

Orientation for an AI agent or new contributor working in this repo.

## What this is

A small but rigorous time-series forecasting benchmark. Classical/statistical models
(sktime) and an ML reduction model are scored with **expanding-window temporal
cross-validation** (MASE / sMAPE) behind a quality gate, plus a leakage-safe
feature-engineering view for the supervised-learning approach. **Fully offline** — the
dataset is committed as CSV.

## Layout

```
src/ts_forecasting/
  data.py        load the committed airline series (monthly PeriodIndex)
  features.py    leakage-safe lag / rolling / calendar features (make_supervised)
  models.py      forecaster registry + sklearn feature pipeline (sp = 12)
  backtest.py    ExpandingWindowSplitter + evaluate; BenchmarkReport + THRESHOLDS gate
  report.py      markdown report + rich table
  cli.py         benchmark / forecast / features / demo
data/            airline.csv (committed)
tests/           one file per module
reports/         benchmark_report_example.md (committed proof)
```

## Conventions

- Python 3.11+ (CI pins 3.12). `from __future__ import annotations` at the top of every
  module. Lint/format with ruff (`make fmt`, `make lint`); line length 110.
- **No leakage, ever.** Every feature is past-only (rolling windows are `shift(1)`-ed);
  backtesting is strictly forward (expanding window). If you add a feature, add a test
  that proves it doesn't see the future.
- **Never hand-write metrics.** Every number in the README/report is produced by
  `run_benchmark()` / `evaluate_feature_model()`. Change a model, regenerate the report
  (`make report`) and update the README to match.
- Determinism: seasonal period is 12; the GBR has `random_state=0`; statistical models
  are deterministic — so the benchmark is reproducible.

## Definition of done

```bash
make lint        # ruff clean
make test        # all tests pass
make benchmark   # gate exits 0 (best model beats seasonal naive by >= 10%)
```

The same three checks run in CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Extending

- New model: add it to `build_forecasters()` (or a feature pipeline in `models.py`),
  add a test, regenerate the report.
- New dataset: drop a CSV in `data/` and point `load_series` at it; the rest is generic.
- New metric: add it to the `scoring` list in `run_benchmark` and surface it in the report.
