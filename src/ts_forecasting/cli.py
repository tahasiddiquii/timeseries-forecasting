"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from rich.console import Console

from ts_forecasting.backtest import evaluate_feature_model, run_benchmark
from ts_forecasting.data import load_series
from ts_forecasting.models import build_forecasters
from ts_forecasting.report import print_table, write_markdown

console = Console()


def _cmd_benchmark(args) -> int:
    report = run_benchmark()
    print_table(report)
    agg = report.aggregate
    console.print(
        f"best: [bold]{agg['best_model']}[/]  MASE {agg['best_mase']:.3f}  "
        f"({agg['improvement_over_naive'] * 100:.1f}% better than naive {agg['naive_mase']:.3f})"
    )
    if args.report:
        write_markdown(report, Path(args.report), feature=evaluate_feature_model())
        console.print(f"[dim]wrote report to {args.report}[/]")
    if report.passed():
        console.print("[bold green]GATE PASSED[/]")
        return 0
    console.print(f"[bold red]GATE FAILED[/]: {', '.join(report.failures())}")
    return 1


def _cmd_forecast(args) -> int:
    from sktime.forecasting.base import ForecastingHorizon

    y = load_series()
    forecaster = build_forecasters().get(args.model)
    if forecaster is None:
        console.print(f"[red]unknown model '{args.model}'[/] — choose from {list(build_forecasters())}")
        return 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forecaster.fit(y)
        fh = ForecastingHorizon(range(1, args.steps + 1), is_relative=True)
        pred = forecaster.predict(fh)
    console.print(f"[bold]{args.model}[/] forecast — next {args.steps} months:")
    for period, value in pred.items():
        console.print(f"  {period}  {value:8.1f}")
    return 0


def _cmd_features(args) -> int:
    res = evaluate_feature_model(model=args.model)
    console.print(
        f"[bold]{args.model}[/] on engineered features — "
        f"train {res.n_train} / test {res.n_test}: MAE {res.mae}  RMSE {res.rmse}  "
        f"(seasonal-naive MAE {res.baseline_mae} → "
        f"{'beats' if res.beats_baseline else 'does not beat'} baseline)"
    )
    return 0


def _cmd_demo(_args) -> int:
    _cmd_benchmark(argparse.Namespace(report=None))
    console.rule("supervised feature-engineering view")
    _cmd_features(argparse.Namespace(model="ridge"))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ts-forecast", description="Time-series forecasting benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Backtest all models + CI gate.")
    p_bench.add_argument("--report", default=None, help="Write a markdown report to this path.")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_fc = sub.add_parser("forecast", help="Fit a model and forecast future months.")
    p_fc.add_argument("--model", default="ets")
    p_fc.add_argument("--steps", type=int, default=12)
    p_fc.set_defaults(func=_cmd_forecast)

    p_ft = sub.add_parser("features", help="Evaluate the supervised feature pipeline.")
    p_ft.add_argument("--model", default="ridge", choices=["ridge", "gbr"])
    p_ft.set_defaults(func=_cmd_features)

    sub.add_parser("demo", help="Run the benchmark + feature view.").set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
