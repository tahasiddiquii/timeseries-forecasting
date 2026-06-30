"""Rendering: a markdown benchmark report + a rich console table."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.table import Table

from ts_forecasting.backtest import BenchmarkReport, FeatureEvalResult


def print_table(report: BenchmarkReport, console: Console | None = None) -> None:
    console = console or Console()
    best = report.best()
    table = Table(title="timeseries-forecasting · backtest (expanding-window CV)")
    table.add_column("model")
    table.add_column("MASE", justify="right")
    table.add_column("sMAPE", justify="right")
    table.add_column("", justify="center")
    for s in sorted(report.scores, key=lambda s: s.mase):
        marker = "🏆" if s.name == best.name else ("·" if s.is_baseline else "")
        table.add_row(s.name, f"{s.mase:.3f}", f"{s.smape:.3f}", marker)
    console.print(table)


def _lines(report: BenchmarkReport, feature: FeatureEvalResult | None) -> list[str]:
    agg = report.aggregate
    best = report.best()
    lines = [
        "# timeseries-forecasting — benchmark report",
        "",
        "Monthly airline-passengers demand series (144 points). Models are scored with "
        "**expanding-window temporal cross-validation** — each fold trains on history only "
        "and forecasts 12 months ahead. Metrics are averaged across folds. Lower is better; "
        "MASE < 1 means the model beats the in-sample seasonal-naive forecast.",
        "",
        "| model | MASE | sMAPE |",
        "| --- | --- | --- |",
    ]
    for s in sorted(report.scores, key=lambda s: s.mase):
        tag = " 🏆" if s.name == best.name else (" (baseline)" if s.is_baseline else "")
        lines.append(f"| {s.name}{tag} | {s.mase:.3f} | {s.smape:.3f} |")
    lines += [
        "",
        f"**Best model: `{agg['best_model']}`** at MASE {agg['best_mase']:.3f} — "
        f"{agg['improvement_over_naive'] * 100:.1f}% better than the best naive baseline "
        f"(MASE {agg['naive_mase']:.3f}).",
        "",
        f"**Gate: {'PASSED' if report.passed() else 'FAILED'}**",
        "",
        "### Honest finding",
        "",
        "The gradient-boosting reduction model loses to both classical models (and at "
        "MASE > 1 it doesn't beat the seasonal-naive benchmark). On a short, strongly "
        "seasonal univariate series, well-specified statistical methods (exponential "
        "smoothing, Theta) are hard to beat — a tree-based learner buys nothing here. "
        "Knowing *when not* to reach for heavier ML is the point.",
    ]
    if feature is not None:
        lines += [
            "",
            "### Supervised feature-engineering view",
            "",
            f"A sklearn pipeline on lag/rolling/calendar features (one-step, {feature.n_test}-month "
            f"holdout) scores **MAE {feature.mae}** / RMSE {feature.rmse}, versus a seasonal-naive "
            f"MAE of {feature.baseline_mae} — "
            f"{'beating' if feature.beats_baseline else 'not beating'} the baseline.",
        ]
    return lines


def write_markdown(report: BenchmarkReport, path: Path, feature: FeatureEvalResult | None = None) -> None:
    path.write_text("\n".join(_lines(report, feature)) + "\n")
