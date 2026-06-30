"""Report rendering."""

from __future__ import annotations

from ts_forecasting.backtest import evaluate_feature_model, run_benchmark
from ts_forecasting.report import write_markdown


def test_write_markdown(tmp_path):
    report = run_benchmark()
    path = tmp_path / "report.md"
    write_markdown(report, path, feature=evaluate_feature_model())
    text = path.read_text()
    assert "benchmark report" in text.lower()
    assert "MASE" in text
    assert "Gate: PASSED" in text
