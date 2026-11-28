"""Formatting of the markdown summary written by scripts/run_spy_baseline.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_spy_baseline.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_spy_baseline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_shows_ratios_as_numbers_and_returns_as_percentages():
    summary = pd.DataFrame(
        {
            "strategy": [0.0739, 0.6284, 0.2357, -0.3138],
            "benchmark": [0.0832, 0.5103, 0.1507, -0.5519],
        },
        index=["cagr", "sharpe_ratio", "calmar_ratio", "max_drawdown"],
    )

    table = _load_script()._summary_to_markdown(summary)

    assert "| Sharpe Ratio | 0.63 | 0.51 |" in table
    assert "| Calmar Ratio | 0.24 | 0.15 |" in table
    assert "| CAGR | 7.39% | 8.32% |" in table
    assert "| Max Drawdown | -31.38% | -55.19% |" in table
