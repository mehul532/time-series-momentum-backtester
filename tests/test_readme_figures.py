"""The scripts must write the figures the README shows, or a rerun leaves old charts next to new numbers."""

import importlib.util
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]


def _run_script(monkeypatch, output_root, name, **kwargs):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "ROOT", output_root)
    script.run(start="2020-01-01", **kwargs)


def test_scripts_write_every_figure_the_readme_shows(monkeypatch, tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=80)
    close = pd.DataFrame({"SPY": 100 + 10 * np.sin(np.arange(80) / 8)}, index=dates)
    monkeypatch.setattr("tsmom.data.download_prices", lambda *args, **kwargs: close)

    _run_script(monkeypatch, tmp_path, "run_spy_baseline", lookback=20, cost_bps=5)
    _run_script(monkeypatch, tmp_path, "run_parameter_sweep", ticker="SPY", lookbacks=[10, 20], cost_bps_values=[0, 5])

    shown = re.findall(r"\]\((reports/figures/\S+?)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert shown
    assert [figure for figure in shown if not (tmp_path / figure).exists()] == []
