"""Download and cache behaviour, with a stand-in for yfinance (no network)."""

import sys
from datetime import date
from types import SimpleNamespace

import pandas as pd

from tsmom import data


def _use_fake_yfinance(monkeypatch, tmp_path, close):
    calls = []

    def download(tickers, **kwargs):
        calls.append(tickers)
        return pd.concat({"Close": close}, axis=1)

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=download))
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    return calls


def test_open_ended_download_is_cached_for_one_day_only(monkeypatch, tmp_path):
    close = pd.DataFrame({"SPY": [100.0, 101.0]}, index=pd.date_range("2026-05-13", periods=2))
    calls = _use_fake_yfinance(monkeypatch, tmp_path, close)

    for day in (date(2026, 5, 14), date(2026, 5, 14), date(2026, 9, 30)):
        monkeypatch.setattr(data, "date", SimpleNamespace(today=lambda: day), raising=False)
        data.download_prices("SPY", start="2000-01-01")

    assert len(calls) == 2
