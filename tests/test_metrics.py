import pandas as pd
import pytest

from tsmom.metrics import (
    annualized_volatility,
    cagr,
    max_drawdown,
    sharpe_ratio,
    summarize_performance,
)


def test_max_drawdown_calculation():
    equity = pd.Series([1.0, 1.2, 0.9, 1.5])

    assert max_drawdown(equity) == pytest.approx(-0.25)


def test_cagr_for_constant_daily_return_is_reasonable():
    returns = pd.Series([0.01] * 252)

    assert cagr(returns) == pytest.approx((1.01**252) - 1.0)


def test_sharpe_ratio_positive_for_positive_mean_returns():
    returns = pd.Series([0.01, -0.005, 0.006, 0.002] * 100)

    assert sharpe_ratio(returns) > 0


def test_first_day_loss_counts_as_drawdown():
    returns = pd.Series([-0.20, 0.0, 0.01])

    summary = summarize_performance(returns)["strategy"]

    assert summary["max_drawdown"] == pytest.approx(-0.20)
    assert summary["calmar_ratio"] == pytest.approx(cagr(returns) / 0.20)


def test_volatility_and_sharpe_ratio_are_annualized():
    returns = pd.Series([0.02, 0.0] * 126)  # daily mean 1%, daily standard deviation 1%

    assert annualized_volatility(returns) == pytest.approx(0.01 * 252**0.5)
    assert sharpe_ratio(returns) == pytest.approx(252**0.5)
