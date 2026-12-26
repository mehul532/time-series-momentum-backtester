import numpy as np
import pandas as pd
import pytest

from tsmom.backtest import backtest_single_asset
from tsmom.metrics import sharpe_ratio
from tsmom.robustness import parameter_sweep, walk_forward_parameter_test
from tsmom.signals import trailing_return_signal


def _random_walk(years):
    steps = np.random.default_rng(0).normal(0.0003, 0.01, years * 252)
    dates = pd.bdate_range("2010-01-01", periods=years * 252)
    return pd.Series(100 * np.exp(steps.cumsum()), index=dates)


def _sharpe(close, lookback, cost_bps=0):
    result = backtest_single_asset(close, trailing_return_signal(close, lookback), cost_bps=cost_bps)
    return sharpe_ratio(result["strategy_return"])


def test_sweep_rows_match_direct_backtests():
    close = _random_walk(years=2)

    sweep = parameter_sweep(close, lookbacks=[5, 60], cost_bps_values=[0, 10])

    for row in sweep.itertuples():
        assert row.sharpe_ratio == pytest.approx(_sharpe(close, row.lookback, row.cost_bps))


def test_walk_forward_picks_the_best_lookback_of_the_training_window_only():
    close = _random_walk(years=7)
    lookbacks = [5, 21, 63]

    folds = walk_forward_parameter_test(close, train_years=2, test_years=1, lookbacks=lookbacks)

    best_in_test = []
    for fold in folds.itertuples():
        train = close.loc[fold.train_start : fold.train_end]
        test = close.loc[fold.test_start : fold.test_end]
        assert (len(train), len(test)) == (504, 252)
        assert fold.train_end < fold.test_start
        assert fold.best_lookback == max(lookbacks, key=lambda n: _sharpe(train, n))
        best_in_test.append(max(lookbacks, key=lambda n: _sharpe(test, n)))
    # The data must be able to tell a leak apart: the best test lookback differs somewhere.
    assert best_in_test != folds["best_lookback"].tolist()
