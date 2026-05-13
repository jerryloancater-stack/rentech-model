"""Tests for the backtesting engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rentech.backtest.engine import BacktestEngine, BacktestResult


@pytest.fixture
def synthetic_engine() -> BacktestEngine:
    """Create an engine with synthetic price/return data."""
    rng = np.random.default_rng(123)
    n = 300
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    tickers = ["A", "B", "C"]

    prices = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    for t in tickers:
        r = rng.normal(0.0003, 0.012, n)
        prices[t] = 100 * np.exp(np.cumsum(r))

    returns = np.log(prices / prices.shift(1)).dropna()
    prices_aligned = prices.loc[returns.index]

    return BacktestEngine(
        prices=prices_aligned,
        returns=returns,
        initial_capital=100_000,
        commission=0.001,
        slippage=0.0005,
    )


def test_equal_weight_runs(synthetic_engine):
    result = synthetic_engine.run(
        strategy=BacktestEngine.equal_weight_strategy,
        rebalance_freq="W",
    )
    assert isinstance(result, BacktestResult)
    assert len(result.portfolio_value) > 0
    assert len(result.returns) > 0


def test_portfolio_value_starts_at_one(synthetic_engine):
    result = synthetic_engine.run(
        strategy=BacktestEngine.equal_weight_strategy,
    )
    assert result.portfolio_value.iloc[0] == pytest.approx(1.0, abs=0.01)


def test_returns_length_matches_prices(synthetic_engine):
    result = synthetic_engine.run(
        strategy=BacktestEngine.equal_weight_strategy,
    )
    assert len(result.returns) == len(synthetic_engine.prices)


def test_positions_sum_leq_one(synthetic_engine):
    result = synthetic_engine.run(
        strategy=BacktestEngine.equal_weight_strategy,
    )
    # Sum of absolute weights should be ≤ 1 at all times
    abs_sum = result.positions.abs().sum(axis=1)
    assert (abs_sum <= 1.05).all()  # small tolerance for rounding


def test_walk_forward_returns_multiple_folds(synthetic_engine):
    folds = synthetic_engine.walk_forward(
        strategy=BacktestEngine.equal_weight_strategy,
        train_window=100,
        test_window=50,
        step=50,
    )
    assert len(folds) >= 1
    for fold in folds:
        assert isinstance(fold, BacktestResult)
        assert "fold" in fold.metadata


def test_make_signal_strategy(synthetic_engine):
    """Test signal-driven strategy factory."""
    # Create a trivial all-positive signal
    signal_df = pd.DataFrame(
        1.0,
        index=synthetic_engine.prices.index,
        columns=synthetic_engine.prices.columns,
    )
    strategy = BacktestEngine.make_signal_strategy(
        signal_df, method="rank", long_only=True, max_weight=0.10
    )
    result = synthetic_engine.run(strategy=strategy)
    assert len(result.portfolio_value) > 0


def test_transaction_costs_reduce_returns(synthetic_engine):
    """High costs should produce lower returns than zero costs."""
    result_no_cost = BacktestEngine(
        prices=synthetic_engine.prices,
        returns=synthetic_engine.returns,
        commission=0.0,
        slippage=0.0,
    ).run(BacktestEngine.equal_weight_strategy)

    result_high_cost = BacktestEngine(
        prices=synthetic_engine.prices,
        returns=synthetic_engine.returns,
        commission=0.01,
        slippage=0.01,
    ).run(BacktestEngine.equal_weight_strategy, rebalance_freq="D")

    # High-cost daily-rebalancing should accumulate more costs
    assert result_no_cost.returns.sum() >= result_high_cost.returns.sum()
