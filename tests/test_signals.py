"""Tests for signal generation modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rentech.signals.momentum import MomentumSignals
from rentech.signals.mean_reversion import MeanReversionSignals


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    """Generate synthetic trending price data."""
    rng = np.random.default_rng(42)
    n = 400
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    tickers = ["A", "B", "C", "D", "E"]

    # Geometric Brownian Motion prices
    prices = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    for t in tickers:
        returns = rng.normal(0.0005, 0.015, n)
        prices[t] = 100 * np.exp(np.cumsum(returns))

    return prices


@pytest.fixture
def synthetic_returns(synthetic_prices) -> pd.DataFrame:
    """Log returns from synthetic prices."""
    return np.log(synthetic_prices / synthetic_prices.shift(1)).dropna()


# ------------------------------------------------------------------
# Momentum signal tests
# ------------------------------------------------------------------


class TestMomentumSignals:
    def test_cross_sectional_momentum_shape(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.cross_sectional_momentum()
        assert result.shape == synthetic_prices.shape

    def test_cross_sectional_momentum_range(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.cross_sectional_momentum()
        valid = result.dropna()
        assert valid.min().min() >= -1.05
        assert valid.max().max() <= 1.05

    def test_tsmom_shape(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.time_series_momentum()
        assert result.shape == synthetic_prices.shape

    def test_tsmom_clipped(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.time_series_momentum()
        assert result.dropna().abs().max().max() <= 3.01

    def test_roc(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.rate_of_change(period=21)
        assert result.shape == synthetic_prices.shape
        # ROC at period 21 should have NaN for first 21 rows
        assert result.iloc[:21].isna().all().all()

    def test_ma_crossover_binary(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.ma_crossover(fast=20, slow=50, signal_type="sign")
        valid = result.dropna()
        unique = set(valid.values.flatten())
        assert unique.issubset({-1.0, 0.0, 1.0})

    def test_combined_signal_shape(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.combined_signal()
        assert result.shape == synthetic_prices.shape

    def test_combined_signal_columns(self, synthetic_prices, synthetic_returns):
        sig = MomentumSignals(synthetic_prices, synthetic_returns)
        result = sig.combined_signal()
        assert list(result.columns) == list(synthetic_prices.columns)


# ------------------------------------------------------------------
# Mean reversion signal tests
# ------------------------------------------------------------------


class TestMeanReversionSignals:
    def test_zscore_shape(self, synthetic_prices):
        sig = MeanReversionSignals(synthetic_prices)
        result = sig.zscore_signal(window=60)
        assert result.shape == synthetic_prices.shape

    def test_bollinger_bands_ordering(self, synthetic_prices):
        sig = MeanReversionSignals(synthetic_prices)
        middle, upper, lower = sig.bollinger_bands(window=20, num_std=2.0)
        valid_idx = middle.dropna().index
        assert (upper.loc[valid_idx] >= middle.loc[valid_idx]).all().all()
        assert (middle.loc[valid_idx] >= lower.loc[valid_idx]).all().all()

    def test_bollinger_signal_range(self, synthetic_prices):
        sig = MeanReversionSignals(synthetic_prices)
        result = sig.bollinger_signal()
        valid = result.dropna()
        # %B centered: roughly [-1, 1] for normal price behaviour
        assert valid.min().min() > -5
        assert valid.max().max() < 5

    def test_combined_signal_shape(self, synthetic_prices):
        sig = MeanReversionSignals(synthetic_prices)
        result = sig.combined_signal()
        assert result.shape == synthetic_prices.shape
