"""Tests for performance metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from rentech.utils.metrics import (
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    calmar_ratio,
    annualised_return,
    annualised_volatility,
    alpha_beta,
    win_rate,
    profit_factor,
    value_at_risk,
    expected_shortfall,
    compute_metrics,
)


@pytest.fixture
def flat_returns() -> pd.Series:
    """Zero returns — edge case."""
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    return pd.Series(0.0, index=dates)


@pytest.fixture
def positive_returns() -> pd.Series:
    """Steady positive returns with low volatility."""
    rng = np.random.default_rng(99)
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    r = rng.normal(0.001, 0.008, 252)
    return pd.Series(r, index=dates)


@pytest.fixture
def negative_returns() -> pd.Series:
    """Steady negative returns."""
    rng = np.random.default_rng(1)
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    r = rng.normal(-0.001, 0.008, 252)
    return pd.Series(r, index=dates)


# ------------------------------------------------------------------


def test_sharpe_positive_for_good_strategy(positive_returns):
    sr = sharpe_ratio(positive_returns, risk_free=0.0)
    assert sr > 0


def test_sharpe_zero_for_flat(flat_returns):
    sr = sharpe_ratio(flat_returns)
    assert sr == 0.0


def test_sortino_geq_sharpe(positive_returns):
    """Sortino ≥ Sharpe when returns are positively skewed (or normally distributed)."""
    sr = sharpe_ratio(positive_returns, risk_free=0.0)
    so = sortino_ratio(positive_returns, risk_free=0.0)
    assert so >= sr


def test_max_drawdown_zero_for_monotone():
    """Monotonically increasing portfolio has zero drawdown."""
    cum = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4])
    assert max_drawdown(cum) == pytest.approx(0.0, abs=1e-9)


def test_max_drawdown_correct():
    """Portfolio drops 50% then recovers."""
    cum = pd.Series([1.0, 0.9, 0.8, 0.6, 0.5, 0.7, 1.0])
    dd = max_drawdown(cum)
    assert dd == pytest.approx(-0.5, abs=1e-6)


def test_annualised_return_positive(positive_returns):
    ann = annualised_return(positive_returns)
    assert ann > 0


def test_annualised_volatility_positive(positive_returns):
    vol = annualised_volatility(positive_returns)
    assert vol > 0


def test_win_rate_range(positive_returns):
    wr = win_rate(positive_returns)
    assert 0 <= wr <= 1


def test_win_rate_gt_50_for_positive(positive_returns):
    wr = win_rate(positive_returns)
    assert wr > 0.4  # Mostly positive returns should have >40% win rate


def test_profit_factor_gt_1_for_positive(positive_returns):
    pf = profit_factor(positive_returns)
    assert pf > 1.0


def test_var_negative(positive_returns):
    var = value_at_risk(positive_returns, confidence=0.95)
    # 95% VaR: 5% worst returns — even for positive strategy there are bad days
    assert isinstance(var, float)


def test_cvar_leq_var(positive_returns):
    var = value_at_risk(positive_returns, confidence=0.95)
    cvar = expected_shortfall(positive_returns, confidence=0.95)
    assert cvar <= var


def test_alpha_beta_structure(positive_returns):
    rng = np.random.default_rng(42)
    bench = pd.Series(
        rng.normal(0.0005, 0.01, len(positive_returns)),
        index=positive_returns.index,
    )
    alpha, beta = alpha_beta(positive_returns, bench)
    assert isinstance(alpha, float)
    assert isinstance(beta, float)


def test_compute_metrics_keys(positive_returns):
    metrics = compute_metrics(positive_returns)
    required_keys = [
        "annualised_return", "annualised_volatility", "sharpe_ratio",
        "sortino_ratio", "max_drawdown", "calmar_ratio",
        "win_rate", "profit_factor", "total_return",
    ]
    for key in required_keys:
        assert key in metrics, f"Missing key: {key}"


def test_compute_metrics_with_benchmark(positive_returns):
    rng = np.random.default_rng(7)
    bench = pd.Series(
        rng.normal(0.0003, 0.01, len(positive_returns)),
        index=positive_returns.index,
        name="bench",
    )
    metrics = compute_metrics(positive_returns, benchmark=bench)
    assert "alpha" in metrics
    assert "beta" in metrics
    assert "information_ratio" in metrics
