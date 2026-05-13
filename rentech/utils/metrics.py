"""
Performance metrics and tear-sheet generation.

All metrics are computed from daily return series (log or simple).
Annualisation assumes 252 trading days per year.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Core metrics
# ------------------------------------------------------------------


def sharpe_ratio(
    returns: pd.Series,
    risk_free: float = 0.04,
    periods_per_year: int = 252,
) -> float:
    """
    Annualised Sharpe ratio.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.
    risk_free : float
        Annualised risk-free rate (default 4%).
    periods_per_year : int
        Trading periods per year (default 252).

    Returns
    -------
    float
    """
    r = returns.dropna()
    if r.std() == 0:
        return 0.0
    excess = r.mean() * periods_per_year - risk_free
    vol = r.std() * math.sqrt(periods_per_year)
    return float(excess / vol)


def sortino_ratio(
    returns: pd.Series,
    risk_free: float = 0.04,
    periods_per_year: int = 252,
    mar: float = 0.0,
) -> float:
    """
    Annualised Sortino ratio.

    Penalises only downside volatility below the minimum acceptable return (MAR).

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.
    risk_free : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.
    mar : float
        Minimum acceptable daily return (default 0 = no loss tolerance).

    Returns
    -------
    float
    """
    r = returns.dropna()
    excess_ann = r.mean() * periods_per_year - risk_free
    downside = r[r < mar]
    if len(downside) == 0 or downside.std() == 0:
        return float("inf") if excess_ann > 0 else 0.0
    downside_vol = downside.std() * math.sqrt(periods_per_year)
    return float(excess_ann / downside_vol)


def max_drawdown(cum_returns: pd.Series) -> float:
    """
    Maximum drawdown from peak to trough.

    Parameters
    ----------
    cum_returns : pd.Series
        Cumulative wealth index (e.g. portfolio_value).

    Returns
    -------
    float
        Maximum drawdown as a negative fraction (e.g. -0.25 = -25%).
    """
    cum = cum_returns.dropna()
    if len(cum) == 0:
        return 0.0
    rolling_max = cum.cummax()
    drawdown = cum / rolling_max - 1
    return float(drawdown.min())


def drawdown_series(cum_returns: pd.Series) -> pd.Series:
    """
    Full drawdown time series.

    Returns
    -------
    pd.Series
        Drawdown at each point (≤ 0).
    """
    rolling_max = cum_returns.cummax()
    return cum_returns / rolling_max - 1


def calmar_ratio(
    returns: pd.Series,
    cum_returns: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Calmar ratio: annualised return / abs(max drawdown).

    Parameters
    ----------
    returns : pd.Series
        Daily returns.
    cum_returns : pd.Series
        Cumulative wealth index.

    Returns
    -------
    float
    """
    ann_ret = annualised_return(returns, periods_per_year)
    mdd = abs(max_drawdown(cum_returns))
    if mdd == 0:
        return float("inf") if ann_ret > 0 else 0.0
    return float(ann_ret / mdd)


def annualised_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Compound annualised growth rate (CAGR) from daily returns.

    Parameters
    ----------
    returns : pd.Series
        Daily log or simple returns.

    Returns
    -------
    float
        Annualised return.
    """
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    total = float(np.exp(r.sum()) - 1)  # handles log returns
    n_years = len(r) / periods_per_year
    if n_years == 0:
        return 0.0
    return float((1 + total) ** (1 / n_years) - 1)


def annualised_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised standard deviation of returns."""
    return float(returns.dropna().std() * math.sqrt(periods_per_year))


def alpha_beta(
    returns: pd.Series,
    benchmark: pd.Series,
    risk_free: float = 0.04,
    periods_per_year: int = 252,
) -> tuple[float, float]:
    """
    Jensen's alpha and market beta vs. benchmark.

    Parameters
    ----------
    returns : pd.Series
        Strategy daily returns.
    benchmark : pd.Series
        Benchmark daily returns (e.g. SPY).
    risk_free : float
        Annualised risk-free rate.

    Returns
    -------
    (alpha, beta) : tuple[float, float]
        alpha: annualised Jensen's alpha
        beta: market sensitivity
    """
    aligned = pd.concat([returns, benchmark], axis=1).dropna()
    if len(aligned) < 2:
        return 0.0, 1.0

    strat = aligned.iloc[:, 0].values
    bench = aligned.iloc[:, 1].values

    rf_daily = risk_free / periods_per_year
    excess_strat = strat - rf_daily
    excess_bench = bench - rf_daily

    cov = np.cov(excess_strat, excess_bench)
    beta = float(cov[0, 1] / (cov[1, 1] + 1e-10))
    alpha_daily = float(excess_strat.mean() - beta * excess_bench.mean())
    alpha_ann = alpha_daily * periods_per_year

    return alpha_ann, beta


def information_ratio(
    returns: pd.Series,
    benchmark: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Information ratio: (active return) / (tracking error).

    Returns
    -------
    float
    """
    active = returns - benchmark
    active = active.dropna()
    if active.std() == 0:
        return 0.0
    ir = active.mean() / active.std() * math.sqrt(periods_per_year)
    return float(ir)


def win_rate(returns: pd.Series) -> float:
    """Fraction of positive-return days."""
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    return float((r > 0).mean())


def profit_factor(returns: pd.Series) -> float:
    """Ratio of gross profits to gross losses."""
    r = returns.dropna()
    gains = r[r > 0].sum()
    losses = abs(r[r < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical Value at Risk (VaR) at given confidence level.

    Returns
    -------
    float
        VaR as a negative number (e.g. -0.02 = 2% daily VaR).
    """
    r = returns.dropna()
    return float(np.percentile(r, (1 - confidence) * 100))


def expected_shortfall(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Expected Shortfall (CVaR / conditional VaR).

    Returns
    -------
    float
        CVaR as a negative number.
    """
    r = returns.dropna()
    var = value_at_risk(r, confidence)
    tail = r[r <= var]
    return float(tail.mean()) if len(tail) > 0 else var


# ------------------------------------------------------------------
# Aggregated metrics
# ------------------------------------------------------------------


def compute_metrics(
    returns: pd.Series,
    benchmark: Optional[pd.Series] = None,
    risk_free: float = 0.04,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """
    Compute a comprehensive dictionary of performance metrics.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.
    benchmark : pd.Series | None
        Optional benchmark daily returns.
    risk_free : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading days per year.

    Returns
    -------
    dict[str, float]
        All key performance metrics.
    """
    r = returns.dropna()
    cum = (1 + r).cumprod() if r.abs().max() < 1 else np.exp(r.cumsum())

    metrics: Dict[str, float] = {
        "annualised_return": annualised_return(r, periods_per_year),
        "annualised_volatility": annualised_volatility(r, periods_per_year),
        "sharpe_ratio": sharpe_ratio(r, risk_free, periods_per_year),
        "sortino_ratio": sortino_ratio(r, risk_free, periods_per_year),
        "max_drawdown": max_drawdown(cum),
        "calmar_ratio": calmar_ratio(r, cum, periods_per_year),
        "win_rate": win_rate(r),
        "profit_factor": profit_factor(r),
        "var_95": value_at_risk(r, 0.95),
        "cvar_95": expected_shortfall(r, 0.95),
        "n_days": len(r),
        "total_return": float(cum.iloc[-1] - 1) if len(cum) > 0 else 0.0,
    }

    if benchmark is not None:
        bench = benchmark.reindex(r.index).dropna()
        alpha, beta = alpha_beta(r, bench, risk_free, periods_per_year)
        ir = information_ratio(r, bench, periods_per_year)
        metrics.update(
            {
                "alpha": alpha,
                "beta": beta,
                "information_ratio": ir,
                "benchmark_return": annualised_return(bench, periods_per_year),
            }
        )

    return metrics


# ------------------------------------------------------------------
# Tear-sheet
# ------------------------------------------------------------------


def print_tearsheet(
    returns: pd.Series,
    benchmark: Optional[pd.Series] = None,
    title: str = "Strategy Performance Tear Sheet",
    risk_free: float = 0.04,
) -> None:
    """
    Print a formatted performance tear sheet to stdout.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.
    benchmark : pd.Series | None
        Optional benchmark for relative metrics.
    title : str
        Header title.
    risk_free : float
        Annualised risk-free rate.
    """
    try:
        from tabulate import tabulate
        use_tabulate = True
    except ImportError:
        use_tabulate = False

    metrics = compute_metrics(returns, benchmark=benchmark, risk_free=risk_free)

    rows = [
        ("──── Returns ────", ""),
        ("Total Return", f"{metrics['total_return']:>10.2%}"),
        ("Annualised Return", f"{metrics['annualised_return']:>10.2%}"),
        ("Annualised Volatility", f"{metrics['annualised_volatility']:>10.2%}"),
        ("", ""),
        ("──── Risk-Adjusted ────", ""),
        ("Sharpe Ratio", f"{metrics['sharpe_ratio']:>10.3f}"),
        ("Sortino Ratio", f"{metrics['sortino_ratio']:>10.3f}"),
        ("Calmar Ratio", f"{metrics['calmar_ratio']:>10.3f}"),
        ("", ""),
        ("──── Drawdown ────", ""),
        ("Max Drawdown", f"{metrics['max_drawdown']:>10.2%}"),
        ("", ""),
        ("──── Tail Risk ────", ""),
        ("VaR (95%)", f"{metrics['var_95']:>10.4f}"),
        ("CVaR (95%)", f"{metrics['cvar_95']:>10.4f}"),
        ("", ""),
        ("──── Trade Stats ────", ""),
        ("Win Rate", f"{metrics['win_rate']:>10.2%}"),
        ("Profit Factor", f"{metrics['profit_factor']:>10.3f}"),
        ("N Days", f"{int(metrics['n_days']):>10d}"),
    ]

    if "alpha" in metrics:
        rows.extend(
            [
                ("", ""),
                ("──── vs Benchmark ────", ""),
                ("Alpha (ann.)", f"{metrics['alpha']:>10.4f}"),
                ("Beta", f"{metrics['beta']:>10.4f}"),
                ("Information Ratio", f"{metrics['information_ratio']:>10.3f}"),
                ("Benchmark Return", f"{metrics['benchmark_return']:>10.2%}"),
            ]
        )

    width = 55
    print("=" * width)
    print(title.center(width))
    print("=" * width)

    if use_tabulate:
        data = [(k, v) for k, v in rows if k and not k.startswith("─")]
        section_rows = []
        for k, v in rows:
            if k.startswith("─"):
                section_rows.append([k, ""])
            elif k:
                section_rows.append([k, v])
        print(tabulate(section_rows, tablefmt="plain", colalign=("left", "right")))
    else:
        for k, v in rows:
            if not k:
                continue
            print(f"  {k:<30} {v}")

    print("=" * width)
