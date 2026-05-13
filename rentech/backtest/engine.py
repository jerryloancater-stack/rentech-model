"""
Event-driven backtesting engine.

Supports:
- Long/short portfolios
- Per-trade transaction costs (slippage + commission)
- Walk-forward validation
- Position sizing via external weight vectors
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Data containers
# ------------------------------------------------------------------


@dataclass
class BacktestResult:
    """Container for backtest output data."""

    portfolio_value: pd.Series
    """Cumulative portfolio value (starts at 1.0)."""

    returns: pd.Series
    """Daily strategy returns."""

    positions: pd.DataFrame
    """Daily portfolio weights / positions."""

    trades: pd.DataFrame
    """Record of every trade (date, ticker, side, quantity, price, cost)."""

    benchmark_returns: Optional[pd.Series] = None
    """Benchmark daily returns for comparison."""

    metadata: Dict = field(default_factory=dict)
    """Backtest configuration and summary stats."""

    def summary(self) -> Dict[str, float]:
        """Quick access to key performance numbers."""
        from rentech.utils.metrics import compute_metrics
        return compute_metrics(self.returns, benchmark=self.benchmark_returns)


@dataclass
class _Position:
    """Internal position tracker for a single ticker."""

    ticker: str
    weight: float = 0.0
    value: float = 0.0


# ------------------------------------------------------------------
# Main engine
# ------------------------------------------------------------------


class BacktestEngine:
    """
    Event-driven portfolio backtester.

    The engine iterates day by day. On each bar:
    1. Receive target weights from the strategy callable.
    2. Compute required trades (delta weights).
    3. Apply slippage and commission costs.
    4. Mark portfolio to market.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices (DatetimeIndex, tickers as columns).
    returns : pd.DataFrame
        Daily log returns (same shape as prices).
    initial_capital : float
        Starting portfolio value (default 1_000_000).
    commission : float
        One-way commission per trade as fraction of notional (default 0.001 = 10 bps).
    slippage : float
        One-way slippage per trade as fraction of notional (default 0.0005 = 5 bps).
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        initial_capital: float = 1_000_000.0,
        commission: float = 0.001,
        slippage: float = 0.0005,
    ) -> None:
        self.prices = prices
        self.returns = returns
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage

        self._tickers: List[str] = prices.columns.tolist()
        self._dates: pd.DatetimeIndex = prices.index

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        strategy: Callable[[pd.Timestamp, pd.DataFrame, pd.DataFrame], pd.Series],
        benchmark: Optional[pd.Series] = None,
        rebalance_freq: str = "D",
        signal_lag: int = 1,
    ) -> BacktestResult:
        """
        Run a full backtest.

        Parameters
        ----------
        strategy : callable
            Function with signature:
                ``strategy(date, prices_to_date, returns_to_date) -> pd.Series``
            Returns a Series of target weights (tickers → weight).
            Weights should sum to ≤ 1; negative weights = short.
        benchmark : pd.Series | None
            Optional benchmark daily returns for comparison metrics.
        rebalance_freq : str
            Pandas offset alias for rebalancing frequency.
            'D' = daily, 'W' = weekly, 'M' = monthly.
        signal_lag : int
            Days to lag signal before execution (default 1 for realistic fill-at-open).

        Returns
        -------
        BacktestResult
        """
        logger.info(
            "Starting backtest: %d tickers, %d bars",
            len(self._tickers),
            len(self._dates),
        )

        # State
        portfolio_value = self.initial_capital
        current_weights = pd.Series(0.0, index=self._tickers)
        pending_weights: Optional[pd.Series] = None

        # Output containers
        values: List[float] = []
        daily_returns: List[float] = []
        all_positions: Dict[str, List[float]] = {t: [] for t in self._tickers}
        trade_log: List[Dict] = []

        # Rebalance schedule
        rebalance_dates = set(
            self._dates.to_series()
            .resample(rebalance_freq)
            .last()
            .values
            .tolist()
        )

        for i, date in enumerate(self._dates):
            prices_slice = self.prices.iloc[: i + 1]
            returns_slice = self.returns.iloc[: i + 1]

            # Execute pending orders (signal lag)
            if pending_weights is not None:
                cost = self._execute_trades(
                    date, current_weights, pending_weights, portfolio_value, trade_log
                )
                portfolio_value -= cost
                current_weights = pending_weights.copy()
                pending_weights = None

            # Mark to market: apply today's return to current positions
            day_ret = self.returns.iloc[i]
            port_ret = float((current_weights * day_ret).sum())
            portfolio_value *= np.exp(port_ret)
            daily_returns.append(port_ret)
            values.append(portfolio_value)

            for t in self._tickers:
                all_positions[t].append(float(current_weights.get(t, 0.0)))

            # Generate new signal if it's a rebalance day
            if pd.Timestamp(date) in rebalance_dates or i == 0:
                try:
                    target = strategy(date, prices_slice, returns_slice)
                    # Validate & clean
                    target = target.reindex(self._tickers, fill_value=0.0).fillna(0.0)
                    # Normalise: ensure sum of abs weights ≤ 1
                    abs_sum = target.abs().sum()
                    if abs_sum > 1.0:
                        target = target / abs_sum
                    pending_weights = target
                except Exception as exc:
                    logger.warning("Strategy error on %s: %s — holding current weights", date, exc)

        # Build result DataFrames
        date_idx = pd.DatetimeIndex(self._dates)
        port_series = pd.Series(values, index=date_idx, name="portfolio_value")
        ret_series = pd.Series(daily_returns, index=date_idx, name="strategy_return")
        pos_df = pd.DataFrame(all_positions, index=date_idx)
        trades_df = (
            pd.DataFrame(trade_log)
            if trade_log
            else pd.DataFrame(columns=["date", "ticker", "side", "delta_weight", "cost"])
        )

        # Normalise portfolio value to start at 1.0
        port_norm = port_series / self.initial_capital

        result = BacktestResult(
            portfolio_value=port_norm,
            returns=ret_series,
            positions=pos_df,
            trades=trades_df,
            benchmark_returns=benchmark,
            metadata={
                "initial_capital": self.initial_capital,
                "commission": self.commission,
                "slippage": self.slippage,
                "n_tickers": len(self._tickers),
                "start": str(self._dates[0].date()),
                "end": str(self._dates[-1].date()),
                "n_bars": len(self._dates),
                "total_trades": len(trade_log),
            },
        )
        logger.info("Backtest complete: %d trades executed", len(trade_log))
        return result

    # ------------------------------------------------------------------
    # Walk-forward validation
    # ------------------------------------------------------------------

    def walk_forward(
        self,
        strategy: Callable[[pd.Timestamp, pd.DataFrame, pd.DataFrame], pd.Series],
        train_window: int = 252,
        test_window: int = 63,
        step: int = 63,
        benchmark: Optional[pd.Series] = None,
    ) -> List[BacktestResult]:
        """
        Walk-forward validation.

        Splits history into overlapping train/test windows and runs
        the strategy on each test period independently.

        Parameters
        ----------
        strategy : callable
            Same signature as ``run()``.
        train_window : int
            Training window in bars (default 252 = 1 year).
        test_window : int
            Test / out-of-sample window in bars (default 63 = 1 quarter).
        step : int
            Step size between windows (default 63 = quarterly roll).
        benchmark : pd.Series | None
            Optional benchmark returns.

        Returns
        -------
        list of BacktestResult
            One result per fold.
        """
        n = len(self._dates)
        results = []
        fold = 0

        start = train_window
        while start + test_window <= n:
            test_start = start
            test_end = start + test_window

            dates_window = self._dates[test_start:test_end]
            prices_window = self.prices.iloc[test_start:test_end]
            returns_window = self.returns.iloc[test_start:test_end]
            bench_window = (
                benchmark.loc[dates_window[0] : dates_window[-1]]
                if benchmark is not None
                else None
            )

            sub_engine = BacktestEngine(
                prices=prices_window,
                returns=returns_window,
                initial_capital=self.initial_capital,
                commission=self.commission,
                slippage=self.slippage,
            )

            fold_result = sub_engine.run(strategy=strategy, benchmark=bench_window)
            fold_result.metadata["fold"] = fold
            fold_result.metadata["train_start"] = str(self._dates[max(0, test_start - train_window)].date())
            fold_result.metadata["train_end"] = str(self._dates[test_start - 1].date())
            fold_result.metadata["test_start"] = str(dates_window[0].date())
            fold_result.metadata["test_end"] = str(dates_window[-1].date())

            results.append(fold_result)
            fold += 1
            start += step
            logger.info(
                "Fold %d: test [%s → %s]",
                fold,
                fold_result.metadata["test_start"],
                fold_result.metadata["test_end"],
            )

        logger.info("Walk-forward complete: %d folds", len(results))
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _execute_trades(
        self,
        date: pd.Timestamp,
        current: pd.Series,
        target: pd.Series,
        portfolio_value: float,
        trade_log: List[Dict],
    ) -> float:
        """
        Compute trade costs when transitioning from current to target weights.

        Returns
        -------
        float
            Total transaction cost as a fraction of portfolio value.
        """
        delta = target - current
        total_cost = 0.0

        for ticker, dw in delta.items():
            if abs(dw) < 1e-6:
                continue
            notional = abs(dw) * portfolio_value
            cost = notional * (self.commission + self.slippage)
            total_cost += cost
            trade_log.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "side": "BUY" if dw > 0 else "SELL",
                    "delta_weight": dw,
                    "cost": cost,
                }
            )

        return total_cost

    # ------------------------------------------------------------------
    # Convenience strategies (factory methods)
    # ------------------------------------------------------------------

    @staticmethod
    def equal_weight_strategy(
        date: pd.Timestamp,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> pd.Series:
        """
        Simple equal-weight long-only benchmark strategy.

        Returns 1/N weights for all tickers.
        """
        tickers = prices.columns.tolist()
        n = len(tickers)
        return pd.Series(1.0 / n, index=tickers)

    @staticmethod
    def make_signal_strategy(
        signal_df: pd.DataFrame,
        method: str = "rank",
        long_only: bool = False,
        max_weight: float = 0.10,
    ) -> Callable[[pd.Timestamp, pd.DataFrame, pd.DataFrame], pd.Series]:
        """
        Factory: create a strategy function from a pre-computed signal DataFrame.

        Parameters
        ----------
        signal_df : pd.DataFrame
            Pre-computed signal (same dates/tickers as prices).
        method : str
            Weight conversion method: 'rank', 'zscore', 'raw'.
        long_only : bool
            If True, suppress short positions.
        max_weight : float
            Max weight per asset.

        Returns
        -------
        Callable
            Strategy function compatible with ``BacktestEngine.run()``.
        """
        from rentech.portfolio.optimizer import PortfolioOptimizer

        def strategy(
            date: pd.Timestamp,
            prices: pd.DataFrame,
            returns: pd.DataFrame,
        ) -> pd.Series:
            # Get the signal row for this date (or the most recent available)
            available = signal_df.index[signal_df.index <= date]
            if len(available) == 0:
                return pd.Series(0.0, index=prices.columns)
            last_date = available[-1]
            signal_row = signal_df.loc[last_date]

            # Use a dummy optimizer just for signal_to_weights
            dummy_opt = PortfolioOptimizer(returns=returns)
            return dummy_opt.signal_to_weights(
                signal_row, method=method, long_only=long_only, max_weight=max_weight
            )

        return strategy
