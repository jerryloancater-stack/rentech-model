"""
Data fetching, cleaning, and normalization utilities.

Wraps yfinance to provide clean OHLCV DataFrames with consistent
column structure, missing-data handling, and return computation.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataFetcher:
    """
    Central data acquisition class.

    Parameters
    ----------
    tickers : list[str]
        Universe of ticker symbols to fetch.
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.
    interval : str
        Data frequency: '1d', '1wk', '1mo', etc.
    """

    def __init__(
        self,
        tickers: List[str],
        start: str,
        end: str,
        interval: str = "1d",
    ) -> None:
        self.tickers = [t.upper() for t in tickers]
        self.start = start
        self.end = end
        self.interval = interval
        self._prices: Optional[pd.DataFrame] = None
        self._returns: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch(self, progress: bool = False) -> pd.DataFrame:
        """
        Download adjusted closing prices for all tickers.

        Returns
        -------
        pd.DataFrame
            DataFrame with DatetimeIndex and tickers as columns (adj close).
        """
        logger.info("Fetching %d tickers [%s → %s]", len(self.tickers), self.start, self.end)
        raw = yf.download(
            tickers=self.tickers,
            start=self.start,
            end=self.end,
            interval=self.interval,
            auto_adjust=True,
            progress=progress,
        )

        if raw.empty:
            raise ValueError("yfinance returned empty DataFrame — check tickers/dates.")

        # Handle single vs. multi-ticker column structure
        if len(self.tickers) == 1:
            close = raw[["Close"]].rename(columns={"Close": self.tickers[0]})
        else:
            close = raw["Close"]
            if isinstance(close.columns, pd.MultiIndex):
                close.columns = close.columns.get_level_values(0)

        self._prices = clean_prices(close)
        return self._prices

    def fetch_ohlcv(self, ticker: str, progress: bool = False) -> pd.DataFrame:
        """
        Download full OHLCV data for a single ticker.

        Returns
        -------
        pd.DataFrame
            Columns: Open, High, Low, Close, Volume
        """
        ticker = ticker.upper()
        logger.info("Fetching OHLCV for %s", ticker)
        raw = yf.download(
            tickers=ticker,
            start=self.start,
            end=self.end,
            interval=self.interval,
            auto_adjust=True,
            progress=progress,
        )
        if raw.empty:
            raise ValueError(f"No data returned for {ticker}")
        raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        raw.index = pd.to_datetime(raw.index)
        raw = raw.dropna(how="all")
        return raw

    @property
    def prices(self) -> pd.DataFrame:
        """Return cached prices, fetching if not yet downloaded."""
        if self._prices is None:
            self.fetch()
        return self._prices  # type: ignore[return-value]

    @property
    def returns(self) -> pd.DataFrame:
        """Daily log returns computed from adjusted close prices."""
        if self._returns is None:
            self._returns = compute_log_returns(self.prices)
        return self._returns

    @property
    def simple_returns(self) -> pd.DataFrame:
        """Daily simple (arithmetic) returns."""
        return self.prices.pct_change().dropna(how="all")

    def zscore_prices(self) -> pd.DataFrame:
        """Cross-sectional z-score normalised prices (rolling 252-day)."""
        return rolling_zscore(self.prices, window=252)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"DataFetcher(tickers={self.tickers}, start={self.start!r}, end={self.end!r})"
        )


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def fetch_prices(
    tickers: Union[str, List[str]],
    start: str,
    end: str,
    interval: str = "1d",
    progress: bool = False,
) -> pd.DataFrame:
    """
    Convenience function — fetch adjusted close prices.

    Parameters
    ----------
    tickers : str | list[str]
        One or more ticker symbols.
    start, end : str
        Date range in 'YYYY-MM-DD' format.
    interval : str
        Bar frequency (default '1d').

    Returns
    -------
    pd.DataFrame
        Cleaned adjusted-close DataFrame.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    fetcher = DataFetcher(tickers=tickers, start=start, end=end, interval=interval)
    return fetcher.fetch(progress=progress)


def clean_prices(df: pd.DataFrame, fill_method: str = "ffill", min_periods: int = 30) -> pd.DataFrame:
    """
    Clean a raw price DataFrame.

    Steps:
    1. Ensure DatetimeIndex.
    2. Drop columns with insufficient history.
    3. Forward-fill then back-fill minor gaps.
    4. Drop any remaining all-NaN rows.

    Parameters
    ----------
    df : pd.DataFrame
        Raw price data.
    fill_method : str
        'ffill', 'bfill', or 'interpolate'.
    min_periods : int
        Minimum non-NaN rows required to keep a column.

    Returns
    -------
    pd.DataFrame
        Cleaned price DataFrame.
    """
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    # Drop tickers with too little data
    df = df.dropna(axis=1, thresh=min_periods)

    if fill_method == "ffill":
        df = df.ffill().bfill()
    elif fill_method == "bfill":
        df = df.bfill().ffill()
    elif fill_method == "interpolate":
        df = df.interpolate(method="time").ffill().bfill()
    else:
        raise ValueError(f"Unknown fill_method: {fill_method!r}")

    df = df.dropna(how="all")
    return df


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns: ln(P_t / P_{t-1}).

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices.

    Returns
    -------
    pd.DataFrame
        Log return DataFrame (first row dropped).
    """
    log_ret = np.log(prices / prices.shift(1))
    return log_ret.dropna(how="all")


def rolling_zscore(series: Union[pd.DataFrame, pd.Series], window: int = 252) -> Union[pd.DataFrame, pd.Series]:
    """
    Rolling z-score normalisation.

    Parameters
    ----------
    series : pd.DataFrame | pd.Series
        Input time series.
    window : int
        Look-back window in bars.

    Returns
    -------
    Same type as input — z-scored values.
    """
    mean = series.rolling(window=window, min_periods=window // 2).mean()
    std = series.rolling(window=window, min_periods=window // 2).std()
    return (series - mean) / std.replace(0, np.nan)


def align_prices(*dfs: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """
    Align multiple DataFrames to a shared DatetimeIndex (inner join).

    Returns
    -------
    tuple of aligned DataFrames
    """
    if not dfs:
        return ()
    idx = dfs[0].index
    for d in dfs[1:]:
        idx = idx.intersection(d.index)
    return tuple(d.loc[idx] for d in dfs)
