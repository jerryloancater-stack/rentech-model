"""
Mean-reversion signal generators.

Implements:
- Z-score mean reversion
- Bollinger Band signals
- Pairs trading / cointegration spread signals
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class MeanReversionSignals:
    """
    Mean-reversion alpha signals.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices with DatetimeIndex and tickers as columns.
    """

    def __init__(self, prices: pd.DataFrame) -> None:
        self.prices = prices

    # ------------------------------------------------------------------
    # Z-score mean reversion
    # ------------------------------------------------------------------

    def zscore_signal(
        self,
        window: int = 60,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
    ) -> pd.DataFrame:
        """
        Rolling z-score mean-reversion signal.

        For each ticker, compute the rolling z-score of log prices.
        Signal is -1 (short) when z > entry_threshold (overvalued),
        +1 (long) when z < -entry_threshold (undervalued),
        and 0 when abs(z) < exit_threshold.

        Parameters
        ----------
        window : int
            Rolling window in bars (default 60 ≈ 3 months).
        entry_threshold : float
            Abs z-score above which to enter a position (default 2.0).
        exit_threshold : float
            Abs z-score below which to exit / flatten (default 0.5).

        Returns
        -------
        pd.DataFrame
            Signal: continuous z-score (negated so +score = long bias).
        """
        log_px = np.log(self.prices)
        mean = log_px.rolling(window, min_periods=window // 2).mean()
        std = log_px.rolling(window, min_periods=window // 2).std().replace(0, np.nan)
        z = (log_px - mean) / std
        # Negate: high z-score → overvalued → short signal
        return -z

    def zscore_positions(
        self,
        window: int = 60,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
    ) -> pd.DataFrame:
        """
        Discretised z-score positions (+1 / 0 / -1).

        Parameters
        ----------
        window, entry_threshold, exit_threshold : same as zscore_signal.

        Returns
        -------
        pd.DataFrame
            +1 (long), -1 (short), 0 (flat) positions.
        """
        z = -self.zscore_signal(window, entry_threshold, exit_threshold)  # raw z-score
        pos = pd.DataFrame(np.zeros_like(z.values), index=z.index, columns=z.columns)

        for col in z.columns:
            series = z[col]
            current_pos = 0
            positions = []
            for val in series:
                if np.isnan(val):
                    positions.append(np.nan)
                    continue
                if current_pos == 0:
                    if val > entry_threshold:
                        current_pos = -1
                    elif val < -entry_threshold:
                        current_pos = 1
                elif current_pos == 1 and val > -exit_threshold:
                    current_pos = 0
                elif current_pos == -1 and val < exit_threshold:
                    current_pos = 0
                positions.append(current_pos)
            pos[col] = positions

        return pos

    # ------------------------------------------------------------------
    # Bollinger Bands
    # ------------------------------------------------------------------

    def bollinger_bands(
        self,
        window: int = 20,
        num_std: float = 2.0,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Bollinger Bands.

        Parameters
        ----------
        window : int
            Rolling window for the middle band (SMA).
        num_std : float
            Number of standard deviations for upper/lower bands.

        Returns
        -------
        tuple of (middle_band, upper_band, lower_band)
        """
        middle = self.prices.rolling(window, min_periods=window).mean()
        std = self.prices.rolling(window, min_periods=window).std()
        upper = middle + num_std * std
        lower = middle - num_std * std
        return middle, upper, lower

    def bollinger_signal(
        self,
        window: int = 20,
        num_std: float = 2.0,
    ) -> pd.DataFrame:
        """
        Bollinger Band mean-reversion signal.

        %B indicator: (price - lower) / (upper - lower), centred at 0.5.
        Shifted to [-0.5, 0.5] and negated so:
          - Price near upper band → negative signal (short)
          - Price near lower band → positive signal (long)

        Returns
        -------
        pd.DataFrame
            Signal in range approximately [-0.5, +0.5].
        """
        middle, upper, lower = self.bollinger_bands(window, num_std)
        band_width = (upper - lower).replace(0, np.nan)
        pct_b = (self.prices - lower) / band_width  # 0 = at lower, 1 = at upper
        # Centre and negate: 0.5 → 0, >0.5 → negative, <0.5 → positive
        return 0.5 - pct_b

    def bollinger_bandwidth(self, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        """
        Bollinger BandWidth: (upper - lower) / middle band.

        High bandwidth → high volatility → mean reversion less reliable.

        Returns
        -------
        pd.DataFrame
            BandWidth values.
        """
        middle, upper, lower = self.bollinger_bands(window, num_std)
        return (upper - lower) / middle.replace(0, np.nan)

    # ------------------------------------------------------------------
    # Pairs trading / cointegration
    # ------------------------------------------------------------------

    def find_cointegrated_pairs(
        self,
        pvalue_threshold: float = 0.05,
        min_history: int = 252,
    ) -> list[Tuple[str, str, float]]:
        """
        Find cointegrated pairs using the Engle-Granger two-step test.

        Parameters
        ----------
        pvalue_threshold : float
            Maximum p-value for cointegration test (default 0.05).
        min_history : int
            Minimum overlapping observations required.

        Returns
        -------
        list of (ticker_a, ticker_b, p_value) sorted by p-value ascending.
        """
        from statsmodels.tsa.stattools import coint

        tickers = self.prices.columns.tolist()
        pairs = []

        for i, a in enumerate(tickers):
            for b in tickers[i + 1 :]:
                common = self.prices[[a, b]].dropna()
                if len(common) < min_history:
                    continue
                try:
                    _, pval, _ = coint(common[a].values, common[b].values)
                    if pval < pvalue_threshold:
                        pairs.append((a, b, float(pval)))
                except Exception as exc:
                    logger.debug("coint(%s, %s) failed: %s", a, b, exc)

        pairs.sort(key=lambda x: x[2])
        return pairs

    def pairs_spread(
        self,
        ticker_a: str,
        ticker_b: str,
        window: int = 252,
    ) -> pd.Series:
        """
        Compute the OLS-hedged spread between two cointegrated tickers.

        Regresses log(P_b) onto log(P_a) using a rolling window to get
        a time-varying hedge ratio, then returns the residual spread.

        Parameters
        ----------
        ticker_a, ticker_b : str
            Tickers to spread.
        window : int
            Rolling regression window.

        Returns
        -------
        pd.Series
            Spread (residual) time series.
        """
        log_a = np.log(self.prices[ticker_a])
        log_b = np.log(self.prices[ticker_b])

        spread = pd.Series(index=log_a.index, dtype=float)

        for i in range(window, len(log_a) + 1):
            xa = log_a.iloc[i - window : i].values
            xb = log_b.iloc[i - window : i].values
            mask = np.isfinite(xa) & np.isfinite(xb)
            if mask.sum() < window // 2:
                continue
            slope, intercept, *_ = stats.linregress(xa[mask], xb[mask])
            date = log_a.index[i - 1]
            spread.loc[date] = log_b.iloc[i - 1] - (slope * log_a.iloc[i - 1] + intercept)

        return spread

    def pairs_spread_zscore(
        self,
        ticker_a: str,
        ticker_b: str,
        hedge_window: int = 252,
        zscore_window: int = 60,
    ) -> pd.Series:
        """
        Z-scored pairs spread — the trading signal for pairs strategies.

        Parameters
        ----------
        ticker_a, ticker_b : str
            The two legs of the pair.
        hedge_window : int
            Rolling OLS window for hedge ratio estimation.
        zscore_window : int
            Rolling window for z-score normalisation of the spread.

        Returns
        -------
        pd.Series
            Z-scored spread; negate to get long/short signal (spread too wide → short A, long B).
        """
        spread = self.pairs_spread(ticker_a, ticker_b, window=hedge_window)
        mean = spread.rolling(zscore_window, min_periods=zscore_window // 2).mean()
        std = spread.rolling(zscore_window, min_periods=zscore_window // 2).std().replace(0, np.nan)
        return (spread - mean) / std

    # ------------------------------------------------------------------
    # Combined mean-reversion score
    # ------------------------------------------------------------------

    def combined_signal(
        self,
        weights: dict[str, float] | None = None,
        zscore_window: int = 60,
        bb_window: int = 20,
    ) -> pd.DataFrame:
        """
        Blend z-score and Bollinger Band signals.

        Parameters
        ----------
        weights : dict | None
            Keys 'zscore' and 'bb'. Default equal weight.

        Returns
        -------
        pd.DataFrame
            Composite signal, cross-sectionally z-scored.
        """
        if weights is None:
            weights = {"zscore": 1.0, "bb": 1.0}

        total = sum(weights.values())
        w = {k: v / total for k, v in weights.items()}

        zs = self.zscore_signal(zscore_window) * w.get("zscore", 0)
        bb = self.bollinger_signal(bb_window) * w.get("bb", 0)
        composite = zs + bb

        cs_mean = composite.mean(axis=1)
        cs_std = composite.std(axis=1).replace(0, np.nan)
        return composite.sub(cs_mean, axis=0).div(cs_std, axis=0)
