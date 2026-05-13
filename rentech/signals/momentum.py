"""
Momentum signal generators.

Implements:
- Cross-sectional momentum (rank-based)
- Time-series momentum (TSMOM)
- Rate-of-change (ROC)
- Moving-average crossover signals
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class MomentumSignals:
    """
    Collection of momentum-based alpha signals.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices with DatetimeIndex and tickers as columns.
    returns : pd.DataFrame | None
        Pre-computed log returns. If None, computed from prices.
    """

    def __init__(self, prices: pd.DataFrame, returns: pd.DataFrame | None = None) -> None:
        self.prices = prices
        self.returns = returns if returns is not None else np.log(prices / prices.shift(1)).dropna(how="all")

    # ------------------------------------------------------------------
    # Cross-sectional momentum
    # ------------------------------------------------------------------

    def cross_sectional_momentum(
        self,
        lookback: int = 252,
        skip: int = 21,
    ) -> pd.DataFrame:
        """
        Cross-sectional momentum signal.

        Rank tickers each day by their trailing ``lookback - skip`` day return,
        skipping the most recent ``skip`` days (standard 12-1 convention).

        Returns a DataFrame of z-scored ranks in [-1, 1] range.

        Parameters
        ----------
        lookback : int
            Total look-back window in trading days (default 252 = 12 months).
        skip : int
            Skip the most recent ``skip`` days to avoid short-term reversal.

        Returns
        -------
        pd.DataFrame
            Signal values in approximately [-1, 1]; NaN where insufficient history.
        """
        # Cumulative return from (t-lookback) to (t-skip)
        cum_ret = self.prices.shift(skip) / self.prices.shift(lookback) - 1

        # Cross-sectional rank → z-score
        def rank_row(row: pd.Series) -> pd.Series:
            valid = row.dropna()
            if len(valid) < 2:
                return row * np.nan
            ranked = valid.rank(pct=True) * 2 - 1  # scale to [-1, 1]
            return ranked.reindex(row.index)

        signal = cum_ret.apply(rank_row, axis=1)
        return signal

    def cross_sectional_momentum_zscore(
        self,
        lookback: int = 252,
        skip: int = 21,
    ) -> pd.DataFrame:
        """
        Cross-sectional momentum as z-score (de-meaned, scaled by cross-sectional std).

        Returns
        -------
        pd.DataFrame
            Z-scored signal across the cross-section on each date.
        """
        cum_ret = self.prices.shift(skip) / self.prices.shift(lookback) - 1
        mean = cum_ret.mean(axis=1)
        std = cum_ret.std(axis=1).replace(0, np.nan)
        signal = cum_ret.sub(mean, axis=0).div(std, axis=0)
        return signal

    # ------------------------------------------------------------------
    # Time-series momentum
    # ------------------------------------------------------------------

    def time_series_momentum(
        self,
        lookback: int = 252,
        vol_target: float = 0.15,
        vol_window: int = 60,
    ) -> pd.DataFrame:
        """
        Time-series momentum signal (Moskowitz, Ooi & Pedersen 2012).

        Sign of the trailing ``lookback``-day return, scaled by the inverse
        of realised volatility so that each instrument targets ``vol_target``
        annualised volatility.

        Returns
        -------
        pd.DataFrame
            Signed, volatility-scaled position sizing signal.
        """
        # 12-month return
        past_ret = self.prices / self.prices.shift(lookback) - 1

        # Ex-ante vol estimate (annualised)
        daily_vol = self.returns.rolling(vol_window, min_periods=vol_window // 2).std()
        ann_vol = daily_vol * np.sqrt(252)

        # Vol-scaled signal: sign × (vol_target / realised_vol)
        signal = np.sign(past_ret) * (vol_target / ann_vol.replace(0, np.nan))
        return signal.clip(-3, 3)  # cap leverage at 3×

    # ------------------------------------------------------------------
    # Rate of change
    # ------------------------------------------------------------------

    def rate_of_change(self, period: int = 21) -> pd.DataFrame:
        """
        Rate-of-change (ROC) signal: (P_t / P_{t-n}) - 1.

        Parameters
        ----------
        period : int
            Look-back period in bars (default 21 ≈ 1 month).

        Returns
        -------
        pd.DataFrame
            ROC values.
        """
        return self.prices / self.prices.shift(period) - 1

    def roc_zscore(self, period: int = 21, norm_window: int = 252) -> pd.DataFrame:
        """
        Rate-of-change normalised as a rolling z-score.

        Parameters
        ----------
        period : int
            ROC computation period.
        norm_window : int
            Window for rolling mean/std normalisation.

        Returns
        -------
        pd.DataFrame
            Z-scored ROC signal.
        """
        roc = self.rate_of_change(period)
        mean = roc.rolling(norm_window, min_periods=norm_window // 2).mean()
        std = roc.rolling(norm_window, min_periods=norm_window // 2).std().replace(0, np.nan)
        return (roc - mean) / std

    # ------------------------------------------------------------------
    # Moving-average crossover
    # ------------------------------------------------------------------

    def ma_crossover(
        self,
        fast: int = 50,
        slow: int = 200,
        signal_type: str = "sign",
    ) -> pd.DataFrame:
        """
        Moving-average crossover signal.

        Parameters
        ----------
        fast : int
            Fast MA window (default 50).
        slow : int
            Slow MA window (default 200).
        signal_type : str
            'sign'  → +1 / -1 binary signal.
            'ratio' → (fast_MA / slow_MA) - 1 continuous signal.

        Returns
        -------
        pd.DataFrame
            Signal values.
        """
        fast_ma = self.prices.rolling(fast, min_periods=fast).mean()
        slow_ma = self.prices.rolling(slow, min_periods=slow).mean()

        if signal_type == "sign":
            return np.sign(fast_ma - slow_ma)
        elif signal_type == "ratio":
            return fast_ma / slow_ma.replace(0, np.nan) - 1
        else:
            raise ValueError(f"Unknown signal_type: {signal_type!r}. Use 'sign' or 'ratio'.")

    # ------------------------------------------------------------------
    # Combined momentum score
    # ------------------------------------------------------------------

    def combined_signal(
        self,
        weights: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """
        Blend multiple momentum signals into a single composite score.

        Parameters
        ----------
        weights : dict | None
            Keys: 'xsmom', 'tsmom', 'roc', 'ma'.
            Values: relative weights (will be normalised to sum to 1).
            Default: equal weight across all four.

        Returns
        -------
        pd.DataFrame
            Composite signal, cross-sectionally z-scored.
        """
        if weights is None:
            weights = {"xsmom": 1.0, "tsmom": 1.0, "roc": 1.0, "ma": 1.0}

        total = sum(weights.values())
        w = {k: v / total for k, v in weights.items()}

        signals = {}
        if w.get("xsmom", 0):
            signals["xsmom"] = self.cross_sectional_momentum_zscore()
        if w.get("tsmom", 0):
            ts = self.time_series_momentum()
            # z-score for combination
            ts_mean = ts.mean(axis=1)
            ts_std = ts.std(axis=1).replace(0, np.nan)
            signals["tsmom"] = ts.sub(ts_mean, axis=0).div(ts_std, axis=0)
        if w.get("roc", 0):
            signals["roc"] = self.roc_zscore()
        if w.get("ma", 0):
            signals["ma"] = self.ma_crossover(signal_type="ratio")

        composite = sum(sig * w[name] for name, sig in signals.items())
        # Final cross-sectional z-score
        cs_mean = composite.mean(axis=1)
        cs_std = composite.std(axis=1).replace(0, np.nan)
        return composite.sub(cs_mean, axis=0).div(cs_std, axis=0)
