"""
Statistical signal generators.

Implements:
- Hidden Markov Model (HMM) regime detection
- PCA factor extraction
- Autocorrelation-based signals
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class StatisticalSignals:
    """
    Statistical alpha signals: regime detection, PCA factors, autocorrelation.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices with DatetimeIndex.
    returns : pd.DataFrame | None
        Pre-computed log returns; computed from prices if None.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame | None = None,
    ) -> None:
        self.prices = prices
        self.returns = (
            returns
            if returns is not None
            else np.log(prices / prices.shift(1)).dropna(how="all")
        )

    # ------------------------------------------------------------------
    # HMM Regime Detection
    # ------------------------------------------------------------------

    def hmm_regimes(
        self,
        n_regimes: int = 2,
        n_iter: int = 200,
        covariance_type: str = "full",
        feature_window: int = 21,
    ) -> pd.Series:
        """
        Detect market regimes using a Gaussian Hidden Markov Model.

        Features: rolling mean return, rolling volatility, rolling skewness.

        Parameters
        ----------
        n_regimes : int
            Number of hidden states (default 2: bull/bear).
        n_iter : int
            HMM EM iteration limit.
        covariance_type : str
            HMM covariance structure ('full', 'diag', 'tied', 'spherical').
        feature_window : int
            Rolling window for feature extraction.

        Returns
        -------
        pd.Series
            Integer regime labels (0 to n_regimes-1).
        """
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError as e:
            raise ImportError("hmmlearn is required for HMM regime detection. pip install hmmlearn") from e

        # Use aggregate market return (equal-weight)
        agg_ret = self.returns.mean(axis=1).dropna()

        # Build feature matrix: mean, vol, skew over rolling window
        feat_mean = agg_ret.rolling(feature_window, min_periods=feature_window // 2).mean()
        feat_vol = agg_ret.rolling(feature_window, min_periods=feature_window // 2).std()
        feat_skew = agg_ret.rolling(feature_window, min_periods=feature_window // 2).skew()

        features = pd.concat([feat_mean, feat_vol, feat_skew], axis=1).dropna()
        features.columns = ["mean", "vol", "skew"]

        scaler = StandardScaler()
        X = scaler.fit_transform(features.values)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GaussianHMM(
                n_components=n_regimes,
                covariance_type=covariance_type,
                n_iter=n_iter,
                random_state=42,
            )
            model.fit(X)
            hidden_states = model.predict(X)

        regimes = pd.Series(hidden_states, index=features.index, name="regime")

        # Label regimes by mean return (regime 0 = lowest mean = bear)
        regime_means = {r: agg_ret.loc[regimes == r].mean() for r in range(n_regimes)}
        sorted_regimes = sorted(regime_means, key=regime_means.get)  # type: ignore[arg-type]
        remap = {old: new for new, old in enumerate(sorted_regimes)}
        regimes = regimes.map(remap)

        return regimes

    def hmm_signal(
        self,
        n_regimes: int = 2,
        n_iter: int = 200,
    ) -> pd.DataFrame:
        """
        Convert HMM regimes into a position signal.

        Regime 0 (bear) → -1, Regime 1 (bull) → +1.
        For n_regimes > 2, intermediate regimes are linearly scaled.

        Returns
        -------
        pd.DataFrame
            Signal DataFrame: same columns as prices, broadcast from regime series.
        """
        regimes = self.hmm_regimes(n_regimes=n_regimes, n_iter=n_iter)
        # Scale to [-1, +1]
        scaled = (regimes / (n_regimes - 1)) * 2 - 1
        # Broadcast to all tickers
        signal = pd.DataFrame(
            np.tile(scaled.values[:, None], (1, len(self.prices.columns))),
            index=scaled.index,
            columns=self.prices.columns,
        )
        return signal

    # ------------------------------------------------------------------
    # PCA Factor Extraction
    # ------------------------------------------------------------------

    def pca_factors(
        self,
        n_components: int = 5,
        window: int | None = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """
        Extract latent factors via PCA on the returns matrix.

        Parameters
        ----------
        n_components : int
            Number of principal components to retain.
        window : int | None
            If provided, use only the most recent ``window`` observations.

        Returns
        -------
        tuple of:
            factor_returns : pd.DataFrame  (T × n_components)
            loadings       : pd.DataFrame  (n_components × N tickers)
            explained_var  : np.ndarray    (n_components,) explained variance ratios
        """
        ret = self.returns.dropna()
        if window is not None:
            ret = ret.tail(window)

        # Drop columns with NaNs to get a clean matrix
        ret_clean = ret.dropna(axis=1)
        scaler = StandardScaler()
        X = scaler.fit_transform(ret_clean.values)

        n_comp = min(n_components, X.shape[1], X.shape[0])
        pca = PCA(n_components=n_comp, random_state=42)
        factor_scores = pca.fit_transform(X)

        factor_names = [f"PC{i+1}" for i in range(n_comp)]
        factor_returns = pd.DataFrame(factor_scores, index=ret_clean.index, columns=factor_names)
        loadings = pd.DataFrame(
            pca.components_, index=factor_names, columns=ret_clean.columns
        )
        explained_var = pca.explained_variance_ratio_

        logger.info(
            "PCA: %d components explain %.1f%% of variance",
            n_comp,
            explained_var.sum() * 100,
        )
        return factor_returns, loadings, explained_var

    def pca_residual_signal(
        self,
        n_components: int = 5,
        zscore_window: int = 60,
    ) -> pd.DataFrame:
        """
        PCA residual mean-reversion signal.

        Decomposes returns into systematic (factor) and idiosyncratic components.
        The residual (idiosyncratic) return is expected to mean-revert.

        Returns
        -------
        pd.DataFrame
            Z-scored idiosyncratic return signal.
        """
        ret = self.returns.dropna(axis=1).dropna()
        factor_ret, loadings, _ = self.pca_factors(n_components=n_components)

        # Reconstruct systematic returns
        aligned = ret.loc[factor_ret.index, loadings.columns]
        systematic = factor_ret @ loadings  # T × N
        residuals = aligned - systematic

        # Z-score the residuals
        mean = residuals.rolling(zscore_window, min_periods=zscore_window // 2).mean()
        std = residuals.rolling(zscore_window, min_periods=zscore_window // 2).std().replace(0, np.nan)
        z = (residuals - mean) / std
        return -z  # Negate: positive residual → short (overperformance → revert)

    # ------------------------------------------------------------------
    # Autocorrelation-based signals
    # ------------------------------------------------------------------

    def autocorrelation_signal(
        self,
        lag: int = 1,
        window: int = 60,
    ) -> pd.DataFrame:
        """
        Rolling autocorrelation signal.

        Positive autocorrelation → momentum (trend-following).
        Negative autocorrelation → mean reversion.

        Signal is the lagged return, weighted by its rolling autocorrelation
        with the current return. Essentially: bet in the direction indicated
        by the past return when autocorrelation is positive.

        Parameters
        ----------
        lag : int
            Autocorrelation lag (default 1 = day-over-day).
        window : int
            Rolling window for computing autocorrelation.

        Returns
        -------
        pd.DataFrame
            Signal: past return × sign(rolling autocorrelation).
        """
        ret = self.returns.copy()

        def rolling_autocorr(series: pd.Series, w: int, k: int) -> pd.Series:
            """Compute rolling autocorrelation at lag k."""
            ac = pd.Series(index=series.index, dtype=float)
            for i in range(w + k, len(series) + 1):
                chunk = series.iloc[i - w - k : i]
                x = chunk.iloc[k:].values
                y = chunk.iloc[:-k].values if k > 0 else chunk.values
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() < w // 2:
                    continue
                corr = np.corrcoef(x[mask], y[mask])[0, 1]
                ac.iloc[i - 1] = corr
            return ac

        signals = {}
        for col in ret.columns:
            ac = rolling_autocorr(ret[col], window, lag)
            # Signal: if autocorr > 0, use past return as direction (momentum)
            #         if autocorr < 0, fade past return (mean reversion)
            signals[col] = ret[col].shift(lag) * ac

        return pd.DataFrame(signals)

    def hurst_exponent(self, ticker: str, max_lag: int = 100) -> float:
        """
        Estimate the Hurst exponent for a single ticker's price series.

        H < 0.5 → mean-reverting
        H = 0.5 → random walk
        H > 0.5 → trending

        Parameters
        ----------
        ticker : str
            Single ticker symbol.
        max_lag : int
            Maximum lag for R/S analysis.

        Returns
        -------
        float
            Estimated Hurst exponent.
        """
        ts = np.log(self.prices[ticker].dropna()).values
        lags = range(2, min(max_lag, len(ts) // 2))
        rs_vals = []

        for lag in lags:
            n_chunks = len(ts) // lag
            rs_list = []
            for i in range(n_chunks):
                chunk = ts[i * lag : (i + 1) * lag]
                mean = np.mean(chunk)
                deviation = np.cumsum(chunk - mean)
                r = np.max(deviation) - np.min(deviation)
                s = np.std(chunk, ddof=1)
                if s > 0:
                    rs_list.append(r / s)
            if rs_list:
                rs_vals.append(np.mean(rs_list))
            else:
                rs_vals.append(np.nan)

        valid = [(np.log(lag), np.log(rs)) for lag, rs in zip(lags, rs_vals) if np.isfinite(rs)]
        if len(valid) < 2:
            return 0.5  # Default to random walk if insufficient data
        x, y = zip(*valid)
        slope, *_ = np.polyfit(x, y, 1)
        return float(slope)

    def hurst_signal(self, window: int = 252) -> pd.DataFrame:
        """
        Hurst-weighted signal: applies stronger mean-reversion or momentum
        bias based on the rolling Hurst exponent.

        Returns
        -------
        pd.DataFrame
            Signal: (0.5 - H) scaled — positive when mean-reverting, negative when trending.
            Multiply by a base signal to produce a Hurst-adjusted combined signal.
        """
        hurst_scores = {}
        for col in self.prices.columns:
            h = self.hurst_exponent(col, max_lag=min(100, window // 3))
            hurst_scores[col] = h

        # Create a static row broadcast (can be extended to rolling)
        hurst_series = pd.Series(hurst_scores)
        # 0.5 - H: positive if mean-reverting, negative if trending
        signal_row = 0.5 - hurst_series
        signal_df = pd.DataFrame(
            np.tile(signal_row.values, (len(self.prices), 1)),
            index=self.prices.index,
            columns=self.prices.columns,
        )
        return signal_df

    # ------------------------------------------------------------------
    # Combined statistical score
    # ------------------------------------------------------------------

    def combined_signal(
        self,
        weights: dict[str, float] | None = None,
        use_hmm: bool = True,
    ) -> pd.DataFrame:
        """
        Blend PCA residual and autocorrelation signals (optionally HMM-modulated).

        Parameters
        ----------
        weights : dict | None
            Keys: 'pca', 'autocorr'. Default equal weight.
        use_hmm : bool
            If True, multiply by HMM regime signal (+1 or -1).

        Returns
        -------
        pd.DataFrame
            Composite z-scored signal.
        """
        if weights is None:
            weights = {"pca": 1.0, "autocorr": 1.0}

        total = sum(weights.values())
        w = {k: v / total for k, v in weights.items()}

        pca_sig = self.pca_residual_signal() * w.get("pca", 0)
        ac_sig = self.autocorrelation_signal() * w.get("autocorr", 0)

        # Align indexes
        common_idx = pca_sig.index.intersection(ac_sig.index)
        common_cols = pca_sig.columns.intersection(ac_sig.columns)
        composite = (pca_sig.loc[common_idx, common_cols] + ac_sig.loc[common_idx, common_cols])

        if use_hmm:
            try:
                hmm_sig = self.hmm_signal()
                hmm_aligned = hmm_sig.reindex(index=composite.index, columns=composite.columns)
                composite = composite * hmm_aligned
            except Exception as exc:
                logger.warning("HMM modulation failed, skipping: %s", exc)

        cs_mean = composite.mean(axis=1)
        cs_std = composite.std(axis=1).replace(0, np.nan)
        return composite.sub(cs_mean, axis=0).div(cs_std, axis=0)
