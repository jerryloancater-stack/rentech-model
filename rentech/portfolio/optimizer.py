"""
Portfolio construction and optimization.

Implements:
- Mean-variance (Markowitz) optimization via scipy
- Risk parity (equal risk contribution) weighting
- Signal combination / blending with configurable weights
- Position sizing utilities
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

# Numerical stability floor for covariance matrices
_EPSILON = 1e-8


class PortfolioOptimizer:
    """
    Portfolio optimizer supporting mean-variance and risk-parity methods.

    Parameters
    ----------
    returns : pd.DataFrame
        Historical daily returns (log or simple) with DatetimeIndex.
    signals : pd.DataFrame | None
        Alpha signals matrix (same shape as returns). Used for signal-weighted
        or signal-blended portfolios.
    risk_free_rate : float
        Annualised risk-free rate for Sharpe-ratio optimisation (default 0.04).
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        signals: pd.DataFrame | None = None,
        risk_free_rate: float = 0.04,
    ) -> None:
        self.returns = returns
        self.signals = signals
        self.risk_free_rate = risk_free_rate
        self._cov: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Covariance estimation
    # ------------------------------------------------------------------

    def sample_covariance(
        self,
        window: Optional[int] = None,
        annualize: bool = True,
    ) -> pd.DataFrame:
        """
        Sample covariance matrix.

        Parameters
        ----------
        window : int | None
            If provided, use only the last ``window`` rows.
        annualize : bool
            Multiply by 252 to annualise (default True).

        Returns
        -------
        pd.DataFrame
            Covariance matrix.
        """
        ret = self.returns.dropna()
        if window is not None:
            ret = ret.tail(window)
        cov = ret.cov()
        if annualize:
            cov = cov * 252
        return cov

    def ledoit_wolf_covariance(self, annualize: bool = True) -> pd.DataFrame:
        """
        Ledoit-Wolf shrinkage covariance estimator.

        More stable than sample covariance for small T/N ratios.

        Returns
        -------
        pd.DataFrame
            Shrinkage covariance matrix.
        """
        from sklearn.covariance import LedoitWolf

        ret = self.returns.dropna().values
        lw = LedoitWolf().fit(ret)
        cov_arr = lw.covariance_
        if annualize:
            cov_arr = cov_arr * 252
        return pd.DataFrame(cov_arr, index=self.returns.columns, columns=self.returns.columns)

    # ------------------------------------------------------------------
    # Mean-Variance Optimization
    # ------------------------------------------------------------------

    def mean_variance(
        self,
        objective: str = "max_sharpe",
        target_return: Optional[float] = None,
        target_vol: Optional[float] = None,
        long_only: bool = False,
        max_weight: float = 0.20,
        min_weight: float = -0.20,
        use_shrinkage: bool = True,
        window: Optional[int] = 252,
    ) -> pd.Series:
        """
        Mean-variance portfolio optimization.

        Parameters
        ----------
        objective : str
            'max_sharpe'     → maximise Sharpe ratio (default)
            'min_variance'   → minimum variance portfolio
            'target_return'  → minimise variance subject to return target
            'target_vol'     → maximise return subject to vol target
        target_return : float | None
            Required annualised return if objective='target_return'.
        target_vol : float | None
            Required annualised volatility if objective='target_vol'.
        long_only : bool
            If True, constrain weights ≥ 0.
        max_weight : float
            Maximum weight per asset (default 20%).
        min_weight : float
            Minimum weight per asset (default -20% for long/short).
        use_shrinkage : bool
            Use Ledoit-Wolf covariance (default True).
        window : int | None
            Rolling window for estimation.

        Returns
        -------
        pd.Series
            Optimal weights indexed by ticker.
        """
        ret = self.returns.dropna()
        if window is not None:
            ret = ret.tail(window)

        tickers = ret.columns.tolist()
        n = len(tickers)
        mu = ret.mean() * 252  # Annualised expected return

        if use_shrinkage:
            try:
                cov = self.ledoit_wolf_covariance(annualize=True)[tickers].loc[tickers]
            except Exception:
                cov = self.sample_covariance(window=window)[tickers].loc[tickers]
        else:
            cov = self.sample_covariance(window=window)[tickers].loc[tickers]

        cov_arr = cov.values + np.eye(n) * _EPSILON
        mu_arr = mu.values
        rf_daily = self.risk_free_rate / 252

        # Bounds
        if long_only:
            bounds = [(max(0, min_weight), max_weight)] * n
        else:
            bounds = [(min_weight, max_weight)] * n

        # Constraints: weights sum to 1
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        # Initial guess: equal weight
        w0 = np.ones(n) / n

        if objective == "max_sharpe":
            def neg_sharpe(w: np.ndarray) -> float:
                port_ret = float(mu_arr @ w)
                port_vol = float(np.sqrt(w @ cov_arr @ w))
                if port_vol < _EPSILON:
                    return 0.0
                return -(port_ret - self.risk_free_rate) / port_vol

            result = minimize(
                neg_sharpe,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 1000, "ftol": 1e-9},
            )

        elif objective == "min_variance":
            def portfolio_vol(w: np.ndarray) -> float:
                return float(np.sqrt(w @ cov_arr @ w))

            result = minimize(
                portfolio_vol,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 1000},
            )

        elif objective == "target_return":
            if target_return is None:
                raise ValueError("target_return must be specified for 'target_return' objective.")
            constraints.append({"type": "eq", "fun": lambda w: mu_arr @ w - target_return})

            def portfolio_vol(w: np.ndarray) -> float:
                return float(np.sqrt(w @ cov_arr @ w))

            result = minimize(
                portfolio_vol,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 1000},
            )

        elif objective == "target_vol":
            if target_vol is None:
                raise ValueError("target_vol must be specified for 'target_vol' objective.")
            constraints.append(
                {"type": "ineq", "fun": lambda w: target_vol - np.sqrt(w @ cov_arr @ w)}
            )

            def neg_return(w: np.ndarray) -> float:
                return -float(mu_arr @ w)

            result = minimize(
                neg_return,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 1000},
            )

        else:
            raise ValueError(f"Unknown objective: {objective!r}")

        if not result.success:
            logger.warning("Optimizer did not converge: %s — falling back to equal weight", result.message)
            weights = np.ones(n) / n
        else:
            weights = result.x

        return pd.Series(weights, index=tickers, name="weight")

    # ------------------------------------------------------------------
    # Risk Parity
    # ------------------------------------------------------------------

    def risk_parity(
        self,
        window: Optional[int] = 252,
        use_shrinkage: bool = True,
    ) -> pd.Series:
        """
        Risk parity (equal risk contribution) portfolio.

        Each asset contributes equally to total portfolio variance.
        Uses iterative numerical optimisation.

        Parameters
        ----------
        window : int | None
            Rolling window for covariance estimation.
        use_shrinkage : bool
            Use Ledoit-Wolf shrinkage covariance.

        Returns
        -------
        pd.Series
            Risk-parity weights (sum to 1, all positive).
        """
        ret = self.returns.dropna()
        if window is not None:
            ret = ret.tail(window)
        tickers = ret.columns.tolist()
        n = len(tickers)

        if use_shrinkage:
            try:
                cov = self.ledoit_wolf_covariance(annualize=True)[tickers].loc[tickers]
            except Exception:
                cov = self.sample_covariance(window=window)[tickers].loc[tickers]
        else:
            cov = self.sample_covariance(window=window)[tickers].loc[tickers]

        cov_arr = cov.values + np.eye(n) * _EPSILON

        def risk_contrib(w: np.ndarray) -> np.ndarray:
            """Marginal risk contribution of each asset."""
            port_var = w @ cov_arr @ w
            mrc = cov_arr @ w  # marginal risk contribution
            rc = w * mrc / (np.sqrt(port_var) + _EPSILON)  # risk contribution
            return rc

        def objective(w: np.ndarray) -> float:
            """Sum of squared pairwise differences in risk contributions."""
            rc = risk_contrib(w)
            target = np.ones(n) / n  # equal risk contribution
            return float(np.sum((rc - target) ** 2))

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(0.001, 1.0)] * n  # long-only, no zero weights
        w0 = np.ones(n) / n

        result = minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-12},
        )

        if not result.success:
            logger.warning("Risk parity optimizer did not converge — using vol-inverse proxy")
            vols = np.sqrt(np.diag(cov_arr))
            inv_vol = 1.0 / (vols + _EPSILON)
            weights = inv_vol / inv_vol.sum()
        else:
            weights = result.x / result.x.sum()

        return pd.Series(weights, index=tickers, name="risk_parity_weight")

    def inverse_volatility(self, window: int = 60) -> pd.Series:
        """
        Simple inverse-volatility weighting.

        Parameters
        ----------
        window : int
            Rolling window for volatility estimation.

        Returns
        -------
        pd.Series
            Normalised inverse-vol weights.
        """
        vol = self.returns.tail(window).std() * np.sqrt(252)
        inv_vol = 1.0 / vol.replace(0, np.nan)
        return (inv_vol / inv_vol.sum()).rename("inv_vol_weight")

    # ------------------------------------------------------------------
    # Signal combination
    # ------------------------------------------------------------------

    def combine_signals(
        self,
        signal_dict: Dict[str, pd.DataFrame],
        weights: Dict[str, float] | None = None,
        date: Optional[pd.Timestamp] = None,
    ) -> pd.Series:
        """
        Blend multiple alpha signals into a single target-weight vector.

        Parameters
        ----------
        signal_dict : dict[str, pd.DataFrame]
            Named signal DataFrames (same columns/index as returns).
        weights : dict[str, float] | None
            Signal blend weights. Default: equal weight.
        date : pd.Timestamp | None
            Date slice to extract from signal DataFrames.
            If None, uses the last available date.

        Returns
        -------
        pd.Series
            Blended, normalised signal for each ticker.
        """
        if weights is None:
            weights = {k: 1.0 for k in signal_dict}

        total = sum(weights.values())
        w = {k: v / total for k, v in weights.items()}

        blended: Optional[pd.Series] = None
        for name, sig_df in signal_dict.items():
            if date is None:
                row = sig_df.iloc[-1]
            else:
                nearest = sig_df.index.asof(date)
                row = sig_df.loc[nearest]

            weighted = row * w.get(name, 0.0)
            blended = weighted if blended is None else blended.add(weighted, fill_value=0)

        if blended is None:
            raise ValueError("No valid signals provided.")

        # Normalise to sum-of-abs = 1 (dollar-neutral long/short)
        abs_sum = blended.abs().sum()
        if abs_sum > _EPSILON:
            blended = blended / abs_sum
        return blended

    def signal_to_weights(
        self,
        signal: pd.Series,
        method: str = "rank",
        long_only: bool = False,
        max_weight: float = 0.10,
    ) -> pd.Series:
        """
        Convert a raw signal vector to portfolio weights.

        Parameters
        ----------
        signal : pd.Series
            Raw signal values per ticker.
        method : str
            'rank'   → rank-based (uniform quantile spacing)
            'zscore' → z-score-based (signal directly as weight)
            'raw'    → pass signal through as-is
        long_only : bool
            If True, zero out negative weights.
        max_weight : float
            Maximum absolute weight per asset.

        Returns
        -------
        pd.Series
            Final portfolio weights.
        """
        sig = signal.dropna()

        if method == "rank":
            ranked = sig.rank(pct=True) - 0.5  # [-0.5, +0.5]
            weights = ranked
        elif method == "zscore":
            mu = sig.mean()
            sd = sig.std()
            weights = (sig - mu) / (sd + _EPSILON)
        elif method == "raw":
            weights = sig.copy()
        else:
            raise ValueError(f"Unknown method: {method!r}. Use 'rank', 'zscore', or 'raw'.")

        if long_only:
            weights = weights.clip(lower=0)

        # Clip to max_weight
        weights = weights.clip(lower=-max_weight, upper=max_weight)

        # Normalise
        abs_sum = weights.abs().sum()
        if abs_sum > _EPSILON:
            weights = weights / abs_sum

        return weights.reindex(signal.index, fill_value=0.0)
