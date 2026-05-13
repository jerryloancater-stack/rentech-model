#!/usr/bin/env python3
"""
run_backtest.py — CLI entry point for the RenTech quantitative model.

Examples
--------
# Run momentum strategy on tech stocks (2020–2023)
python scripts/run_backtest.py \\
    --tickers AAPL MSFT GOOGL AMZN NVDA \\
    --start 2020-01-01 --end 2023-12-31 \\
    --strategy momentum

# Mean-reversion on S&P 500 ETF + bonds, monthly rebalancing
python scripts/run_backtest.py \\
    --tickers SPY TLT GLD IEF LQD \\
    --start 2018-01-01 --end 2023-12-31 \\
    --strategy mean_reversion \\
    --rebalance M

# Combined statistical + momentum strategy, long-only
python scripts/run_backtest.py \\
    --tickers AAPL MSFT TSLA AMZN GOOGL \\
    --start 2019-01-01 --end 2023-12-31 \\
    --strategy combined --long-only

# Walk-forward validation
python scripts/run_backtest.py \\
    --tickers SPY QQQ IWM TLT GLD \\
    --start 2015-01-01 --end 2023-12-31 \\
    --strategy momentum --walk-forward
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

# Allow running from project root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

from rentech.data.fetcher import DataFetcher, fetch_prices
from rentech.signals.momentum import MomentumSignals
from rentech.signals.mean_reversion import MeanReversionSignals
from rentech.signals.statistical import StatisticalSignals
from rentech.portfolio.optimizer import PortfolioOptimizer
from rentech.backtest.engine import BacktestEngine
from rentech.utils.metrics import compute_metrics, print_tearsheet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_backtest")


# ------------------------------------------------------------------
# Signal/strategy builders
# ------------------------------------------------------------------


def build_momentum_signal(fetcher: DataFetcher) -> pd.DataFrame:
    """Build combined momentum signal."""
    logger.info("Building momentum signals...")
    sig = MomentumSignals(fetcher.prices, fetcher.returns)
    return sig.combined_signal()


def build_mean_reversion_signal(fetcher: DataFetcher) -> pd.DataFrame:
    """Build combined mean-reversion signal."""
    logger.info("Building mean-reversion signals...")
    sig = MeanReversionSignals(fetcher.prices)
    return sig.combined_signal()


def build_statistical_signal(fetcher: DataFetcher) -> pd.DataFrame:
    """Build statistical signal (PCA + autocorrelation, no HMM for speed)."""
    logger.info("Building statistical signals...")
    sig = StatisticalSignals(fetcher.prices, fetcher.returns)
    return sig.combined_signal(use_hmm=False)


def build_combined_signal(
    fetcher: DataFetcher,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Blend all three signal types."""
    if weights is None:
        weights = {"momentum": 0.4, "mean_reversion": 0.3, "statistical": 0.3}

    logger.info("Building combined signal (weights=%s)...", weights)
    mom_sig = build_momentum_signal(fetcher)
    mr_sig = build_mean_reversion_signal(fetcher)
    stat_sig = build_statistical_signal(fetcher)

    # Align
    common_idx = mom_sig.index.intersection(mr_sig.index).intersection(stat_sig.index)
    common_cols = mom_sig.columns.intersection(mr_sig.columns).intersection(stat_sig.columns)

    total = sum(weights.values())
    w = {k: v / total for k, v in weights.items()}

    combined = (
        mom_sig.loc[common_idx, common_cols] * w["momentum"]
        + mr_sig.loc[common_idx, common_cols] * w["mean_reversion"]
        + stat_sig.loc[common_idx, common_cols] * w["statistical"]
    )

    # Cross-sectional z-score
    cs_mean = combined.mean(axis=1)
    cs_std = combined.std(axis=1).replace(0, np.nan)
    return combined.sub(cs_mean, axis=0).div(cs_std, axis=0)


STRATEGY_MAP = {
    "momentum": build_momentum_signal,
    "mean_reversion": build_mean_reversion_signal,
    "statistical": build_statistical_signal,
    "combined": build_combined_signal,
}


# ------------------------------------------------------------------
# Reporting
# ------------------------------------------------------------------


def print_wf_summary(results: list) -> None:
    """Print a summary table for walk-forward results."""
    try:
        from tabulate import tabulate
    except ImportError:
        tabulate = None  # type: ignore[assignment]

    rows = []
    for r in results:
        m = compute_metrics(r.returns)
        fold = r.metadata.get("fold", "?")
        ts = r.metadata.get("test_start", "")
        te = r.metadata.get("test_end", "")
        rows.append(
            [
                fold,
                ts,
                te,
                f"{m['total_return']:.2%}",
                f"{m['sharpe_ratio']:.2f}",
                f"{m['max_drawdown']:.2%}",
            ]
        )

    headers = ["Fold", "Test Start", "Test End", "Total Ret", "Sharpe", "Max DD"]
    print("\n" + "=" * 65)
    print("Walk-Forward Validation Summary".center(65))
    print("=" * 65)
    if tabulate:
        print(tabulate(rows, headers=headers, tablefmt="plain"))
    else:
        print(f"  {'  '.join(headers)}")
        for r in rows:
            print(f"  {'  '.join(str(x) for x in r)}")
    print("=" * 65)

    # Aggregate stats
    all_rets = pd.concat([r.returns for r in results])
    print("\nAggregated across all folds:")
    print_tearsheet(all_rets, title="Walk-Forward Aggregate")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RenTech Quantitative Model — Backtest Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"],
        metavar="TICKER",
        help="Space-separated list of tickers (default: 7 mega-cap tech stocks)",
    )
    parser.add_argument("--start", default="2019-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2023-12-31", help="End date YYYY-MM-DD")
    parser.add_argument(
        "--strategy",
        choices=list(STRATEGY_MAP.keys()),
        default="momentum",
        help="Signal generation strategy (default: momentum)",
    )
    parser.add_argument(
        "--rebalance",
        default="W",
        choices=["D", "W", "M", "Q"],
        help="Rebalancing frequency: D=daily, W=weekly, M=monthly, Q=quarterly (default: W)",
    )
    parser.add_argument(
        "--long-only",
        action="store_true",
        help="Restrict to long-only positions",
    )
    parser.add_argument(
        "--commission",
        type=float,
        default=0.001,
        help="One-way commission as fraction of notional (default: 0.001 = 10 bps)",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0005,
        help="One-way slippage as fraction of notional (default: 0.0005 = 5 bps)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=1_000_000.0,
        help="Initial capital (default: 1,000,000)",
    )
    parser.add_argument(
        "--benchmark",
        default="SPY",
        help="Benchmark ticker for relative metrics (default: SPY). Use 'none' to skip.",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=0.15,
        dest="max_weight",
        help="Max weight per asset (default: 0.15 = 15%%)",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run walk-forward validation instead of full-period backtest",
    )
    parser.add_argument(
        "--train-window",
        type=int,
        default=252,
        dest="train_window",
        help="Walk-forward training window in bars (default: 252)",
    )
    parser.add_argument(
        "--test-window",
        type=int,
        default=63,
        dest="test_window",
        help="Walk-forward test window in bars (default: 63)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show equity curve plot after backtest",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 1. Fetch data
    logger.info("Fetching price data: %s", args.tickers)
    fetcher = DataFetcher(
        tickers=args.tickers,
        start=args.start,
        end=args.end,
    )
    prices = fetcher.fetch(progress=False)
    logger.info("Loaded %d tickers × %d bars", prices.shape[1], prices.shape[0])

    # 2. Fetch benchmark
    bench_returns = None
    if args.benchmark.lower() != "none":
        try:
            bench_prices = fetch_prices(args.benchmark, start=args.start, end=args.end)
            bench_returns = np.log(bench_prices / bench_prices.shift(1)).iloc[:, 0].dropna()
            bench_returns.name = args.benchmark
        except Exception as e:
            logger.warning("Could not fetch benchmark %s: %s", args.benchmark, e)

    # 3. Build signal
    signal_fn = STRATEGY_MAP[args.strategy]
    signal_df = signal_fn(fetcher)

    # 4. Create strategy callable
    strategy = BacktestEngine.make_signal_strategy(
        signal_df=signal_df,
        method="rank",
        long_only=args.long_only,
        max_weight=args.max_weight,
    )

    # 5. Run backtest
    engine = BacktestEngine(
        prices=prices,
        returns=fetcher.returns,
        initial_capital=args.capital,
        commission=args.commission,
        slippage=args.slippage,
    )

    if args.walk_forward:
        logger.info("Running walk-forward validation...")
        wf_results = engine.walk_forward(
            strategy=strategy,
            train_window=args.train_window,
            test_window=args.test_window,
            benchmark=bench_returns,
        )
        print_wf_summary(wf_results)
    else:
        logger.info("Running full-period backtest...")
        result = engine.run(
            strategy=strategy,
            benchmark=bench_returns,
            rebalance_freq=args.rebalance,
        )

        # 6. Print tear sheet
        title = (
            f"{args.strategy.replace('_', ' ').title()} Strategy "
            f"({args.start} → {args.end})"
        )
        print_tearsheet(result.returns, benchmark=bench_returns, title=title)

        print(f"\n  Total trades executed: {len(result.trades):,}")
        print(f"  Tickers: {', '.join(args.tickers)}")

        # 7. Optional plot
        if args.plot:
            try:
                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

                result.portfolio_value.plot(ax=axes[0], label="Strategy", color="steelblue")
                if bench_returns is not None:
                    bench_cum = np.exp(bench_returns.cumsum())
                    bench_cum = bench_cum / bench_cum.iloc[0]
                    bench_cum.plot(ax=axes[0], label=args.benchmark, color="orange", alpha=0.7)
                axes[0].set_title(title)
                axes[0].set_ylabel("Portfolio Value (normalised)")
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)

                from rentech.utils.metrics import drawdown_series
                dd = drawdown_series(result.portfolio_value)
                dd.plot(ax=axes[1], color="crimson", alpha=0.8)
                axes[1].fill_between(dd.index, dd.values, 0, alpha=0.3, color="crimson")
                axes[1].set_ylabel("Drawdown")
                axes[1].set_xlabel("Date")
                axes[1].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.show()
            except ImportError:
                logger.warning("matplotlib not available — skipping plot")


if __name__ == "__main__":
    main()
