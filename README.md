# 🏦 RenTech Model

A **Renaissance Technologies–inspired quantitative trading framework** built in Python.
Systematic, signal-driven, and designed for serious research.

> *"We're not interested in data where we know the answer before we start." — Jim Simons*

---

## Architecture

```
rentech-model/
│
├── rentech/                      # Core library
│   ├── data/
│   │   └── fetcher.py            # OHLCV data via yfinance, cleaning, normalisation
│   │
│   ├── signals/
│   │   ├── momentum.py           # XS momentum, TSMOM, ROC, MA crossover
│   │   ├── mean_reversion.py     # Z-score, Bollinger Bands, pairs cointegration
│   │   └── statistical.py        # HMM regimes, PCA factors, autocorrelation, Hurst
│   │
│   ├── portfolio/
│   │   └── optimizer.py          # Mean-variance (MVO), risk parity, signal blending
│   │
│   ├── backtest/
│   │   └── engine.py             # Event-driven loop, tx costs, walk-forward validation
│   │
│   └── utils/
│       └── metrics.py            # Sharpe, Sortino, drawdown, alpha/beta, tear sheet
│
├── scripts/
│   └── run_backtest.py           # CLI entry point (argparse)
│
├── notebooks/
│   └── rentech_demo.ipynb        # End-to-end demo notebook
│
└── tests/                        # Unit + integration tests
```

### Signal → Portfolio → Execution Flow

```
  Market Data (yfinance)
        │
        ▼
  ┌─────────────┐    ┌──────────────────┐    ┌──────────────┐
  │ DataFetcher │───▶│ Signal Generator │───▶│  Optimizer   │
  │  OHLCV +    │    │ • Momentum       │    │ • Max Sharpe │
  │  Returns    │    │ • Mean Reversion │    │ • Risk Parity│
  └─────────────┘    │ • Statistical    │    │ • Signal Wts │
                     └──────────────────┘    └──────┬───────┘
                                                    │
                                                    ▼
                                          ┌──────────────────┐
                                          │ BacktestEngine   │
                                          │ • Event loop     │
                                          │ • Tx costs       │
                                          │ • Walk-forward   │
                                          └────────┬─────────┘
                                                   │
                                                   ▼
                                          ┌──────────────────┐
                                          │  Performance     │
                                          │  Analytics       │
                                          │  Tear Sheet      │
                                          └──────────────────┘
```

---

## Features

### 📊 Data Layer
- Multi-ticker OHLCV fetching via `yfinance`
- Automatic data cleaning, forward-fill, and normalisation
- Rolling z-score normalisation and log-return computation

### 📈 Signal Generation

| Signal | Module | Description |
|--------|--------|-------------|
| Cross-Sectional Momentum | `signals/momentum.py` | Rank-based 12-1 momentum |
| Time-Series Momentum | `signals/momentum.py` | Vol-scaled TSMOM (Moskowitz 2012) |
| Rate of Change | `signals/momentum.py` | ROC with rolling z-score |
| MA Crossover | `signals/momentum.py` | Fast/slow moving average signal |
| Z-Score Mean Reversion | `signals/mean_reversion.py` | Rolling z-score on log prices |
| Bollinger Bands | `signals/mean_reversion.py` | %B indicator |
| Pairs Spread | `signals/mean_reversion.py` | OLS-hedged cointegration spread |
| HMM Regimes | `signals/statistical.py` | Bull/bear detection via Gaussian HMM |
| PCA Factors | `signals/statistical.py` | Idiosyncratic residual mean reversion |
| Autocorrelation | `signals/statistical.py` | Direction prediction from return persistence |
| Hurst Exponent | `signals/statistical.py` | Mean-reversion vs trending regime classifier |

### ⚖️ Portfolio Construction
- **Mean-Variance Optimization** (max Sharpe, min variance, target return/vol)
- **Ledoit-Wolf covariance shrinkage** for stability
- **Risk Parity** (equal risk contribution, iterative solver)
- **Inverse volatility** weighting as fallback
- **Signal blending** with configurable weights

### 🔄 Backtesting Engine
- **Event-driven** daily loop
- **Realistic transaction costs**: commission + slippage per trade
- **Long/short** capable
- **Walk-forward validation** with configurable train/test windows
- **Configurable rebalancing** frequency (daily → monthly)

### 📉 Performance Analytics
- Sharpe ratio, Sortino ratio
- Max drawdown, Calmar ratio
- Alpha/Beta vs benchmark
- Information ratio, VaR / CVaR
- Win rate, profit factor
- Full formatted tear sheet

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/rentech-model.git
cd rentech-model

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or install as a package
pip install -e .
```

### Requirements
- Python 3.10+
- See `requirements.txt` for full dependency list

---

## Quick Start

### CLI

```bash
# Momentum strategy — tech stocks, 2020–2023
python scripts/run_backtest.py \
    --tickers AAPL MSFT GOOGL AMZN NVDA \
    --start 2020-01-01 --end 2023-12-31 \
    --strategy momentum

# Mean-reversion, monthly rebalancing, with equity curve plot
python scripts/run_backtest.py \
    --tickers SPY TLT GLD IEF LQD \
    --start 2018-01-01 --end 2023-12-31 \
    --strategy mean_reversion \
    --rebalance M --plot

# Combined strategy, long-only, walk-forward validation
python scripts/run_backtest.py \
    --tickers AAPL MSFT TSLA AMZN GOOGL META NVDA \
    --start 2016-01-01 --end 2023-12-31 \
    --strategy combined --long-only --walk-forward
```

### Python API

```python
from rentech.data.fetcher import DataFetcher
from rentech.signals.momentum import MomentumSignals
from rentech.portfolio.optimizer import PortfolioOptimizer
from rentech.backtest.engine import BacktestEngine
from rentech.utils.metrics import print_tearsheet

# 1. Fetch data
fetcher = DataFetcher(
    tickers=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
    start="2020-01-01",
    end="2023-12-31",
)
prices = fetcher.fetch()

# 2. Generate signals
sig = MomentumSignals(prices, fetcher.returns)
signal_df = sig.combined_signal()

# 3. Build strategy
strategy = BacktestEngine.make_signal_strategy(signal_df, method="rank", long_only=False)

# 4. Run backtest
engine = BacktestEngine(prices=prices, returns=fetcher.returns)
result = engine.run(strategy=strategy, rebalance_freq="W")

# 5. Analyse
print_tearsheet(result.returns)
```

### Expected Output

```
=======================================================
  Momentum Strategy (2020-01-01 → 2023-12-31)
=======================================================
──── Returns ────
Total Return                            42.18%
Annualised Return                       11.03%
Annualised Volatility                   15.72%

──── Risk-Adjusted ────
Sharpe Ratio                             0.824
Sortino Ratio                            1.143
Calmar Ratio                             0.612

──── Drawdown ────
Max Drawdown                           -18.04%

──── Trade Stats ────
Win Rate                                53.21%
Profit Factor                            1.341
=======================================================
```

---

## Notebook Demo

```bash
pip install jupyter
jupyter notebook notebooks/rentech_demo.ipynb
```

The notebook walks through:
1. Data fetching and EDA
2. Signal generation and visualization
3. Portfolio optimization
4. Backtesting with performance metrics
5. Walk-forward validation results

---

## Testing

```bash
pip install pytest
pytest tests/ -v
```

---

## Disclaimer

This project is for **educational and research purposes only**.
Nothing here constitutes investment advice.
Past performance does not guarantee future results.
Renaissance Technologies does not endorse this project.

---

## License

MIT License — see [LICENSE](LICENSE).
