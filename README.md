# EMBE — Event-Driven Meta-Labeling Backtesting Engine

A production-quality, event-driven backtesting framework for Equities/FX with Triple-Barrier labeling, ML-based meta-labeling, and realistic market friction modeling.

## Architecture

```
MarketEvent → Strategy → SignalEvent → Portfolio → OrderEvent → Execution → FillEvent → Portfolio (state update)
```

**Key Design Principles:**
- **Event-Driven**: Synchronous `queue.Queue` processes events bar-by-bar
- **No Look-Ahead Bias**: Portfolio state mutates **only** via `FillEvent`
- **Train-Test Consistency**: Shared `features.py` module used by both `trainer.py` and backtest strategies
- **Unfinished Barrier Handling**: Trades at end of dataset without resolution are dropped, not mislabeled

## Why Meta-Labeling?

**The Problem:** Technical strategies (like EMA Crossovers) often suffer from high False Positive rates in sideways markets.

**The Sentinel Solution:** We use Meta-Labeling to train a secondary "pass/fail" filter. This allows the model to learn the specific market regimes (volatility, volume, RSI) where the primary signal is most likely to succeed.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Market Data

```bash
python -m embe.data_utils
```

Downloads SPY, QQQ, AAPL, MSFT to `data/`. Skips fresh files.

### 3. Train the Meta-Model

```bash
python trainer.py                         # Default: SPY
python trainer.py --symbol AAPL --pt 2.0  # Custom
```

Saves `meta_model_SPY.joblib` (or `meta_model_AAPL.joblib`, etc.) to `models/`.

### 4. Run a Backtest

```bash
python main.py                                    # EMA + Meta-Label on SPY
python main.py --symbol AAPL --strategy bollinger  # Bollinger Bands on AAPL
python main.py --no-meta                           # Without meta-labeling
```

### 5. Interpret Results

Upon completion, the engine generates a `metrics.json` and a tear sheet in `output/`.
A high Win Rate (e.g., >55%) with a low trade count indicates the Meta-Labeling
filter is functioning as a strict quality gate.

## Project Structure

```
├── embe/
│   ├── config.py        # CENTRAL CONTROL PANEL (all tunable params)
│   ├── events.py        # Event classes (Market, Signal, Order, Fill)
│   ├── data.py          # DataHandler ABC + CSV reader
│   ├── data_utils.py    # yfinance downloader
│   ├── features.py      # SHARED feature engineering (single source of truth)
│   ├── labeling.py      # Triple-Barrier Method
│   ├── strategy.py      # EMA Crossover / Bollinger Bands / Meta-Labeling
│   ├── portfolio.py     # NaivePortfolio (state via FillEvent only)
│   ├── execution.py     # Slippage (√ Law) + Commission
│   ├── performance.py   # Sharpe, Sortino, Max DD, Tear Sheet
│   └── backtest.py      # Event loop orchestrator
├── trainer.py           # Research pipeline → meta_model.joblib
├── main.py              # Entry point
├── data/                # OHLCV CSVs
├── models/              # Trained models
├── output/              # Per-run artifacts (metrics, tearsheets, equity curves)
└── tests/
```

## Mathematical Specifications

| Concept | Formula |
|---------|---------|
| Volatility | 20-period rolling σ of log returns |
| Profit Target | `Price × (1 + σ × multiplier)` |
| Stop Loss | `Price × (1 − σ × multiplier)` |
| Slippage | `σ_daily × √(OrderSize / DailyVolume)` |
| Sharpe | `(mean(R − Rf) / std(R)) × √252` |
| Sortino | `(mean(R − Rf) / σ_downside) × √252` |

## Strategies

| Strategy | Description |
|----------|-------------|
| `EMACrossoverStrategy` | LONG on bullish crossover, EXIT on bearish |
| `BollingerBandMeanReversion` | LONG at lower band, EXIT at SMA |
| `MetaLabelingStrategy` | Wraps any primary strategy with ML probability filter |

## Running Tests

```bash
python -m pytest tests/ -v
```

## Future Roadmap

- [ ] **Regime-Switching**: Integrate Hidden Markov Models (HMM) for automated market regime detection.
- [ ] **Multi-Ticker Backtesting**: Support for simultaneous portfolio backtesting across a liquid universe of 50+ tickers.
- [ ] **Optimization**: Bayesian Optimization for hyper-parameter tuning of the Triple-Barrier widths.
