"""
EMBE — Main Entry Point
========================
End-to-end script:
    1. (Optional) Download data via data_utils
    2. Load pre-trained meta-model from models/
    3. Run the event-driven backtest
    4. Print metrics and display tear sheet

Usage:
    python main.py
    python main.py --symbol AAPL --capital 50000 --no-meta
"""

import os
import json
import queue
import argparse
import datetime
import joblib

from embe.data import HistoricCSVDataHandler
from embe.data_utils import download_universe
from embe.config import cfg
from embe.strategy import (
    EMACrossoverStrategy,
    BollingerBandMeanReversion,
    MetaLabelingStrategy,
)
from embe.portfolio import NaivePortfolio
from embe.execution import SimulatedExecutionHandler
from embe.backtest import Backtest


# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')


def run_backtest(
    symbol: str = 'SPY',
    initial_capital: float = 100_000.0,
    strategy_type: str = 'ema',
    use_meta_model: bool = True,
    meta_threshold: float = 0.6,
    commission_type: str = 'per_share',
    commission_value: float = 0.005,
    save_plot: str = None,
    interactive: bool = False,
):
    """
    Configure and run a full backtest.

    Parameters
    ----------
    symbol : str
        Ticker to trade.
    initial_capital : float
        Starting cash.
    strategy_type : str
        'ema' for EMA Crossover, 'bollinger' for Bollinger Bands.
    use_meta_model : bool
        If True, wrap primary strategy with MetaLabelingStrategy.
    meta_threshold : float
        Meta-model probability threshold.
    commission_type : str
        'per_share' or 'percentage'.
    commission_value : float
        Commission rate.
    save_plot : str
        Path to save tear sheet plot (None = show).
    interactive : bool
        If True, show Plotly interactive chart.
    """
    # ── Validate data exists ───────────────────────────────
    csv_path = os.path.join(DATA_DIR, f"{symbol}.csv")
    if not os.path.exists(csv_path):
        print(f"\nNo data for {symbol}. Downloading...")
        download_universe(tickers=[symbol], data_dir=DATA_DIR)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Failed to download data for {symbol}")

    # ── Shared event queue ─────────────────────────────────
    events = queue.Queue()

    # ── Data Handler ───────────────────────────────────────
    bars = HistoricCSVDataHandler(events, DATA_DIR, [symbol])

    # ── Primary Strategy ───────────────────────────────────
    if strategy_type == 'bollinger':
        primary = BollingerBandMeanReversion(
            bars, events, symbol,
        )
        print(f"  Strategy: Bollinger Band Mean Reversion")
    else:
        primary = EMACrossoverStrategy(
            bars, events, symbol,
        )
        print(f"  Strategy: EMA Crossover ({cfg.EMA_FAST}/{cfg.EMA_SLOW})")

    # ── Meta-Labeling Wrapper ──────────────────────────────
    if use_meta_model:
        # Look for per-symbol model first, then generic fallback
        symbol_model = os.path.join(MODEL_DIR, f'meta_model_{symbol}.joblib')
        generic_model = os.path.join(MODEL_DIR, 'meta_model.joblib')
        model_path = symbol_model if os.path.exists(symbol_model) else generic_model

        if os.path.exists(model_path):
            loaded = joblib.load(model_path)
            # Handle new dict format {'model': ..., 'scaler': ...}
            # and old bare-model format for backwards compatibility
            if isinstance(loaded, dict):
                meta_model = loaded['model']
                scaler = loaded.get('scaler')
            else:
                meta_model = loaded
                scaler = None

            strategy = MetaLabelingStrategy(
                bars, events, primary, meta_model,
                symbol=symbol, threshold=meta_threshold,
                scaler=scaler,
            )
            print(f"  Meta-Model: Loaded from {model_path} "
                  f"(threshold={meta_threshold})")
        else:
            print(f"  Meta-Model: Not found for '{symbol}' — "
                  f"running without meta-labeling")
            print(f"  Hint: Run 'python trainer.py --symbol {symbol}' first")
            strategy = primary
    else:
        strategy = primary
        print(f"  Meta-Model: Disabled")

    # ── Portfolio ──────────────────────────────────────────
    portfolio = NaivePortfolio(
        bars, events,
        start_date=bars.symbol_data[symbol].index[0],
        initial_capital=initial_capital,
    )
    print(f"  Capital: ${initial_capital:,.2f}")

    # ── Execution Handler ──────────────────────────────────
    execution = SimulatedExecutionHandler(
        bars, events,
        commission_type=commission_type,
        commission_value=commission_value,
    )
    print(f"  Commission: {commission_type} @ {commission_value}")

    # ── Run Backtest ───────────────────────────────────────
    backtest = Backtest(bars, strategy, portfolio, execution, events)
    backtest.run(verbose=True)

    # ── Create per-run output folder ──────────────────────
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"{symbol}_{strategy_type}_{timestamp}"
    output_dir = os.path.join(PROJECT_ROOT, 'output', run_name)
    os.makedirs(output_dir, exist_ok=True)

    # ── Save run config (for reproducibility) ─────────────
    data_df = bars.symbol_data[symbol]
    run_config = {
        'symbol': symbol,
        'strategy': strategy_type,
        'data_file': os.path.relpath(csv_path, PROJECT_ROOT),
        'data_rows': len(data_df),
        'date_range': [
            str(data_df.index[0].date()),
            str(data_df.index[-1].date()),
        ],
        'initial_capital': initial_capital,
        'use_meta_model': use_meta_model,
        'meta_threshold': meta_threshold,
        'commission_type': commission_type,
        'commission_value': commission_value,
        'timestamp': timestamp,
    }
    config_path = os.path.join(output_dir, 'run_config.json')
    with open(config_path, 'w') as f:
        json.dump(run_config, f, indent=2)

    # ── Generate tear sheet & save artifacts ───────────────
    tearsheet_path = os.path.join(output_dir, 'tearsheet.png')
    tearsheet = backtest.generate_tearsheet(
        save_path=tearsheet_path,
        interactive=interactive,
    )

    # Save metrics
    metrics = tearsheet.calculate_metrics()
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Save equity curve
    equity = portfolio.get_equity_curve()
    equity_path = os.path.join(output_dir, 'equity_curve.csv')
    equity.to_csv(equity_path)

    print(f"\n  📁 Run saved → {os.path.relpath(output_dir, PROJECT_ROOT)}/")
    print(f"     ├── run_config.json")
    print(f"     ├── metrics.json")
    print(f"     ├── tearsheet.png")
    print(f"     └── equity_curve.csv")


def main():
    parser = argparse.ArgumentParser(
        description='EMBE Backtesting Engine — Run a backtest'
    )
    parser.add_argument('--symbol', type=str, default='SPY',
                        help='Ticker symbol (default: SPY)')
    parser.add_argument('--capital', type=float, default=100_000.0,
                        help='Initial capital (default: 100000)')
    parser.add_argument('--strategy', type=str, default='ema',
                        choices=['ema', 'bollinger'],
                        help='Primary strategy (default: ema)')
    parser.add_argument('--no-meta', action='store_true',
                        help='Disable meta-labeling')
    parser.add_argument('--threshold', type=float, default=cfg.META_THRESHOLD,
                        help=f'Meta-model threshold (default: {cfg.META_THRESHOLD})')
    parser.add_argument('--save-plot', type=str, default=None,
                        help='Save tear sheet to file')
    parser.add_argument('--interactive', action='store_true',
                        help='Show Plotly interactive chart')

    args = parser.parse_args()

    run_backtest(
        symbol=args.symbol,
        initial_capital=args.capital,
        strategy_type=args.strategy,
        use_meta_model=not args.no_meta,
        meta_threshold=args.threshold,
        save_plot=args.save_plot,
        interactive=args.interactive,
    )


if __name__ == '__main__':
    main()
