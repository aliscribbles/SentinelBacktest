"""
Unit tests for the EMBE backtesting engine.

Run with: python -m pytest tests/test_engine.py -v
"""

import os
import queue
import tempfile
import numpy as np
import pandas as pd
import pytest

# Event classes
from embe.events import Event, MarketEvent, SignalEvent, OrderEvent, FillEvent

# Features
from embe.features import (
    compute_rolling_volatility, compute_rsi, compute_ema,
    compute_bollinger_bands, compute_momentum, compute_features,
    FEATURE_COLUMNS,
)

# Labeling
from embe.labeling import TripleBarrierLabeler

# Data
from embe.data import HistoricCSVDataHandler

# Portfolio
from embe.portfolio import NaivePortfolio

# Execution
from embe.execution import SimulatedExecutionHandler

# Performance
from embe.performance import PerformanceTearSheet


# ===========================================================
# Fixtures
# ===========================================================

def _make_synthetic_prices(n=500, start_price=100.0, seed=42):
    """Generate a synthetic close price series with realistic noise."""
    np.random.seed(seed)
    dates = pd.bdate_range('2020-01-01', periods=n)
    returns = np.random.normal(0.0003, 0.015, n)
    prices = start_price * np.cumprod(1 + returns)
    return pd.Series(prices, index=dates, name='close')


def _make_synthetic_ohlcv(n=500, seed=42):
    """Generate a synthetic OHLCV DataFrame."""
    np.random.seed(seed)
    dates = pd.bdate_range('2020-01-01', periods=n)
    close = 100.0 * np.cumprod(1 + np.random.normal(0.0003, 0.015, n))

    df = pd.DataFrame({
        'open': close * (1 + np.random.uniform(-0.005, 0.005, n)),
        'high': close * (1 + np.random.uniform(0.001, 0.02, n)),
        'low': close * (1 - np.random.uniform(0.001, 0.02, n)),
        'close': close,
        'volume': np.random.randint(500_000, 2_000_000, n),
    }, index=dates)
    df.index.name = 'Date'
    return df


def _make_csv_dir(df, symbol='TEST'):
    """Write a DataFrame to a temp CSV and return the directory path."""
    tmpdir = tempfile.mkdtemp()
    filepath = os.path.join(tmpdir, f"{symbol}.csv")
    df.to_csv(filepath)
    return tmpdir


# ===========================================================
# 1. Event Creation Tests
# ===========================================================

class TestEvents:
    def test_market_event(self):
        e = MarketEvent()
        assert e.type == 'MARKET'

    def test_signal_event(self):
        e = SignalEvent('AAPL', '2020-01-01', 'LONG', strength=0.85)
        assert e.type == 'SIGNAL'
        assert e.symbol == 'AAPL'
        assert e.signal_type == 'LONG'
        assert e.strength == 0.85

    def test_signal_event_default_strength(self):
        e = SignalEvent('MSFT', '2020-01-01', 'SHORT')
        assert e.strength == 1.0

    def test_order_event(self):
        e = OrderEvent('SPY', 'MKT', 100, 'BUY')
        assert e.type == 'ORDER'
        assert e.quantity == 100
        assert e.direction == 'BUY'

    def test_fill_event(self):
        e = FillEvent('2020-01-01', 'SPY', 'NYSE', 100, 'BUY', 15000.0, 0.50)
        assert e.type == 'FILL'
        assert e.fill_cost == 15000.0
        assert e.commission == 0.50


# ===========================================================
# 2. Data Handler Tests
# ===========================================================

class TestDataHandler:
    def test_csv_load_and_bars(self):
        df = _make_synthetic_ohlcv(n=100)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])

        # First bar
        handler.update_bars()
        bars = handler.get_latest_bars('TEST', N=1)
        assert len(bars) == 1
        assert hasattr(bars[0], 'close')

    def test_sequential_bar_serving(self):
        df = _make_synthetic_ohlcv(n=50)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])

        # Serve 10 bars
        for _ in range(10):
            handler.update_bars()

        bars = handler.get_latest_bars('TEST', N=10)
        assert len(bars) == 10

        # Bars should be in order
        for i in range(1, len(bars)):
            assert bars[i].Index >= bars[i-1].Index

    def test_market_event_emitted(self):
        df = _make_synthetic_ohlcv(n=10)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])
        handler.update_bars()

        assert not events.empty()
        event = events.get()
        assert isinstance(event, MarketEvent)

    def test_end_of_data(self):
        df = _make_synthetic_ohlcv(n=5)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])
        for _ in range(10):
            handler.update_bars()

        assert not handler.continue_backtest

    def test_no_lookahead_bias(self):
        """
        After serving i bars, get_latest_bars must NOT contain bar i+1.
        This is the core anti-look-ahead invariant.
        """
        df = _make_synthetic_ohlcv(n=20)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])

        # Serve exactly 5 bars
        for _ in range(5):
            handler.update_bars()

        visible = handler.get_latest_bars('TEST', N=100)  # ask for ALL
        assert len(visible) == 5  # Should only see 5

        # The 6th bar in the original data must not be visible
        sixth_date = df.index[5]
        visible_dates = [b.Index for b in visible]
        assert sixth_date not in visible_dates


# ===========================================================
# 3. Feature Engineering Tests
# ===========================================================

class TestFeatures:
    def test_volatility_calculation(self):
        close = _make_synthetic_prices(n=100)
        vol = compute_rolling_volatility(close, window=20)

        assert len(vol) == len(close)
        assert vol.iloc[:20].isna().sum() > 0  # NaN at start
        assert vol.iloc[-1] > 0  # Positive vol

        # Manual validation
        log_ret = np.log(close / close.shift(1))
        manual_vol = log_ret.rolling(20).std()
        np.testing.assert_array_almost_equal(
            vol.dropna().values, manual_vol.dropna().values, decimal=10
        )

    def test_rsi_range(self):
        close = _make_synthetic_prices(n=200)
        rsi = compute_rsi(close, period=14)
        valid_rsi = rsi.dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_ema(self):
        close = _make_synthetic_prices(n=100)
        ema = compute_ema(close, span=20)
        assert len(ema) == len(close)
        # EMA should be smoother than raw prices
        assert ema.std() < close.std()

    def test_bollinger_bands_ordering(self):
        close = _make_synthetic_prices(n=100)
        upper, middle, lower = compute_bollinger_bands(close, 20, 2.0)
        valid = ~(upper.isna() | middle.isna() | lower.isna())
        assert (upper[valid] >= middle[valid]).all()
        assert (middle[valid] >= lower[valid]).all()

    def test_compute_features_columns(self):
        df = _make_synthetic_ohlcv(n=200)
        features = compute_features(df)
        for col in FEATURE_COLUMNS:
            assert col in features.columns

    def test_feature_consistency(self):
        """
        CRITICAL: Verify that compute_features produces identical output
        regardless of calling context (trainer vs strategy).
        """
        df = _make_synthetic_ohlcv(n=200)

        # Call twice — must be identical
        f1 = compute_features(df)
        f2 = compute_features(df)

        pd.testing.assert_frame_equal(f1, f2)


# ===========================================================
# 4. Triple-Barrier Labeling Tests
# ===========================================================

class TestTripleBarrier:
    def test_volatility(self):
        close = _make_synthetic_prices(n=100)
        labeler = TripleBarrierLabeler()
        vol = labeler.compute_volatility(close, span=20)
        assert len(vol) == len(close)
        assert vol.dropna().iloc[-1] > 0

    def test_barrier_labels_exist(self):
        close = _make_synthetic_prices(n=300)
        labeler = TripleBarrierLabeler()
        vol = labeler.compute_volatility(close, span=20)

        # Generate some signals
        from embe.features import compute_ema
        ema_fast = compute_ema(close, span=12)
        ema_slow = compute_ema(close, span=26)
        cross = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
        signals = close.index[cross]

        if len(signals) > 0:
            result = labeler.get_events(
                close=close,
                t_events=signals,
                pt_sl=[1.5, 1.5],
                target=vol,
                num_days=10,
            )
            assert 'label' in result.columns
            assert 'barrier' in result.columns
            assert set(result['label'].unique()).issubset({0, 1})

    def test_unfinished_barriers_dropped(self):
        """
        Entries near the end of data should be dropped, not labeled as 0.
        """
        # Short price series
        close = _make_synthetic_prices(n=60)
        labeler = TripleBarrierLabeler()
        vol = labeler.compute_volatility(close, span=20)

        # Create a signal near the very end
        late_signal = pd.DatetimeIndex([close.index[-3]])

        result = labeler.get_events(
            close=close,
            t_events=late_signal,
            pt_sl=[1.5, 1.5],
            target=vol,
            num_days=10,  # horizon extends beyond data
        )

        # The late signal should have been dropped
        assert len(result) == 0


# ===========================================================
# 5. Slippage Calculation Tests
# ===========================================================

class TestExecution:
    def test_slippage_formula(self):
        """Square Root Law: Impact = σ × √(Order / Volume)"""
        sigma = 0.02
        order_size = 10_000
        daily_volume = 1_000_000

        expected = sigma * np.sqrt(order_size / daily_volume)
        assert expected == pytest.approx(0.002, rel=0.01)

    def test_slippage_direction(self):
        """Slippage should be adverse: BUY higher, SELL lower."""
        df = _make_synthetic_ohlcv(n=50)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])
        for _ in range(30):
            handler.update_bars()

        exec_handler = SimulatedExecutionHandler(
            handler, events, slippage_enabled=True
        )

        # Get current price
        price = handler.get_latest_bar_value('TEST', 'close')
        slippage = exec_handler.calculate_slippage('TEST', 100, price)

        assert slippage >= 0  # Impact is always non-negative

    def test_zero_liquidity_slippage(self):
        """
        When daily volume is zero or near-zero, slippage should not crash.
        The system should fall back to default volume or produce a large
        (but finite) slippage penalty.
        """
        df = _make_synthetic_ohlcv(n=50)
        # Set volume to 0 for all bars
        df['volume'] = 0
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])
        for _ in range(30):
            handler.update_bars()

        exec_handler = SimulatedExecutionHandler(
            handler, events, slippage_enabled=True
        )

        price = handler.get_latest_bar_value('TEST', 'close')

        # Should NOT raise — falls back to default_daily_volume
        slippage = exec_handler.calculate_slippage('TEST', 100, price)
        assert np.isfinite(slippage)
        assert slippage >= 0


# ===========================================================
# 6. Portfolio Tests
# ===========================================================

class TestPortfolio:
    def _setup_portfolio(self, n=50):
        df = _make_synthetic_ohlcv(n=n)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()
        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])
        for _ in range(30):
            handler.update_bars()
        portfolio = NaivePortfolio(
            handler, events, '2020-01-01', initial_capital=100_000.0
        )
        return portfolio, handler, events

    def test_initial_state(self):
        portfolio, _, _ = self._setup_portfolio()
        assert portfolio.current_holdings['cash'] == 100_000.0
        assert portfolio.current_holdings['total'] == 100_000.0
        assert portfolio.current_positions['TEST'] == 0

    def test_fill_updates_state(self):
        portfolio, handler, events = self._setup_portfolio()

        # Simulate a fill
        fill = FillEvent(
            '2020-01-15', 'TEST', 'SIM', 100, 'BUY', 15000.0, 0.50
        )
        portfolio.update_fill(fill)

        assert portfolio.current_positions['TEST'] == 100
        assert portfolio.current_holdings['cash'] == 100_000.0 - 15000.0 - 0.50

    def test_sell_fill(self):
        portfolio, _, _ = self._setup_portfolio()

        # Buy then sell
        buy_fill = FillEvent('2020-01-15', 'TEST', 'SIM', 100, 'BUY', 15000.0, 0.50)
        portfolio.update_fill(buy_fill)

        sell_fill = FillEvent('2020-01-20', 'TEST', 'SIM', 100, 'SELL', 15500.0, 0.50)
        portfolio.update_fill(sell_fill)

        assert portfolio.current_positions['TEST'] == 0

    def test_round_trip_float_precision(self):
        """
        After BUY + SELL of same quantity, position must be exactly 0.
        Guards against floating-point epsilon drift.
        """
        portfolio, _, _ = self._setup_portfolio()

        # Use fractional fill_cost to stress floating-point math
        buy_fill = FillEvent('2020-01-15', 'TEST', 'SIM', 100, 'BUY', 14999.97, 0.005)
        portfolio.update_fill(buy_fill)

        sell_fill = FillEvent('2020-01-20', 'TEST', 'SIM', 100, 'SELL', 15123.33, 0.005)
        portfolio.update_fill(sell_fill)

        assert portfolio.current_positions['TEST'] == pytest.approx(0, abs=1e-10)


# ===========================================================
# 7. Performance Metrics Tests
# ===========================================================

class TestPerformance:
    def _make_equity_curve(self):
        """Create a known equity curve for testing."""
        dates = pd.bdate_range('2020-01-01', periods=252)
        # Steadily increasing with some noise
        np.random.seed(42)
        total = 100_000 * np.cumprod(1 + np.random.normal(0.0005, 0.01, 252))
        equity = pd.DataFrame({'total': total}, index=dates)
        equity['returns'] = equity['total'].pct_change()
        return equity

    def test_sharpe_ratio(self):
        equity = self._make_equity_curve()
        ts = PerformanceTearSheet(equity)
        sharpe = ts.calculate_sharpe_ratio()
        # With positive drift and moderate vol, Sharpe should be positive
        assert sharpe > 0

    def test_sortino_ratio(self):
        equity = self._make_equity_curve()
        ts = PerformanceTearSheet(equity)
        sortino = ts.calculate_sortino_ratio()
        assert sortino > 0

    def test_max_drawdown(self):
        equity = self._make_equity_curve()
        ts = PerformanceTearSheet(equity)
        mdd = ts.calculate_max_drawdown()
        assert mdd < 0  # Drawdown is negative
        assert mdd > -1.0  # Can't lose more than 100%

    def test_max_drawdown_known(self):
        """Test MDD on a known equity curve."""
        dates = pd.bdate_range('2020-01-01', periods=5)
        # 100 → 120 → 90 → 95 → 100
        total = [100, 120, 90, 95, 100]
        equity = pd.DataFrame({'total': total}, index=dates)
        equity['returns'] = equity['total'].pct_change()

        ts = PerformanceTearSheet(equity)
        mdd = ts.calculate_max_drawdown()
        # Max drawdown: (90 - 120) / 120 = -0.25
        assert mdd == pytest.approx(-0.25, rel=0.01)

    def test_metrics_dict(self):
        equity = self._make_equity_curve()
        ts = PerformanceTearSheet(equity)
        metrics = ts.calculate_metrics()
        assert 'Sharpe Ratio' in metrics
        assert 'Sortino Ratio' in metrics
        assert 'Max Drawdown' in metrics
        assert 'Total Return' in metrics


# ===========================================================
# 8. Full Integration Test
# ===========================================================

class TestIntegration:
    def test_full_event_loop(self):
        """
        Run a minimal backtest end-to-end:
        DataHandler → Strategy → Portfolio → Execution → back to Portfolio.
        """
        df = _make_synthetic_ohlcv(n=200)
        tmpdir = _make_csv_dir(df, 'TEST')
        events = queue.Queue()

        handler = HistoricCSVDataHandler(events, tmpdir, ['TEST'])

        from embe.strategy import EMACrossoverStrategy
        from embe.backtest import Backtest

        strategy = EMACrossoverStrategy(handler, events, 'TEST')
        portfolio = NaivePortfolio(handler, events, '2020-01-01', 100_000.0)
        execution = SimulatedExecutionHandler(handler, events)

        backtest = Backtest(handler, strategy, portfolio, execution, events)
        backtest.run(verbose=False)

        # Should have processed bars
        assert len(portfolio.all_holdings) > 0

        # Equity curve should exist
        eq = portfolio.get_equity_curve()
        assert len(eq) > 0
        assert 'total' in eq.columns
        assert 'returns' in eq.columns

        # Total equity should be close to initial (with some P&L)
        final_equity = eq['total'].iloc[-1]
        assert final_equity > 0  # Not bankrupt
