"""
Trading strategies for the EMBE backtesting engine.

Contains:
- Strategy (ABC)
- EMACrossoverStrategy (primary signal via fast/slow EMA)
- BollingerBandMeanReversion (primary signal via Bollinger Bands)
- MetaLabelingStrategy (wraps any primary strategy with an ML filter)

All strategies that use ML features MUST import from features.py
to guarantee train-test consistency.
"""

import queue
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Optional

from embe.events import MarketEvent, SignalEvent
from embe.data import DataHandler
from embe.config import cfg
from embe.features import (
    compute_features, compute_ema, compute_bollinger_bands,
    FEATURE_COLUMNS,
)


class Strategy(ABC):
    """
    Abstract base class for all strategies.

    Subclasses must implement calculate_signals(), which processes
    a MarketEvent and optionally pushes SignalEvents to the queue.
    """

    @abstractmethod
    def calculate_signals(self, event: MarketEvent):
        """Generate trading signals from a new market bar."""
        raise NotImplementedError("Must implement calculate_signals()")


class EMACrossoverStrategy(Strategy):
    """
    EMA Crossover strategy: generates LONG when fast EMA crosses above
    slow EMA, SHORT when it crosses below.

    Parameters
    ----------
    bars : DataHandler
        Market data source.
    events : queue.Queue
        Shared event queue.
    symbol : str
        Ticker to trade.
    fast_period : int
        Fast EMA span (default: 12).
    slow_period : int
        Slow EMA span (default: 26).
    """

    def __init__(self, bars: DataHandler, events: queue.Queue,
                 symbol: str, fast_period: int = None,
                 slow_period: int = None):
        self.bars = bars
        self.events = events
        self.symbol = symbol
        self.fast_period = fast_period if fast_period is not None else cfg.EMA_FAST
        self.slow_period = slow_period if slow_period is not None else cfg.EMA_SLOW
        self.bought = False

    def calculate_signals(self, event: MarketEvent):
        """Check for EMA crossover and emit LONG/SHORT signals."""
        # Need enough bars for the slow EMA
        bars = self.bars.get_latest_bars(self.symbol, N=self.slow_period + 5)
        if len(bars) < self.slow_period + 5:
            return

        # Extract close prices
        closes = pd.Series([b.close for b in bars])

        fast_ema = compute_ema(closes, span=self.fast_period)
        slow_ema = compute_ema(closes, span=self.slow_period)

        dt = self.bars.get_latest_bar_datetime(self.symbol)

        # Crossover detection on the last two bars
        if len(fast_ema) < 2:
            return

        prev_diff = fast_ema.iloc[-2] - slow_ema.iloc[-2]
        curr_diff = fast_ema.iloc[-1] - slow_ema.iloc[-1]

        if prev_diff <= 0 and curr_diff > 0 and not self.bought:
            # Bullish crossover → LONG
            signal = SignalEvent(self.symbol, dt, 'LONG', strength=1.0)
            self.events.put(signal)
            self.bought = True

        elif prev_diff >= 0 and curr_diff < 0 and self.bought:
            # Bearish crossover → EXIT
            signal = SignalEvent(self.symbol, dt, 'EXIT', strength=1.0)
            self.events.put(signal)
            self.bought = False


class BollingerBandMeanReversion(Strategy):
    """
    Mean-reversion strategy using Bollinger Bands.

    - LONG when price touches the lower band (oversold).
    - EXIT when price returns to the middle band (SMA).
    - Can also SHORT at the upper band if enable_short=True.

    Parameters
    ----------
    bars : DataHandler
        Market data source.
    events : queue.Queue
        Shared event queue.
    symbol : str
        Ticker to trade.
    window : int
        BB lookback window (default: 20).
    num_std : float
        Number of std devs for bands (default: 2.0).
    enable_short : bool
        If True, also SHORT at upper band (default: False).
    """

    def __init__(self, bars: DataHandler, events: queue.Queue,
                 symbol: str, window: int = None, num_std: float = None,
                 enable_short: bool = False):
        self.bars = bars
        self.events = events
        self.symbol = symbol
        self.window = window if window is not None else cfg.BB_WINDOW
        self.num_std = num_std if num_std is not None else cfg.BB_NUM_STD
        self.enable_short = enable_short
        self.position = None  # 'LONG', 'SHORT', or None

    def calculate_signals(self, event: MarketEvent):
        """Check price vs. Bollinger Bands and emit signals."""
        bars = self.bars.get_latest_bars(self.symbol, N=self.window + 5)
        if len(bars) < self.window + 5:
            return

        closes = pd.Series([b.close for b in bars])
        upper, middle, lower = compute_bollinger_bands(
            closes, self.window, self.num_std
        )

        current_price = closes.iloc[-1]
        dt = self.bars.get_latest_bar_datetime(self.symbol)

        # Entry signals
        if self.position is None:
            if current_price <= lower.iloc[-1]:
                # Price at lower band → LONG (mean reversion up)
                signal = SignalEvent(self.symbol, dt, 'LONG', strength=1.0)
                self.events.put(signal)
                self.position = 'LONG'
            elif self.enable_short and current_price >= upper.iloc[-1]:
                # Price at upper band → SHORT (mean reversion down)
                signal = SignalEvent(self.symbol, dt, 'SHORT', strength=1.0)
                self.events.put(signal)
                self.position = 'SHORT'

        # Exit signals — return to middle band
        elif self.position == 'LONG' and current_price >= middle.iloc[-1]:
            signal = SignalEvent(self.symbol, dt, 'EXIT', strength=1.0)
            self.events.put(signal)
            self.position = None
        elif self.position == 'SHORT' and current_price <= middle.iloc[-1]:
            signal = SignalEvent(self.symbol, dt, 'EXIT', strength=1.0)
            self.events.put(signal)
            self.position = None


class MetaLabelingStrategy(Strategy):
    """
    Meta-labeling strategy wrapper: takes a primary strategy's signals
    and validates them through a pre-trained ML model.

    The ML model predicts the probability that the primary signal will
    be profitable. Only signals with P > threshold are emitted, and the
    signal strength is set to the predicted probability.

    CONSISTENCY: Feature engineering uses features.compute_features()
    — the same function used by trainer.py — ensuring no train-test mismatch.

    Parameters
    ----------
    bars : DataHandler
        Market data source.
    events : queue.Queue
        Shared event queue.
    primary_strategy : Strategy
        The underlying strategy whose signals we filter.
    meta_model : sklearn estimator
        Pre-trained model with predict_proba() method.
        Loaded from models/meta_model.joblib.
    symbol : str
        Ticker to trade.
    threshold : float
        Minimum predicted probability to pass a signal (default: 0.6).
    lookback : int
        Number of bars to use for feature computation (default: 50).
    """

    def __init__(self, bars: DataHandler, events: queue.Queue,
                 primary_strategy: Strategy, meta_model,
                 symbol: str, threshold: float = None,
                 lookback: int = None, scaler=None):
        self.bars = bars
        self.events = events
        self.primary_strategy = primary_strategy
        self.meta_model = meta_model
        self.symbol = symbol
        self.threshold = threshold if threshold is not None else cfg.META_THRESHOLD
        self.lookback = lookback if lookback is not None else cfg.META_LOOKBACK
        self.scaler = scaler  # Optional StandardScaler from training

        # Intercept primary strategy's event queue
        self._primary_queue = queue.Queue()
        self.primary_strategy.events = self._primary_queue

    def calculate_signals(self, event: MarketEvent):
        """
        1. Let primary strategy process the market event.
        2. If it generates a signal, validate with the meta-model.
        3. Only emit if probability > threshold.
        """
        # Step 1: Let primary strategy generate its signal
        self.primary_strategy.calculate_signals(event)

        # Step 2: Check if primary strategy produced a signal
        while not self._primary_queue.empty():
            primary_signal = self._primary_queue.get()

            if not isinstance(primary_signal, SignalEvent):
                continue

            # EXIT signals pass through without filtering
            if primary_signal.signal_type == 'EXIT':
                self.events.put(primary_signal)
                continue

            # Step 3: Compute features and validate with meta-model
            bars = self.bars.get_latest_bars(self.symbol, N=self.lookback)
            if len(bars) < self.lookback:
                # Not enough data for features — DISCARD signal.
                # In real trading, you wouldn't trade with risk filter offline.
                continue

            # Build a DataFrame from the bar data
            bar_df = pd.DataFrame([{
                'open': b.open, 'high': b.high, 'low': b.low,
                'close': b.close, 'volume': b.volume
            } for b in bars])

            # Compute features using the SHARED function
            features = compute_features(bar_df)

            # Get the latest feature row
            latest = features[FEATURE_COLUMNS].iloc[-1:]

            # Drop NaN features (can happen at start of series)
            if latest.isnull().any().any():
                self.events.put(primary_signal)
                continue

            # Predict probability
            try:
                # Apply scaler if one was used during training
                pred_input = latest
                if self.scaler is not None:
                    pred_input = pd.DataFrame(
                        self.scaler.transform(pred_input),
                        columns=latest.columns,
                    )
                prob = self.meta_model.predict_proba(pred_input)[0]
                # Use model.classes_ to find P(class=1) explicitly
                classes = list(self.meta_model.classes_)
                if 1 in classes:
                    p_success = prob[classes.index(1)]
                else:
                    # Model never saw class 1 — can't validate
                    continue
            except Exception:
                # If prediction fails, pass signal through
                self.events.put(primary_signal)
                continue

            # Filter: only emit if probability exceeds threshold
            if p_success >= self.threshold:
                filtered_signal = SignalEvent(
                    symbol=primary_signal.symbol,
                    datetime=primary_signal.datetime,
                    signal_type=primary_signal.signal_type,
                    strength=p_success,
                )
                self.events.put(filtered_signal)
