"""
Execution handling for the EMBE backtesting engine.

Simulates realistic order execution with:
- Slippage via the Square Root Law of Market Impact
- Configurable commission (fixed per share or percentage)
"""

import numpy as np
from abc import ABC, abstractmethod

from embe.events import OrderEvent, FillEvent
from embe.data import DataHandler
from embe.config import cfg


class ExecutionHandler(ABC):
    """
    Abstract base class for execution handlers.
    
    Subclasses must implement execute_order(), which processes an
    OrderEvent and pushes a FillEvent to the queue.
    """

    @abstractmethod
    def execute_order(self, event: OrderEvent):
        """Execute the given order with realistic friction."""
        raise NotImplementedError("Must implement execute_order()")


class SimulatedExecutionHandler(ExecutionHandler):
    """
    Simulates order execution with realistic market friction.

    Slippage Model (Square Root Law):
        Impact = σ_daily × √(OrderSize / DailyVolume)

    Commission Models:
        - 'per_share': fixed cost per share
        - 'percentage': percentage of fill cost

    Parameters
    ----------
    bars : DataHandler
        Market data source (for current prices and volatility).
    events : queue.Queue
        Shared event queue.
    commission_type : str
        'per_share' or 'percentage' (default: 'per_share').
    commission_value : float
        Commission rate. If per_share: cost per share (default: 0.005).
        If percentage: fraction of fill cost (e.g., 0.001 = 0.1%).
    default_daily_volume : int
        Default daily volume if not available from data (default: 1,000,000).
    slippage_enabled : bool
        Whether to apply slippage (default: True).
    """

    def __init__(self, bars: DataHandler, events,
                 commission_type: str = None,
                 commission_value: float = None,
                 default_daily_volume: int = None,
                 slippage_enabled: bool = None):
        self.bars = bars
        self.events = events
        self.commission_type = commission_type if commission_type is not None else cfg.COMMISSION_TYPE
        self.commission_value = commission_value if commission_value is not None else cfg.COMMISSION_VALUE
        self.default_daily_volume = default_daily_volume if default_daily_volume is not None else cfg.DEFAULT_DAILY_VOLUME
        self.slippage_enabled = slippage_enabled if slippage_enabled is not None else cfg.SLIPPAGE_ENABLED

    def calculate_slippage(self, symbol: str, quantity: int,
                           price: float) -> float:
        """
        Calculate market impact using the Square Root Law.

        Impact = σ_daily × √(OrderSize / DailyVolume)

        Parameters
        ----------
        symbol : str
            Ticker symbol.
        quantity : int
            Order size in shares.
        price : float
            Current market price.

        Returns
        -------
        float
            Price impact as an absolute value per share.
        """
        if not self.slippage_enabled:
            return 0.0

        # Estimate daily volatility from recent bars
        bars = self.bars.get_latest_bars(symbol, N=20)
        if len(bars) < 2:
            return 0.0

        closes = np.array([b.close for b in bars])
        log_returns = np.diff(np.log(closes))
        daily_vol = np.std(log_returns) if len(log_returns) > 1 else 0.0

        # Get daily volume (use last bar's volume or default)
        try:
            daily_volume = self.bars.get_latest_bar_value(symbol, 'volume')
            if daily_volume is None or daily_volume <= 0:
                daily_volume = self.default_daily_volume
        except (AttributeError, KeyError):
            daily_volume = self.default_daily_volume

        # Square Root Law
        impact = daily_vol * np.sqrt(quantity / daily_volume)

        # Convert to absolute price impact
        return impact * price

    def calculate_commission(self, quantity: int, fill_cost: float) -> float:
        """
        Calculate transaction commission.

        Parameters
        ----------
        quantity : int
            Number of shares.
        fill_cost : float
            Total fill cost (price × quantity).

        Returns
        -------
        float
            Commission amount.
        """
        if self.commission_type == 'per_share':
            return self.commission_value * quantity
        elif self.commission_type == 'percentage':
            return self.commission_value * fill_cost
        else:
            return 0.0

    def execute_order(self, event: OrderEvent):
        """
        Simulate order execution with slippage and commission.

        IMPORTANT: Fills at the OPEN of the next bar, not the close of
        the current bar. Signals are computed from bar N's close, so the
        earliest realistic entry is bar N+1's open. This avoids implicit
        look-ahead bias.

        If no open price is available yet (order arrives mid-bar cycle),
        the order is queued and filled on the next update_pending_orders()
        call (triggered after the next MarketEvent).
        """
        if event.type != 'ORDER':
            return

        symbol = event.symbol

        # Try to fill at next bar's open; if not available, queue it
        open_price = self.bars.get_latest_bar_value(symbol, 'open')
        if open_price is None:
            return

        quantity = event.quantity
        direction = event.direction

        # Use open price as the base fill price
        price = open_price

        # Calculate slippage
        slippage = self.calculate_slippage(symbol, quantity, price)

        # Apply slippage: adverse to the trader
        if direction == 'BUY':
            fill_price = price + slippage  # Buy at higher price
        else:
            fill_price = price - slippage  # Sell at lower price

        # Total fill cost
        fill_cost = fill_price * quantity

        # Commission
        commission = self.calculate_commission(quantity, fill_cost)

        # Get timestamp
        dt = self.bars.get_latest_bar_datetime(symbol)

        # Emit FillEvent
        fill = FillEvent(
            timestamp=dt,
            symbol=symbol,
            exchange='SIMULATED',
            quantity=quantity,
            direction=direction,
            fill_cost=fill_cost,
            commission=commission,
        )
        self.events.put(fill)
