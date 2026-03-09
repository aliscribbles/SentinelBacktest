"""
Portfolio management for the EMBE backtesting engine.

The NaivePortfolio converts SignalEvents into OrderEvents and updates
all state (cash, holdings, PnL) exclusively via FillEvents to prevent
look-ahead bias.
"""

import queue
import numpy as np
import pandas as pd
from typing import Dict, List

from embe.events import SignalEvent, OrderEvent, FillEvent
from embe.data import DataHandler
from embe.config import cfg


class NaivePortfolio:
    """
    A portfolio that processes signals naively — fixed quantity per
    trade, scaled by the meta-label strength.

    State Invariant: Cash, positions, and PnL are modified ONLY
    through update_fill(). No other method may mutate these values.

    Parameters
    ----------
    bars : DataHandler
        Market data source (for current prices).
    events : queue.Queue
        Shared event queue.
    start_date : str or datetime
        Backtest start date.
    initial_capital : float
        Starting cash (default: 100,000).
    base_quantity : int
        Base number of shares per trade before strength scaling (default: 100).
    """

    def __init__(self, bars: DataHandler, events: queue.Queue,
                 start_date, initial_capital: float = None,
                 base_quantity: int = None):
        self.bars = bars
        self.events = events
        self.start_date = start_date
        self.initial_capital = initial_capital if initial_capital is not None else cfg.INITIAL_CAPITAL
        self.base_quantity = base_quantity if base_quantity is not None else cfg.BASE_QUANTITY

        self.symbol_list = self.bars.symbol_list

        # Current positions: {symbol: quantity}
        self.current_positions = {s: 0 for s in self.symbol_list}

        # Current holdings: {symbol: market_value, 'cash': ..., 'total': ...}
        self.current_holdings = self._construct_initial_holdings()

        # Historical snapshots (one per bar)
        self.all_positions: List[Dict] = []
        self.all_holdings: List[Dict] = []

        # Trade log
        self.trades: List[Dict] = []

    def _construct_initial_holdings(self) -> Dict:
        """Build the initial holdings dictionary."""
        holdings = {s: 0.0 for s in self.symbol_list}
        holdings['cash'] = self.initial_capital
        holdings['commission'] = 0.0
        holdings['total'] = self.initial_capital
        return holdings

    def update_timeindex(self):
        """
        Snapshot current positions and holdings at the current bar.
        Called once per bar to build the equity curve.
        """
        # Get the latest datetime
        dt = self.bars.get_latest_bar_datetime(self.symbol_list[0])
        if dt is None:
            return

        # Snapshot positions
        pos_snapshot = {'datetime': dt}
        for s in self.symbol_list:
            pos_snapshot[s] = self.current_positions[s]
        self.all_positions.append(pos_snapshot)

        # Snapshot holdings — mark-to-market
        holdings_snapshot = {'datetime': dt}
        holdings_snapshot['cash'] = self.current_holdings['cash']
        holdings_snapshot['commission'] = self.current_holdings['commission']

        total = self.current_holdings['cash']
        for s in self.symbol_list:
            market_value = 0.0
            close = self.bars.get_latest_bar_value(s, 'close')
            if close is not None:
                market_value = self.current_positions[s] * close
            holdings_snapshot[s] = market_value
            total += market_value

        holdings_snapshot['total'] = total
        self.all_holdings.append(holdings_snapshot)

    def update_signal(self, event: SignalEvent):
        """
        Convert a SignalEvent into an OrderEvent.
        Quantity is scaled by the signal's meta-label strength.
        """
        if event.type != 'SIGNAL':
            return

        # Scale quantity by meta-label strength
        quantity = max(1, int(self.base_quantity * event.strength))

        if event.signal_type == 'LONG':
            order = OrderEvent(event.symbol, 'MKT', quantity, 'BUY')
            self.events.put(order)

        elif event.signal_type == 'SHORT':
            order = OrderEvent(event.symbol, 'MKT', quantity, 'SELL')
            self.events.put(order)

        elif event.signal_type == 'EXIT':
            # Close the current position
            current_qty = self.current_positions.get(event.symbol, 0)
            if current_qty > 0:
                order = OrderEvent(event.symbol, 'MKT', abs(current_qty), 'SELL')
                self.events.put(order)
            elif current_qty < 0:
                order = OrderEvent(event.symbol, 'MKT', abs(current_qty), 'BUY')
                self.events.put(order)

    def update_fill(self, event: FillEvent):
        """
        Update portfolio state from a FillEvent.

        THIS IS THE ONLY METHOD THAT MUTATES STATE.
        This ensures no look-ahead bias in the backtest.

        Updates: current_positions, current_holdings (cash, commission).
        """
        if event.type != 'FILL':
            return

        # Determine direction multiplier
        direction = 1 if event.direction == 'BUY' else -1

        # Update positions
        self.current_positions[event.symbol] += direction * event.quantity

        # Update holdings
        cost = event.fill_cost  # Already includes slippage
        self.current_holdings['cash'] -= direction * cost
        self.current_holdings['commission'] += event.commission
        self.current_holdings['cash'] -= event.commission

        # Log the trade
        self.trades.append({
            'datetime': event.timestamp,
            'symbol': event.symbol,
            'direction': event.direction,
            'quantity': event.quantity,
            'fill_cost': event.fill_cost,
            'commission': event.commission,
        })

    def get_equity_curve(self) -> pd.DataFrame:
        """
        Build the equity curve DataFrame from holdings snapshots.

        Returns
        -------
        pd.DataFrame
            Indexed by datetime with columns for each symbol's market
            value, cash, commission, and total equity.
        """
        if not self.all_holdings:
            return pd.DataFrame()

        curve = pd.DataFrame(self.all_holdings)
        curve.set_index('datetime', inplace=True)
        curve['returns'] = curve['total'].pct_change()
        curve['equity_curve'] = (1.0 + curve['returns']).cumprod()
        return curve

    def get_trade_log(self) -> pd.DataFrame:
        """Return the complete trade log as a DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame(self.trades)
