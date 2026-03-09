"""
Backtest orchestrator for the EMBE backtesting engine.

Wires together DataHandler, Strategy, Portfolio, and ExecutionHandler
into a synchronous event loop driven by a queue.Queue.
"""

import queue
import time
from typing import Optional

from embe.events import (
    MarketEvent, SignalEvent, OrderEvent, FillEvent
)
from embe.data import DataHandler
from embe.strategy import Strategy
from embe.portfolio import NaivePortfolio
from embe.execution import ExecutionHandler
from embe.performance import PerformanceTearSheet


class Backtest:
    """
    Event-driven backtest orchestrator.

    Event Loop Flow:
        1. DataHandler.update_bars()    → MarketEvent
        2. Strategy.calculate_signals() → SignalEvent
        3. Portfolio.update_signal()    → OrderEvent
        4. ExecutionHandler.execute()   → FillEvent
        5. Portfolio.update_fill()      → state update
        6. Portfolio.update_timeindex() → equity snapshot

    Parameters
    ----------
    data_handler : DataHandler
        Market data source.
    strategy : Strategy
        Trading strategy (may include meta-labeling).
    portfolio : NaivePortfolio
        Portfolio manager.
    execution_handler : ExecutionHandler
        Order execution simulator.
    events : queue.Queue
        Shared event queue.
    """

    def __init__(
        self,
        data_handler: DataHandler,
        strategy: Strategy,
        portfolio: NaivePortfolio,
        execution_handler: ExecutionHandler,
        events: queue.Queue,
    ):
        self.data_handler = data_handler
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution_handler = execution_handler
        self.events = events

        self.signals = 0
        self.orders = 0
        self.fills = 0

    def _process_event(self, event):
        """Route an event to the appropriate handler."""
        if isinstance(event, MarketEvent):
            self.strategy.calculate_signals(event)
            self.portfolio.update_timeindex()

        elif isinstance(event, SignalEvent):
            self.signals += 1
            self.portfolio.update_signal(event)

        elif isinstance(event, OrderEvent):
            self.orders += 1
            self.execution_handler.execute_order(event)

        elif isinstance(event, FillEvent):
            self.fills += 1
            self.portfolio.update_fill(event)

    def run(self, verbose: bool = True):
        """
        Execute the backtest.

        Pumps MarketEvents by calling data_handler.update_bars()
        for each bar, then drains the event queue completely before
        advancing to the next bar.

        Parameters
        ----------
        verbose : bool
            If True, print progress and summary.
        """
        if verbose:
            print("\n" + "=" * 50)
            print("  EMBE Backtest Engine — Starting...")
            print("=" * 50)

        start_time = time.time()
        bar_count = 0

        while self.data_handler.continue_backtest:
            # Push next bar → MarketEvent
            self.data_handler.update_bars()
            bar_count += 1

            # Drain the event queue completely
            while True:
                try:
                    event = self.events.get(block=False)
                except queue.Empty:
                    break
                self._process_event(event)

        elapsed = time.time() - start_time

        if verbose:
            print(f"\n  Backtest complete!")
            print(f"  Bars processed:  {bar_count:,}")
            print(f"  Signals:         {self.signals:,}")
            print(f"  Orders:          {self.orders:,}")
            print(f"  Fills:           {self.fills:,}")
            print(f"  Elapsed time:    {elapsed:.2f}s")
            print("=" * 50)

    def generate_tearsheet(
        self,
        save_path: Optional[str] = None,
        interactive: bool = False,
    ) -> PerformanceTearSheet:
        """
        Generate performance tear sheet after backtest completion.

        Parameters
        ----------
        save_path : str, optional
            Path to save the matplotlib figure.
        interactive : bool
            If True, show Plotly interactive chart.

        Returns
        -------
        PerformanceTearSheet
            The tear sheet object with computed metrics.
        """
        equity_curve = self.portfolio.get_equity_curve()
        trade_log = self.portfolio.get_trade_log()

        tearsheet = PerformanceTearSheet(
            equity_curve=equity_curve,
            trade_log=trade_log,
        )

        tearsheet.print_report()
        tearsheet.plot_results(save_path=save_path)

        if interactive:
            tearsheet.plot_interactive()

        return tearsheet
