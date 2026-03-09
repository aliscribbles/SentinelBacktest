"""
Data handling for the EMBE backtesting engine.

Provides an abstract DataHandler interface and a concrete CSV-based
implementation that simulates a live market feed by serving one bar
at a time from historical OHLCV files.
"""

import os
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

from embe.events import MarketEvent


class DataHandler(ABC):
    """
    Abstract base class for all data handlers.
    
    Subclasses must implement methods to provide market data
    one bar at a time, preventing look-ahead bias.
    """

    @abstractmethod
    def get_latest_bars(self, symbol: str, N: int = 1) -> List[Tuple]:
        """
        Return the last N bars from the latest_symbol_data structure,
        or fewer if not enough bars are available yet.
        """
        raise NotImplementedError("Must implement get_latest_bars()")

    @abstractmethod
    def update_bars(self):
        """
        Push the next bar(s) onto the latest_symbol_data structure.
        This simulates a live market feed.
        """
        raise NotImplementedError("Must implement update_bars()")

    @abstractmethod
    def get_latest_bar_value(self, symbol: str, val_type: str):
        """Return the most recent bar's value for a given column."""
        raise NotImplementedError("Must implement get_latest_bar_value()")

    @abstractmethod
    def get_latest_bar_datetime(self, symbol: str):
        """Return the datetime of the most recent bar."""
        raise NotImplementedError("Must implement get_latest_bar_datetime()")


class HistoricCSVDataHandler(DataHandler):
    """
    Reads OHLCV CSV files from a directory and serves bars one-at-a-time
    to simulate a live market feed. Pushes MarketEvent to the event queue
    on each call to update_bars().

    Expected CSV format:
        Date,Open,High,Low,Close,Volume  (or Adj Close)
        Columns are case-insensitive and will be normalized.

    Parameters
    ----------
    events : queue.Queue
        The shared event queue.
    csv_dir : str
        Path to directory containing CSV files.
    symbol_list : list of str
        Ticker symbols to load. Each must have a matching
        {symbol}.csv file in csv_dir.
    """

    def __init__(self, events, csv_dir: str, symbol_list: List[str]):
        self.events = events
        self.csv_dir = csv_dir
        self.symbol_list = symbol_list

        self.symbol_data: Dict[str, pd.DataFrame] = {}
        self.latest_symbol_data: Dict[str, List] = {}
        self._generators: Dict[str, any] = {}
        self.continue_backtest = True

        self._load_csv_files()

    def _load_csv_files(self):
        """Load CSVs and create bar generators for each symbol."""
        combined_index = None

        for symbol in self.symbol_list:
            filepath = os.path.join(self.csv_dir, f"{symbol}.csv")
            if not os.path.exists(filepath):
                raise FileNotFoundError(
                    f"CSV file not found for {symbol}: {filepath}"
                )

            df = pd.read_csv(filepath, header=0, index_col=0, parse_dates=True)

            # Normalize column names to lowercase
            df.columns = [c.lower().strip() for c in df.columns]

            # Handle 'adj close' column
            if 'adj close' in df.columns:
                df['close'] = df['adj close']
                df.drop(columns=['adj close'], inplace=True, errors='ignore')

            # Sort by date
            df.sort_index(inplace=True)

            # Build a combined index across all symbols
            if combined_index is None:
                combined_index = df.index
            else:
                combined_index = combined_index.union(df.index)

            self.symbol_data[symbol] = df
            self.latest_symbol_data[symbol] = []

        # Reindex all symbols to the shared index (forward-fill for alignment)
        for symbol in self.symbol_list:
            self.symbol_data[symbol] = (
                self.symbol_data[symbol]
                .reindex(index=combined_index, method='pad')
                .dropna()
            )
            self._generators[symbol] = self._bar_generator(symbol)

    def _bar_generator(self, symbol: str):
        """Yield one bar at a time from the stored DataFrame."""
        for row in self.symbol_data[symbol].itertuples():
            yield row

    def get_latest_bars(self, symbol: str, N: int = 1) -> List[Tuple]:
        """
        Return the last N bars from latest_symbol_data.
        Returns fewer bars if not enough are available yet (start of backtest).
        """
        try:
            return self.latest_symbol_data[symbol][-N:]
        except KeyError:
            raise KeyError(f"Symbol {symbol} is not in the data set.")

    def get_latest_bar_value(self, symbol: str, val_type: str):
        """
        Return the most recent bar's value for a given OHLCV column.
        
        Parameters
        ----------
        val_type : str
            Column name, e.g. 'open', 'high', 'low', 'close', 'volume'.
        """
        bars = self.get_latest_bars(symbol, N=1)
        if bars:
            return getattr(bars[-1], val_type)
        return None

    def get_latest_bar_datetime(self, symbol: str):
        """Return the Python datetime of the most recent bar."""
        bars = self.get_latest_bars(symbol, N=1)
        if bars:
            return bars[-1].Index
        return None

    def get_latest_bars_values(self, symbol: str, val_type: str,
                               N: int = 1) -> np.ndarray:
        """Return a numpy array of the last N values for a given column."""
        bars = self.get_latest_bars(symbol, N)
        return np.array([getattr(b, val_type) for b in bars])

    def update_bars(self):
        """
        Push the next bar for each symbol onto latest_symbol_data
        and emit a MarketEvent. Sets continue_backtest = False when
        any symbol runs out of data.
        """
        for symbol in self.symbol_list:
            try:
                bar = next(self._generators[symbol])
                self.latest_symbol_data[symbol].append(bar)
            except StopIteration:
                self.continue_backtest = False
                return

        self.events.put(MarketEvent())
