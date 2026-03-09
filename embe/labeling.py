"""
Triple-Barrier Labeling for the EMBE backtesting engine.

Implements the Triple-Barrier Method from 'Advances in Financial
Machine Learning' (Marcos López de Prado). Produces binary labels
indicating whether a trade entry would have been profitable.

IMPORTANT: Trades with "unfinished barriers" (opened near the end of
the dataset and not resolved before data runs out) are dropped — NOT
labeled as failures — to avoid biasing the model.
"""

import numpy as np
import pandas as pd
from typing import List, Optional


class TripleBarrierLabeler:
    """
    Applies the Triple-Barrier Method to price data.

    Barriers
    --------
    1. Profit Target (upper horizontal): price × (1 + σ × multiplier)
    2. Stop Loss (lower horizontal): price × (1 − σ × multiplier)
    3. Vertical (time-based): t + n bars
    """

    @staticmethod
    def compute_volatility(close: pd.Series, span: int = 20) -> pd.Series:
        """
        Compute rolling volatility for barrier scaling.

        Uses pct_change() (arithmetic returns) rather than log returns
        to match the way barrier multipliers are applied:
            barrier = price × (1 ± σ × multiplier)
        This keeps σ in the same percentage space as the multiplier.

        Parameters
        ----------
        close : pd.Series
            Close prices with DatetimeIndex.
        span : int
            Rolling window for volatility estimation (default: 20).

        Returns
        -------
        pd.Series
            Rolling volatility σ_t.
        """
        returns = close.pct_change()
        return returns.rolling(window=span).std()

    @staticmethod
    def apply_barriers(
        close: pd.Series,
        events: pd.DataFrame,
        pt_sl: List[float],
        molecule: Optional[pd.DatetimeIndex] = None,
    ) -> pd.DataFrame:
        """
        Apply the triple-barrier labeling to a set of trade entry events.

        For each entry event, find which barrier is hit first:
        - Upper barrier (profit target): label = 1
        - Lower barrier (stop loss): label = 0
        - Vertical barrier (expiry): label = 0

        Unfinished barriers (entries where data runs out before any
        barrier is hit) are dropped from the output.

        Parameters
        ----------
        close : pd.Series
            Full close price series.
        events : pd.DataFrame
            Must contain:
            - 't1': vertical barrier timestamps (expiry dates)
            - 'trgt': volatility target σ for each entry
        pt_sl : list of float
            [profit_target_multiplier, stop_loss_multiplier].
            Use 0 to disable a barrier.
        molecule : pd.DatetimeIndex, optional
            Subset of event indices to process (for parallelization).

        Returns
        -------
        pd.DataFrame
            Columns: 't1' (first-touch time), 'label' (1 or 0),
            'barrier' ('pt', 'sl', or 'vb').
            Unfinished barriers are excluded.
        """
        if molecule is not None:
            events = events.loc[molecule]

        out = pd.DataFrame(index=events.index, columns=['t1', 'label', 'barrier'])

        for idx in events.index:
            try:
                entry_price = close.loc[idx]
                target = events.loc[idx, 'trgt']
                vertical_barrier = events.loc[idx, 't1']
            except KeyError:
                continue

            # Slice the price path from entry to vertical barrier
            if pd.isnull(vertical_barrier):
                path = close.loc[idx:]
            else:
                path = close.loc[idx:vertical_barrier]

            # Skip if path is empty or too short
            if len(path) < 2:
                continue

            # Calculate barrier levels
            pt_level = entry_price * (1 + target * pt_sl[0]) if pt_sl[0] > 0 else np.inf
            sl_level = entry_price * (1 - target * pt_sl[1]) if pt_sl[1] > 0 else -np.inf

            # Find first touch of each barrier
            pt_touch = path[path >= pt_level].index.min() if pt_sl[0] > 0 else pd.NaT
            sl_touch = path[path <= sl_level].index.min() if pt_sl[1] > 0 else pd.NaT

            # Determine which barrier was hit first
            touches = {
                'pt': pt_touch,
                'sl': sl_touch,
                'vb': vertical_barrier,
            }

            # Remove NaT entries
            valid_touches = {k: v for k, v in touches.items() if pd.notna(v)}

            if not valid_touches:
                # UNFINISHED BARRIER: data ran out before any barrier hit.
                # Drop this sample — do NOT label as 0.
                continue

            # First touch
            first_barrier = min(valid_touches, key=valid_touches.get)
            first_time = valid_touches[first_barrier]

            # Label: 1 if profit target hit first, 0 otherwise
            label = 1 if first_barrier == 'pt' else 0

            out.loc[idx, 't1'] = first_time
            out.loc[idx, 'label'] = label
            out.loc[idx, 'barrier'] = first_barrier

        # Drop unfinished barriers (rows that were skipped)
        out.dropna(subset=['t1'], inplace=True)
        out['label'] = out['label'].astype(int)

        return out

    @staticmethod
    def get_events(
        close: pd.Series,
        t_events: pd.DatetimeIndex,
        pt_sl: List[float],
        target: pd.Series,
        num_days: int,
    ) -> pd.DataFrame:
        """
        Build the events DataFrame and apply barriers in one step.

        Parameters
        ----------
        close : pd.Series
            Full close price series.
        t_events : pd.DatetimeIndex
            Entry signal timestamps (e.g., from EMA crossover).
        pt_sl : list of float
            [profit_target_multiplier, stop_loss_multiplier].
        target : pd.Series
            Volatility estimates for barrier width scaling.
        num_days : int
            Vertical barrier horizon (number of bars).

        Returns
        -------
        pd.DataFrame
            Labeled events with 't1', 'label', 'barrier' columns.
            Unfinished barriers are automatically dropped.
        """
        # Filter events to those within close's index
        t_events = t_events[t_events.isin(close.index)]

        # Build the events DataFrame
        events = pd.DataFrame(index=t_events)

        # Set volatility target for each entry
        events['trgt'] = target.reindex(t_events, method='ffill')

        # Set vertical barrier (t + num_days bars)
        events['t1'] = pd.Series(
            [close.index[min(close.index.get_loc(t) + num_days, len(close) - 1)]
             for t in t_events],
            index=t_events,
        )

        # Mark events where the vertical barrier would fall beyond data
        # as unfinished — let apply_barriers handle dropping them
        last_valid_entry = close.index[max(0, len(close) - num_days)]
        
        events = events[events.index <= last_valid_entry]

        # Drop rows with missing volatility target
        events.dropna(subset=['trgt'], inplace=True)

        if events.empty:
            return pd.DataFrame(columns=['t1', 'label', 'barrier'])

        # Apply barriers
        return TripleBarrierLabeler.apply_barriers(
            close, events, pt_sl
        )
