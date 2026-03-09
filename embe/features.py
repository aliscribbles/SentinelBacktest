"""
Shared feature engineering for the EMBE backtesting engine.

CRITICAL: This module is the SINGLE SOURCE OF TRUTH for all feature
calculations. Both trainer.py (research) and strategy.py (production)
must import from here to guarantee train-test consistency.
"""

import numpy as np
import pandas as pd

from embe.config import cfg


def compute_rolling_volatility(close: pd.Series, window: int = None) -> pd.Series:
    if window is None:
        window = cfg.VOLATILITY_WINDOW
    """
    Compute rolling volatility as the standard deviation of log returns.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    window : int
        Lookback window (default: 20 periods).

    Returns
    -------
    pd.Series
        Rolling volatility.
    """
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(window=window).std()


def compute_rsi(close: pd.Series, period: int = None) -> pd.Series:
    if period is None:
        period = cfg.RSI_PERIOD
    """
    Compute the Relative Strength Index (RSI).

    RSI = 100 - 100 / (1 + RS)
    where RS = avg_gain / avg_loss over `period` bars.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    period : int
        RSI lookback period (default: 14).

    Returns
    -------
    pd.Series
        RSI values (0-100).
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_ema(close: pd.Series, span: int) -> pd.Series:
    """
    Compute Exponential Moving Average.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    span : int
        EMA span.

    Returns
    -------
    pd.Series
        EMA values.
    """
    return close.ewm(span=span, adjust=False).mean()


def compute_bollinger_bands(close: pd.Series, window: int = None,
                            num_std: float = None):
    if window is None:
        window = cfg.BB_WINDOW
    if num_std is None:
        num_std = cfg.BB_NUM_STD
    """
    Compute Bollinger Bands.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    window : int
        SMA lookback window.
    num_std : float
        Number of standard deviations for the bands.

    Returns
    -------
    tuple of (pd.Series, pd.Series, pd.Series)
        (upper_band, middle_band, lower_band)
    """
    middle = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper = middle + (num_std * std)
    lower = middle - (num_std * std)
    return upper, middle, lower


def compute_momentum(close: pd.Series, period: int = None) -> pd.Series:
    if period is None:
        period = cfg.MOMENTUM_PERIOD
    """
    Compute price momentum as N-period percentage return.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    period : int
        Lookback period.

    Returns
    -------
    pd.Series
        Momentum (fractional return).
    """
    return close.pct_change(periods=period)


def compute_features(df: pd.DataFrame, close_col: str = 'close') -> pd.DataFrame:
    """
    Compute the full ML feature set from OHLCV data.

    This is the master function used by BOTH trainer.py and strategy.py
    to ensure identical feature engineering.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame with at least a 'close' column.
    close_col : str
        Name of the close price column.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature columns added:
        - volatility_20: 20-period rolling volatility
        - rsi_14: 14-period RSI
        - ema_fast: 12-period EMA
        - ema_slow: 26-period EMA
        - ema_crossover: fast - slow (normalized)
        - bb_upper, bb_middle, bb_lower: Bollinger Bands (20, 2σ)
        - bb_width: Normalized band width
        - bb_position: Price position within bands (0-1)
        - momentum_10: 10-period momentum
    """
    close = df[close_col].copy()
    features = pd.DataFrame(index=df.index)

    # Volatility
    features['volatility_20'] = compute_rolling_volatility(close)

    # RSI
    features['rsi_14'] = compute_rsi(close)

    # EMA Crossover
    features['ema_fast'] = compute_ema(close, span=cfg.EMA_FAST)
    features['ema_slow'] = compute_ema(close, span=cfg.EMA_SLOW)
    features['ema_crossover'] = (
        (features['ema_fast'] - features['ema_slow']) / close
    )

    # Bollinger Bands
    bb_upper, bb_middle, bb_lower = compute_bollinger_bands(close)
    features['bb_upper'] = bb_upper
    features['bb_middle'] = bb_middle
    features['bb_lower'] = bb_lower
    features['bb_width'] = (bb_upper - bb_lower) / bb_middle
    features['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower)

    # Momentum
    features['momentum_10'] = compute_momentum(close)

    return features


# Feature columns used for ML training and prediction
FEATURE_COLUMNS = [
    'volatility_20', 'rsi_14', 'ema_crossover',
    'bb_width', 'bb_position', 'momentum_10',
]
