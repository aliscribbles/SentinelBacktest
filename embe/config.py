"""
EMBE Configuration — Central Control Panel
============================================
All tunable parameters in one place. Modules import from here
as defaults, so you can override everything from this single file
instead of digging into individual modules.

Usage:
    from embe.config import cfg
    print(cfg.INITIAL_CAPITAL)

    # Override at runtime:
    cfg.INITIAL_CAPITAL = 50_000
"""


class _Config:
    """Mutable configuration singleton."""

    # ── Data ───────────────────────────────────────────────
    DEFAULT_UNIVERSE = ['SPY', 'QQQ', 'AAPL', 'MSFT']
    DATA_START_DATE = '2015-01-01'
    STALE_DAYS = 7  # Re-download if local CSV older than this

    # ── Feature Engineering ────────────────────────────────
    VOLATILITY_WINDOW = 20
    RSI_PERIOD = 14
    EMA_FAST = 12
    EMA_SLOW = 26
    BB_WINDOW = 20
    BB_NUM_STD = 2.0
    MOMENTUM_PERIOD = 10

    # ── Triple-Barrier Labeling ────────────────────────────
    PT_MULTIPLIER = 1.5       # Profit target = price × (1 + σ × this)
    SL_MULTIPLIER = 1.5       # Stop loss     = price × (1 − σ × this)
    VERTICAL_BARS = 10        # Time-based barrier horizon
    VOL_SPAN = 20             # Volatility estimation window for barriers

    # ── Strategy ───────────────────────────────────────────
    META_THRESHOLD = 0.52      # Min ML probability to pass a signal
    META_LOOKBACK = 50        # Bars of history for feature computation

    # ── Portfolio ──────────────────────────────────────────
    INITIAL_CAPITAL = 100_000.0
    BASE_QUANTITY = 100       # Shares per trade (before strength scaling)

    # ── Execution / Market Friction ────────────────────────
    COMMISSION_TYPE = 'per_share'   # 'per_share' or 'percentage'
    COMMISSION_VALUE = 0.005        # $ per share or fraction of fill
    DEFAULT_DAILY_VOLUME = 1_000_000
    SLIPPAGE_ENABLED = True

    # ── Trainer ────────────────────────────────────────────
    N_ESTIMATORS = 100        # Random Forest trees
    MAX_DEPTH = 5
    MIN_SAMPLES_LEAF = 5
    TEST_SIZE = 0.3
    RANDOM_STATE = 42
    SCALE_FEATURES = False    # Enable for models that need scaling (LR, NN)

    # ── Performance / Analytics ────────────────────────────
    RISK_FREE_RATE = 0.02     # Annual (2%)
    TRADING_DAYS = 252        # For annualization


# Global singleton — import this everywhere
cfg = _Config()
