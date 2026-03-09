"""
EMBE Trainer — Research Pipeline
=================================
Standalone script that acts as the "Research Lab":

    1. Load historical OHLCV data from data/
    2. Compute technical features (via shared features.py)
    3. Generate primary EMA crossover signals
    4. Apply Triple-Barrier labels for success/failure
    5. Train a RandomForestClassifier
    6. Save the model to models/meta_model.joblib

CONSISTENCY: Feature engineering uses embe.features.compute_features()
— the exact same function used by MetaLabelingStrategy in backtest.py.
This guarantees zero train-test mismatch.

Usage:
    python trainer.py
    python trainer.py --symbol AAPL --vertical-bars 10 --pt 1.5 --sl 1.5
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib

from embe.features import compute_features, compute_ema, FEATURE_COLUMNS
from embe.labeling import TripleBarrierLabeler
from embe.data_utils import load_csv, load_all_from_dir
from embe.config import cfg

warnings.filterwarnings('ignore')

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')


def generate_ema_signals(close: pd.Series, fast: int = None,
                         slow: int = None) -> pd.DatetimeIndex:
    if fast is None:
        fast = cfg.EMA_FAST
    if slow is None:
        slow = cfg.EMA_SLOW
    """
    Generate EMA crossover entry points (bullish crossovers only).

    Returns the timestamps where the fast EMA crosses above the slow EMA,
    which serve as candidate trade entries for labeling.

    Parameters
    ----------
    close : pd.Series
        Close price series with DatetimeIndex.
    fast : int
        Fast EMA period.
    slow : int
        Slow EMA period.

    Returns
    -------
    pd.DatetimeIndex
        Timestamps of bullish EMA crossovers.
    """
    ema_fast = compute_ema(close, span=fast)
    ema_slow = compute_ema(close, span=slow)

    # Crossover: fast was below slow, now above
    cross = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
    return close.index[cross]


def run_training_pipeline(
    symbol: str = 'SPY',
    vertical_bars: int = None,
    pt_multiplier: float = None,
    sl_multiplier: float = None,
    vol_span: int = None,
    test_size: float = None,
    n_estimators: int = None,
    random_state: int = None,
    verbose: bool = True,
) -> dict:
    # Apply config defaults
    if vertical_bars is None:
        vertical_bars = cfg.VERTICAL_BARS
    if pt_multiplier is None:
        pt_multiplier = cfg.PT_MULTIPLIER
    if sl_multiplier is None:
        sl_multiplier = cfg.SL_MULTIPLIER
    if vol_span is None:
        vol_span = cfg.VOL_SPAN
    if test_size is None:
        test_size = cfg.TEST_SIZE
    if n_estimators is None:
        n_estimators = cfg.N_ESTIMATORS
    if random_state is None:
        random_state = cfg.RANDOM_STATE
    """
    Execute the full training pipeline.

    Parameters
    ----------
    symbol : str
        Ticker symbol (must have matching CSV in data/).
    vertical_bars : int
        Triple-barrier vertical barrier horizon.
    pt_multiplier : float
        Profit target multiplier (× volatility).
    sl_multiplier : float
        Stop loss multiplier (× volatility).
    vol_span : int
        Volatility estimation window.
    test_size : float
        Fraction of data for test set.
    n_estimators : int
        Number of Random Forest trees.
    random_state : int
        Random seed for reproducibility.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        Training results including model, metrics, and feature importances.
    """
    if verbose:
        print("\n" + "=" * 60)
        print("  EMBE TRAINER — Research Pipeline")
        print("=" * 60)

    # ── Step 1: Load data ──────────────────────────────────────
    filepath = os.path.join(DATA_DIR, f"{symbol}.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"No data file for {symbol}. Expected: {filepath}\n"
            f"Run: python -m embe.data_utils  to download data first."
        )

    df = load_csv(filepath)
    if verbose:
        print(f"\n  [1/6] Loaded {symbol}: {len(df)} bars "
              f"({df.index[0].date()} → {df.index[-1].date()})")

    # ── Step 2: Compute features (SHARED with backtest) ────────
    features = compute_features(df, close_col='close')
    df = pd.concat([df, features], axis=1)
    if verbose:
        print(f"  [2/6] Computed {len(FEATURE_COLUMNS)} features via features.py")

    # ── Step 3: Generate primary EMA signals ───────────────────
    signal_timestamps = generate_ema_signals(df['close'])
    if verbose:
        print(f"  [3/6] Found {len(signal_timestamps)} EMA crossover signals")

    if len(signal_timestamps) < 10:
        raise ValueError(
            f"Only {len(signal_timestamps)} signals found — not enough for training. "
            f"Try a longer date range or different EMA parameters."
        )

    # ── Step 4: Apply Triple-Barrier labels ────────────────────
    labeler = TripleBarrierLabeler()
    volatility = labeler.compute_volatility(df['close'], span=vol_span)

    labeled = labeler.get_events(
        close=df['close'],
        t_events=signal_timestamps,
        pt_sl=[pt_multiplier, sl_multiplier],
        target=volatility,
        num_days=vertical_bars,
    )

    if verbose:
        n_dropped = len(signal_timestamps) - len(labeled)
        print(f"  [4/6] Labeled {len(labeled)} events "
              f"({n_dropped} unfinished barriers dropped)")
        if len(labeled) > 0:
            label_dist = labeled['label'].value_counts()
            print(f"         Distribution: "
                  f"Success={label_dist.get(1, 0)}, "
                  f"Failure={label_dist.get(0, 0)}")

    if len(labeled) < 10:
        raise ValueError(
            f"Only {len(labeled)} labeled events — not enough for training."
        )

    # ── Step 5: Build training dataset ─────────────────────────
    # Align features with labeled events
    X = df.loc[labeled.index, FEATURE_COLUMNS].copy()
    y = labeled['label'].astype(int)

    # Drop any rows with NaN features
    valid_mask = X.notna().all(axis=1)
    X = X[valid_mask]
    y = y[valid_mask]

    if verbose:
        print(f"  [5/6] Training dataset: {len(X)} samples, "
              f"{len(FEATURE_COLUMNS)} features")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False
    )

    # Optional feature scaling (off by default for RF, useful for other models)
    scaler = None
    if cfg.SCALE_FEATURES:
        scaler = StandardScaler()
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns, index=X_train.index,
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns, index=X_test.index,
        )
        if verbose:
            print(f"         Features scaled with StandardScaler")

    # Train the model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=cfg.MAX_DEPTH,
        min_samples_leaf=cfg.MIN_SAMPLES_LEAF,
        class_weight='balanced',  # Upweight minority class for meta-labeling
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    if verbose:
        print(f"\n  [5/6] Model Performance (Test Set):")
        print(f"         Accuracy: {accuracy:.2%}")
        print(f"\n{classification_report(y_test, y_pred, zero_division=0)}")

    # Feature importances
    importances = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLUMNS,
    ).sort_values(ascending=False)

    if verbose:
        print("  Feature Importances:")
        for feat, imp in importances.items():
            bar = "█" * int(imp * 40)
            print(f"    {feat:<20s} {imp:.3f}  {bar}")

    # ── Step 6: Save the model ─────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f'meta_model_{symbol}.joblib')

    # Save model + scaler together so prediction uses same scaling
    save_payload = {'model': model, 'scaler': scaler}
    joblib.dump(save_payload, model_path)

    if verbose:
        print(f"\n  [6/6] Model saved → {model_path}")
        print("=" * 60)

    return {
        'model': model,
        'model_path': model_path,
        'accuracy': accuracy,
        'feature_importances': importances,
        'n_samples': len(X),
        'n_signals': len(signal_timestamps),
        'n_labeled': len(labeled),
    }


def main():
    parser = argparse.ArgumentParser(
        description='EMBE Trainer — Train meta-labeling model'
    )
    parser.add_argument('--symbol', type=str, default='SPY',
                        help='Ticker symbol (default: SPY)')
    parser.add_argument('--vertical-bars', type=int, default=cfg.VERTICAL_BARS,
                        help=f'Vertical barrier horizon in bars (default: {cfg.VERTICAL_BARS})')
    parser.add_argument('--pt', type=float, default=cfg.PT_MULTIPLIER,
                        help=f'Profit target multiplier (default: {cfg.PT_MULTIPLIER})')
    parser.add_argument('--sl', type=float, default=cfg.SL_MULTIPLIER,
                        help=f'Stop loss multiplier (default: {cfg.SL_MULTIPLIER})')
    parser.add_argument('--vol-span', type=int, default=cfg.VOL_SPAN,
                        help=f'Volatility estimation window (default: {cfg.VOL_SPAN})')
    parser.add_argument('--n-estimators', type=int, default=cfg.N_ESTIMATORS,
                        help=f'Number of Random Forest trees (default: {cfg.N_ESTIMATORS})')
    parser.add_argument('--test-size', type=float, default=cfg.TEST_SIZE,
                        help=f'Test set fraction (default: {cfg.TEST_SIZE})')

    args = parser.parse_args()

    run_training_pipeline(
        symbol=args.symbol,
        vertical_bars=args.vertical_bars,
        pt_multiplier=args.pt,
        sl_multiplier=args.sl,
        vol_span=args.vol_span,
        n_estimators=args.n_estimators,
        test_size=args.test_size,
    )


if __name__ == '__main__':
    main()
