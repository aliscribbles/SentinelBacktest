"""
Data utilities for the EMBE backtesting engine.

Downloads historical OHLCV data from Yahoo Finance via yfinance
and saves it locally to the data/ directory for offline use.
"""

import os
import datetime
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

from embe.config import cfg


# Default data directory (relative to project root)
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def download_universe(
    tickers: list = None,
    data_dir: str = None,
    start: str = None,
    end: str = None,
    stale_days: int = None,
    force: bool = False,
):
    """
    Download OHLCV data for a list of tickers and save as CSVs.

    Parameters
    ----------
    tickers : list of str
        Ticker symbols to download. Defaults to DEFAULT_UNIVERSE.
    data_dir : str
        Directory to save CSV files. Defaults to project data/ folder.
    start : str
        Start date for historical data (YYYY-MM-DD).
    end : str
        End date. Defaults to today.
    stale_days : int
        Skip download if local file was modified within this many days.
    force : bool
        If True, re-download regardless of staleness.

    Returns
    -------
    dict
        Mapping of ticker → filepath for successfully downloaded files.
    """
    if yf is None:
        raise ImportError(
            "yfinance is required for data downloads. "
            "Install it with: pip install yfinance"
        )

    if tickers is None:
        tickers = cfg.DEFAULT_UNIVERSE
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    if start is None:
        start = cfg.DATA_START_DATE
    if stale_days is None:
        stale_days = cfg.STALE_DAYS
    if end is None:
        end = datetime.date.today().strftime('%Y-%m-%d')

    os.makedirs(data_dir, exist_ok=True)

    results = {}
    for ticker in tickers:
        filepath = os.path.join(data_dir, f"{ticker}.csv")

        # Check if file exists and is fresh enough
        if not force and os.path.exists(filepath):
            mod_time = datetime.datetime.fromtimestamp(os.path.getmtime(filepath))
            age_days = (datetime.datetime.now() - mod_time).days
            if age_days < stale_days:
                print(f"  [{ticker}] Skipping — local file is {age_days}d old "
                      f"(threshold: {stale_days}d)")
                results[ticker] = filepath
                continue

        print(f"  [{ticker}] Downloading {start} → {end}...")
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True,
                             progress=False)
            if df.empty:
                print(f"  [{ticker}] WARNING: No data returned.")
                continue

            # Flatten multi-level columns if present (yfinance quirk)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Ensure standard column names
            df.index.name = 'Date'
            df.to_csv(filepath)
            print(f"  [{ticker}] Saved {len(df)} bars → {filepath}")
            results[ticker] = filepath
        except Exception as e:
            print(f"  [{ticker}] ERROR: {e}")

    return results


def load_csv(filepath: str) -> pd.DataFrame:
    """
    Load a single OHLCV CSV file into a DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        OHLCV data with DatetimeIndex and lowercase column names.
    """
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df.columns = [c.lower().strip() for c in df.columns]
    df.sort_index(inplace=True)
    return df


def load_all_from_dir(data_dir: str = None) -> dict:
    """
    Load all CSV files from a directory into DataFrames.

    Returns
    -------
    dict
        Mapping of ticker (filename without .csv) → DataFrame.
    """
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR

    result = {}
    for fname in os.listdir(data_dir):
        if fname.endswith('.csv'):
            ticker = fname.replace('.csv', '')
            result[ticker] = load_csv(os.path.join(data_dir, fname))
    return result


if __name__ == '__main__':
    print("=" * 50)
    print("EMBE Data Downloader — Liquid Universe")
    print("=" * 50)
    downloaded = download_universe()
    print(f"\nDone. {len(downloaded)} tickers available in data/")
