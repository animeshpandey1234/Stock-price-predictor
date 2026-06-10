"""
data_loader.py
==============

This module is responsible for ONE job: getting raw stock price data from the
internet and onto our disk in a clean, predictable format.

We use `yfinance`, a free library that downloads historical price data from
Yahoo Finance. For NSE (National Stock Exchange of India) stocks, Yahoo uses
the ".NS" suffix. For example:
    - Reliance Industries -> "RELIANCE.NS"
    - Tata Consultancy     -> "TCS.NS"
    - Infosys              -> "INFY.NS"

WHY a separate module for this?
    In a real ML project, "getting the data" and "modelling the data" are kept
    apart. That way, if Yahoo changes its API, or we switch to another data
    source, we only edit this one file. The notebooks just call these functions
    and never worry about the messy details.
"""

# Standard library imports first, then third-party. This ordering is a common
# Python convention (PEP 8) and makes dependencies easy to scan.
from __future__ import annotations  # lets us use modern type-hint syntax on 3.10

import os
from typing import List

import pandas as pd
import yfinance as yf


def download_stock_data(
    ticker: str,
    period: str = "10y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Download historical OHLCV data for a single ticker from Yahoo Finance.

    OHLCV = Open, High, Low, Close, Volume. These five numbers describe one
    trading day: the price it opened at, the highest/lowest it traded, the
    price it closed at, and how many shares changed hands.

    Parameters
    ----------
    ticker : str
        The Yahoo Finance symbol, e.g. "RELIANCE.NS".
    period : str
        How far back to go. "10y" = 10 years. Other examples: "1y", "6mo".
    interval : str
        The spacing between rows. "1d" = one row per day (daily data).

    Returns
    -------
    pd.DataFrame
        A table indexed by date with columns Open, High, Low, Close, Volume.

    WHY return a DataFrame instead of saving directly?
        Keeping "download" and "save" as separate steps makes each function
        easy to test and reuse. The caller decides what to do with the data.
    """
    # auto_adjust=True adjusts prices for stock splits and dividends. This is
    # important: without it, a 1:2 stock split would look like the price
    # suddenly halved, which would confuse our model into thinking the stock
    # "crashed" when nothing real happened.
    data: pd.DataFrame = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,  # hide the download progress bar to keep notebooks clean
    )

    # Newer versions of yfinance sometimes return "MultiIndex" columns (a column
    # name that is a tuple like ("Close", "RELIANCE.NS")). For a single ticker
    # we flatten this so columns are simple strings like "Close".
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # A defensive check: if Yahoo returns nothing (bad ticker, network issue),
    # fail loudly with a clear message instead of silently returning junk.
    if data.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}'. "
            f"Check the symbol (NSE stocks need a '.NS' suffix) and your "
            f"internet connection."
        )

    return data


def save_stock_data(data: pd.DataFrame, ticker: str, data_dir: str = "../data") -> str:
    """Save a downloaded DataFrame to a CSV file inside the data/ folder.

    Parameters
    ----------
    data : pd.DataFrame
        The table returned by `download_stock_data`.
    ticker : str
        Used to build the filename, e.g. "RELIANCE.NS" -> "RELIANCE_NS.csv".
    data_dir : str
        Folder to write into. Defaults to "../data" because notebooks live one
        level deep (in notebooks/), so they need to step up one directory.

    Returns
    -------
    str
        The full path of the file we wrote, so the caller can print/confirm it.
    """
    # Make sure the folder exists. exist_ok=True means "don't error if it's
    # already there". This saves the user from manually creating folders.
    os.makedirs(data_dir, exist_ok=True)

    # We replace "." with "_" because dots in filenames can be confusing
    # (they usually mean "file extension"). "RELIANCE.NS" -> "RELIANCE_NS".
    safe_name: str = ticker.replace(".", "_")
    file_path: str = os.path.join(data_dir, f"{safe_name}.csv")

    # index=True keeps the Date index in the CSV. We need the dates later for
    # the chronological train/test split, so we must not throw them away.
    data.to_csv(file_path, index=True)
    return file_path


def load_stock_data(ticker: str, data_dir: str = "../data") -> pd.DataFrame:
    """Read a previously-saved CSV back into a DataFrame.

    This is the mirror image of `save_stock_data`. Notebooks 02 and 03 use this
    so they don't have to re-download from the internet every time they run.

    Parameters
    ----------
    ticker : str
        Same symbol used when saving, e.g. "RELIANCE.NS".
    data_dir : str
        Folder to read from.

    Returns
    -------
    pd.DataFrame
        The table, with the Date column parsed back into real dates and set as
        the index.
    """
    safe_name: str = ticker.replace(".", "_")
    file_path: str = os.path.join(data_dir, f"{safe_name}.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Could not find '{file_path}'. "
            f"Run notebook 01_eda.ipynb first to download and save the data."
        )

    # index_col=0 tells pandas the first column is the row label (the Date).
    # parse_dates=True converts those date strings into real datetime objects
    # so we can sort by time and slice by date ranges.
    data: pd.DataFrame = pd.read_csv(file_path, index_col=0, parse_dates=True)
    return data


def download_and_save_many(
    tickers: List[str],
    period: str = "10y",
    data_dir: str = "../data",
) -> None:
    """Convenience helper: download AND save a whole list of tickers in one call.

    Notebook 01 uses this to fetch all three stocks (Reliance, TCS, Infosys)
    with a single line. It just loops over `download_stock_data` and
    `save_stock_data`, printing a short confirmation for each.

    Parameters
    ----------
    tickers : List[str]
        e.g. ["RELIANCE.NS", "TCS.NS", "INFY.NS"].
    period : str
        How far back to download.
    data_dir : str
        Where to save the CSVs.
    """
    for ticker in tickers:
        data = download_stock_data(ticker, period=period)
        path = save_stock_data(data, ticker, data_dir=data_dir)
        # f-string formatting: {len(data)} prints the number of rows downloaded.
        print(f"Saved {len(data)} rows for {ticker} -> {path}")
