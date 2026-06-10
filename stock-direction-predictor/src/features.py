"""
features.py
===========

This module turns RAW price data (Open, High, Low, Close, Volume) into
FEATURES that a machine learning model can learn from.

What is a "feature"?
    A feature is a single number that describes something useful about the
    current state of the stock. The raw closing price by itself is a bad
    feature (a price of 2500 means very different things for different stocks).
    Instead we compute things like "how much did the price move in the last 5
    days?" — these are comparable across stocks and across time.

We deliberately keep this SIMPLE: only 5-7 features. Beginners often think
"more features = better model", but with a tiny, noisy dataset like daily stock
returns, extra features mostly add noise and risk overfitting.

The features we build:
    1. Return_1d         - how much the price changed since yesterday (%)
    2. Return_5d         - cumulative change over the last 5 days (%)
    3. Return_20d        - cumulative change over the last 20 days (%) (~1 month)
    4. SMA_10            - 10-day Simple Moving Average of the close
    5. SMA_20            - 20-day Simple Moving Average of the close
    6. Price_vs_SMA10    - Close / SMA_10. Above 1 = price is above its average
    7. Volume_Change_1d  - how much trading volume changed since yesterday (%)

THE TARGET (what we predict):
    target = 1 if TOMORROW's close > TODAY's close, else 0.
    This is the "direction" we are trying to predict.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add our 7 technical-analysis features to a copy of the price DataFrame.

    Parameters
    ----------
    data : pd.DataFrame
        Must contain at least 'Close' and 'Volume' columns (as produced by
        data_loader.download_stock_data).

    Returns
    -------
    pd.DataFrame
        The same data with new feature columns appended. NaN rows (caused by
        rolling windows needing history) are NOT dropped here — we leave that
        choice to the caller so the steps stay explicit and easy to follow.

    WHY copy the DataFrame?
        Mutating the caller's data in place is a classic source of sneaky bugs.
        We work on a copy and return it, so the original stays untouched.
    """
    df = data.copy()

    # --- Returns ----------------------------------------------------------
    # pct_change(n) computes (price_now / price_n_days_ago) - 1.
    # We multiply by 100 to read these as percentages (e.g. 0.5 means +0.5%).
    #
    # WHY returns instead of raw prices? A return is "scale free": a 2% move is
    # 2% whether the stock is priced at 50 or 5000. This makes the feature
    # meaningful and comparable, which a raw price never is.
    df["Return_1d"] = df["Close"].pct_change(1) * 100
    df["Return_5d"] = df["Close"].pct_change(5) * 100
    df["Return_20d"] = df["Close"].pct_change(20) * 100

    # --- Simple Moving Averages (SMA) ------------------------------------
    # rolling(window=10).mean() averages the last 10 closing prices.
    # A moving average smooths out day-to-day noise and shows the trend.
    df["SMA_10"] = df["Close"].rolling(window=10).mean()
    df["SMA_20"] = df["Close"].rolling(window=20).mean()

    # --- Price relative to its own average -------------------------------
    # Close / SMA_10. If this is > 1, today's price is ABOVE its 10-day average
    # (recent strength). If < 1, the price is below its average (recent weakness).
    # This is a normalized momentum signal — again, scale free.
    df["Price_vs_SMA10"] = df["Close"] / df["SMA_10"]

    # --- Volume change ----------------------------------------------------
    # Did trading activity jump or fade vs yesterday? Big volume spikes often
    # accompany big news. As a percentage so it's comparable over time.
    df["Volume_Change_1d"] = df["Volume"].pct_change(1) * 100

    return df


def add_target(data: pd.DataFrame) -> pd.DataFrame:
    """Add the binary classification target: will tomorrow close higher?

    target = 1 if next day's Close > today's Close, else 0.

    Parameters
    ----------
    data : pd.DataFrame
        Must contain a 'Close' column.

    Returns
    -------
    pd.DataFrame
        A copy with a new 'target' column.

    THE MOST IMPORTANT LINE IN THE PROJECT — and the easiest to get wrong:

        df["Close"].shift(-1)

    shift(-1) pulls TOMORROW's close back onto TODAY's row. So on each row we
    compare "today's close" against "tomorrow's close" and ask: is tomorrow
    higher? That yes/no becomes our label (1/0).

    WHY shift(-1) and not shift(+1)?
        We want to predict the FUTURE from features known TODAY. The features in
        add_features() all use today-and-earlier data. The target must look one
        step into the future. shift(-1) looks forward; shift(+1) would look
        backward and leak no future info (it would predict the past — useless).

    DATA LEAKAGE WARNING:
        Every feature must be computable using only information available at or
        before the close of "today". If any feature accidentally used tomorrow's
        data, the model would "cheat" and score unrealistically high. This is
        why we keep features and target generation in clearly separate functions.
    """
    df = data.copy()

    # The last row has no "tomorrow", so shift(-1) leaves a NaN there.
    next_close = df["Close"].shift(-1)

    # (next_close > today's close) gives True/False. .astype(int) turns that
    # into 1/0, which is what scikit-learn expects for a classification label.
    df["target"] = (next_close > df["Close"]).astype(int)

    # Re-introduce the NaN on the final row (astype(int) turned NaN into a value).
    # That last row genuinely has no known future, so we mark it NaN and the
    # caller will drop it. This prevents a fake label sneaking into training.
    df.loc[df.index[-1], "target"] = pd.NA

    return df


def get_feature_columns() -> List[str]:
    """Return the canonical list of feature column names, in a fixed order.

    Having ONE place that defines "which columns are features" means notebooks
    01, 02 and 03 can never disagree about it. If you add a feature, you change
    it here and everywhere stays in sync.
    """
    return [
        "Return_1d",
        "Return_5d",
        "Return_20d",
        "SMA_10",
        "SMA_20",
        "Price_vs_SMA10",
        "Volume_Change_1d",
    ]


def build_dataset(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Run the full feature pipeline and return clean (X, y) ready for modelling.

    This is the one function notebook 03 really needs: give it raw price data,
    get back a feature matrix X and a target vector y with all NaNs removed.

    Steps:
        1. add_features  -> compute the 7 features
        2. add_target    -> compute the 1/0 label
        3. dropna        -> remove early rows (no rolling history) and the last
                            row (no future), so every remaining row is complete

    Parameters
    ----------
    data : pd.DataFrame
        Raw OHLCV price data.

    Returns
    -------
    (X, y) : Tuple[pd.DataFrame, pd.Series]
        X = feature columns only, y = the target. Both share the same date index
        and are aligned row-for-row.
    """
    feature_cols = get_feature_columns()

    # Build features, then the target, on top of the same frame.
    df = add_features(data)
    df = add_target(df)

    # Keep only the columns we actually need.
    needed = feature_cols + ["target"]
    df = df[needed]

    # Guard against infinities. Volume_Change_1d is a percentage change in
    # volume; on a rare day where the PREVIOUS day's volume was 0 (e.g. a
    # special/holiday session), pct_change divides by zero and produces inf.
    # dropna() does NOT remove inf, and scikit-learn refuses to fit on inf, so
    # we first convert any inf/-inf into NaN and let the dropna below clear it.
    df = df.replace([np.inf, -np.inf], np.nan)

    # Now drop any row containing a NaN.
    # WHY drop instead of fill? Filling a moving average or a future label with a
    # guessed value would invent data. For a teaching project, dropping the
    # handful of incomplete rows is honest and simple.
    df = df.dropna()

    X = df[feature_cols]
    # The target was stored as a nullable type (because of pd.NA). After dropna
    # we can safely convert back to plain int for scikit-learn.
    y = df["target"].astype(int)

    return X, y
