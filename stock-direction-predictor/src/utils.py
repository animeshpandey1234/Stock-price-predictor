"""
utils.py
========

Small, reusable helper functions that don't belong to data loading, feature
engineering, or modelling specifically. Right now the star of the show is the
CHRONOLOGICAL train/test split — the single most important idea in this whole
project for time-series data.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_frac: float = 0.8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features/target into train and test BY TIME (not randomly).

    The first `train_frac` of the rows (oldest dates) become the training set;
    the remaining newest rows become the test set.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix, assumed to be sorted oldest-to-newest by date.
    y : pd.Series
        Target vector aligned with X.
    train_frac : float
        Fraction of data used for training. 0.8 = 80% train, 20% test.

    Returns
    -------
    (X_train, X_test, y_train, y_test) : Tuple
        The four pieces, all preserving date order.

    ====================================================================
    WHY NOT use sklearn's train_test_split with shuffle=True?
    ====================================================================
    The default train_test_split SHUFFLES rows randomly. For stock data that is
    a serious mistake, because it lets the model TRAIN on the future and TEST on
    the past. Concretely:

        Imagine the calendar runs Jan -> Dec. A random split might put
        December's rows in the TRAINING set and June's rows in the TEST set.
        The model would learn from December (the future) to predict June (the
        past). In real life you can NEVER do that — you can't trade on
        information you don't have yet.

    This "peeking into the future" is a form of DATA LEAKAGE. It produces
    impressively high accuracy in your notebook that completely collapses the
    moment you try to use the model on genuinely unseen future data.

    The honest setup mimics reality:
        - TRAIN on the past (e.g. years 1-8)
        - TEST on the future (e.g. years 9-10)
    so the test set is always "later" than everything the model saw.

    That is exactly what this function does: we slice by position, keeping the
    natural date order intact. No shuffling, ever.
    """
    # Guard against silly inputs so failures are obvious, not mysterious.
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be between 0 and 1, got {train_frac}")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")

    # The split index: e.g. with 1000 rows and train_frac=0.8 -> split_idx=800.
    # int() floors the value so we always land on a whole row number.
    split_idx: int = int(len(X) * train_frac)

    # .iloc selects rows BY POSITION (0,1,2,...), which is what we want here.
    # Rows [0 : split_idx) are the older training rows.
    # Rows [split_idx : end] are the newer test rows.
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]

    return X_train, X_test, y_train, y_test


def describe_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> None:
    """Print a human-friendly summary of a chronological split.

    Handy for confirming, at a glance, that the test set really does come AFTER
    the training set in time. If the date ranges overlap, something is wrong.
    """
    # X_train.index[0] is the first (oldest) date, [-1] is the last (newest).
    print("Training set:")
    print(f"  rows : {len(X_train)}")
    print(f"  dates: {X_train.index[0].date()}  ->  {X_train.index[-1].date()}")
    print("Test set:")
    print(f"  rows : {len(X_test)}")
    print(f"  dates: {X_test.index[0].date()}  ->  {X_test.index[-1].date()}")
    print(
        "\nNotice the test dates all come AFTER the training dates — "
        "exactly like predicting the real future."
    )
