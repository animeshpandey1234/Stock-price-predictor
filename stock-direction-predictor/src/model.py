"""
model.py
========

Everything about the Logistic Regression model lives here: scaling the data,
training the classifier, and evaluating how good (or, honestly, how mediocre)
it is.

WHY Logistic Regression?
    Despite the word "Regression" in its name, Logistic Regression is a
    CLASSIFICATION algorithm. It is the simplest sensible model for a yes/no
    (binary) prediction. It:
        - is fast and needs almost no tuning,
        - gives an interpretable probability between 0 and 1,
        - rarely overfits a small feature set,
        - is the textbook "first model you should try" baseline.
    For a beginner studying methodology, starting here is exactly right. If a
    fancy model can't clearly beat this simple one, the fancy model isn't
    earning its complexity.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Standardize features so they all sit on a comparable scale.

    StandardScaler transforms each column to have mean 0 and standard deviation
    1. Why bother? Our features live on wildly different scales: a return might
    be -2.0 while an SMA might be 2500.0. Logistic Regression weights features
    by magnitude, so without scaling the huge SMA numbers would dominate and the
    small-but-informative returns would be ignored.

    THE GOLDEN RULE OF SCALING (do not break this):
        FIT the scaler on the TRAINING data ONLY. Then use that same fitted
        scaler to TRANSFORM both train and test.

    WHY? The test set is supposed to represent "the unknown future". If we let
    the scaler peek at the test set's mean/std while fitting, we leak future
    information into the preprocessing — another sneaky form of data leakage.
    fit_transform on train, transform (no fit) on test keeps the wall up.

    Returns
    -------
    (X_train_scaled, X_test_scaled, scaler)
        The scaled arrays plus the fitted scaler (handy if you want to inspect
        the learned means/scales later).
    """
    scaler = StandardScaler()

    # fit_transform: learn mean/std FROM train, AND apply it to train.
    X_train_scaled = scaler.fit_transform(X_train)

    # transform only: apply the TRAIN-derived mean/std to test. No peeking.
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


def train_model(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    random_state: int = 42,
) -> LogisticRegression:
    """Train a Logistic Regression classifier on the scaled training data.

    Parameters
    ----------
    X_train_scaled : np.ndarray
        Scaled training features (output of scale_features).
    y_train : pd.Series
        Training labels (1 = up, 0 = down).
    random_state : int
        Seed for reproducibility. With the same seed you get the same model
        every run, which is essential for a teaching project — your results
        should match the README's results.

    Returns
    -------
    LogisticRegression
        The fitted model, ready to .predict() with.
    """
    # max_iter=1000 just gives the optimizer enough iterations to converge; the
    # default 100 sometimes warns that it stopped early. random_state=42 fixes
    # the seed so results are reproducible.
    model = LogisticRegression(max_iter=1000, random_state=random_state)

    # .fit() is where the actual "learning" happens: it finds the feature
    # weights that best separate up-days from down-days in the training data.
    model.fit(X_train_scaled, y_train)
    return model


def evaluate_model(
    model: LogisticRegression,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
) -> Dict[str, float]:
    """Score the model on the test set and return the four standard metrics.

    The metrics, in plain English (think of predicting "UP" as the positive):
        - accuracy : of ALL days, what fraction did we call correctly?
        - precision: of the days we PREDICTED up, how many actually went up?
                     (high precision = few false alarms)
        - recall   : of the days that ACTUALLY went up, how many did we catch?
                     (high recall = we miss few real up-days)
        - f1       : the harmonic mean of precision and recall — a single number
                     that balances the two.

    WHY look at all four, not just accuracy?
        Accuracy alone can mislead. If 55% of days are "up", a lazy model that
        ALWAYS says "up" scores 55% accuracy while being completely useless.
        Precision/recall/F1 expose that kind of cheating.

    Parameters
    ----------
    model : LogisticRegression
        A trained model.
    X_test_scaled : np.ndarray
        Scaled test features.
    y_test : pd.Series
        True test labels.

    Returns
    -------
    Dict[str, float]
        Keys: 'accuracy', 'precision', 'recall', 'f1'.
    """
    # .predict() returns a hard 0/1 decision for each test row.
    y_pred = model.predict(X_test_scaled)

    # zero_division=0 means: if we never predicted "up" at all, report 0 instead
    # of crashing with a divide-by-zero. Keeps the notebook robust.
    metrics: Dict[str, float] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    return metrics


def get_confusion_matrix(
    model: LogisticRegression,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
) -> np.ndarray:
    """Return the 2x2 confusion matrix for the model's test predictions.

    Layout (rows = actual, columns = predicted):

                     Predicted DOWN   Predicted UP
        Actual DOWN       TN               FP
        Actual UP         FN               TP

    TN = true negative (called down, was down)
    FP = false positive (called up, was actually down)  -> a costly false alarm
    FN = false negative (called down, was actually up)  -> a missed opportunity
    TP = true positive  (called up, was up)

    A confusion matrix shows you WHERE the model goes wrong, not just how often.
    """
    y_pred = model.predict(X_test_scaled)
    # labels=[0, 1] forces a consistent ordering (down first, then up) so the
    # heatmap in the notebook always lines up with the description above.
    return confusion_matrix(y_test, y_pred, labels=[0, 1])


def naive_baseline_accuracy(y_test: pd.Series) -> float:
    """Accuracy of the dumbest possible strategy: always predict 'up'.

    This is the bar our model MUST clear to be worth anything. If "always say
    up" scores 54% and our model scores 53%, our model has literally learned
    nothing useful — it's worse than a sticky note that says "UP".

    Since the "always up" model predicts 1 for every row, its accuracy is simply
    the proportion of rows whose true label is 1 (the fraction of actual
    up-days). y_test.mean() computes exactly that.
    """
    return float(y_test.mean())


def predicted_probabilities(
    model: LogisticRegression,
    X_test_scaled: np.ndarray,
) -> np.ndarray:
    """Return the model's probability that each test day is 'up' (class 1).

    Unlike .predict() (which gives a hard 0/1), .predict_proba() gives a soft
    probability between 0 and 1. We grab column 1, which is P(up).

    Notebook 03 plots these over time to show the model's confidence wobbling
    around the 0.5 line — a great visual for "this model is barely better than a
    coin flip", which is the honest truth for stock direction.
    """
    # predict_proba returns shape (n_rows, 2): column 0 = P(down), column 1 = P(up).
    return model.predict_proba(X_test_scaled)[:, 1]
