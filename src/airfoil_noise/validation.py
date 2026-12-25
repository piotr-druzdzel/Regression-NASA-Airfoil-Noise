"""Cross-validation that respects the structure of the data.

Each wind-tunnel configuration is one spectrum of 8 to 19 neighbouring frequency bands. If
the rows of a spectrum are dealt at random between training and test data, the model sees
the bands on either side of every test band, and the score measures interpolation along a
known curve. Holding out whole configurations, or a whole airfoil size, measures what the
model knows about a spectrum it has never seen.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

Fold = tuple[NDArray[np.intp], NDArray[np.intp]]


class Regressor(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Any: ...
    def predict(self, X: pd.DataFrame) -> Any: ...


class Precomputed:
    """A "model" whose predictions are a column of the inputs, and which learns nothing.

    It lets a physics model that needs no training be scored on exactly the same folds as
    the models that do.
    """

    def __init__(self, column: str) -> None:
        self.column = column

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        return self

    def predict(self, X: pd.DataFrame) -> NDArray[np.float64]:
        return X[self.column].to_numpy(dtype=np.float64)


def _folds(splitter: Any, n_rows: int, groups: ArrayLike | None = None) -> list[Fold]:
    placeholder = np.zeros((n_rows, 1))
    return [
        (np.asarray(train, dtype=np.intp), np.asarray(test, dtype=np.intp))
        for train, test in splitter.split(placeholder, groups=groups)
    ]


def random_folds(n_rows: int, n_splits: int = 5, seeds: Iterable[int] = range(5)) -> list[Fold]:
    """K-fold over rows, shuffled once per seed: rows of one spectrum land on both sides."""
    return [
        fold
        for seed in seeds
        for fold in _folds(KFold(n_splits, shuffle=True, random_state=seed), n_rows)
    ]


def grouped_folds(
    groups: Sequence[int] | pd.Series, n_splits: int = 5, seeds: Iterable[int] = range(5)
) -> list[Fold]:
    """K-fold over groups, shuffled once per seed: a group is never split."""
    labels = np.asarray(groups)
    return [
        fold
        for seed in seeds
        for fold in _folds(
            GroupKFold(n_splits, shuffle=True, random_state=seed), len(labels), labels
        )
    ]


def one_group_out(groups: Sequence[float] | pd.Series) -> list[Fold]:
    """One fold per group: train on all the others, test on that one."""
    labels = np.asarray(groups)
    return _folds(LeaveOneGroupOut(), len(labels), labels)


def share_with_group_in_training(groups: Sequence[int] | pd.Series, folds: list[Fold]) -> float:
    """Share of test rows whose group also has rows in the training data of the same fold."""
    labels = np.asarray(groups)
    shared = total = 0
    for train, test in folds:
        seen = set(labels[train].tolist())
        shared += sum(label in seen for label in labels[test].tolist())
        total += len(test)
    return shared / total


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error, in the unit of the target (here dB)."""
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(error**2)))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination against the mean of ``y_true``."""
    truth = np.asarray(y_true, dtype=np.float64)
    error = truth - np.asarray(y_pred, dtype=np.float64)
    return float(1 - np.sum(error**2) / np.sum((truth - truth.mean()) ** 2))


def evaluate(
    make_model: Callable[[], Regressor], X: pd.DataFrame, y: pd.Series, folds: list[Fold]
) -> pd.DataFrame:
    """Fit a fresh model on every fold's training rows; score it on the fold's test rows.

    Returns one row per fold with its RMSE and R². Anything the model learns, scaling and
    feature construction included, is learnt from the training rows only.
    """
    rows = []
    for number, (train, test) in enumerate(folds):
        model = make_model()
        model.fit(X.iloc[train], y.iloc[train])
        predictions = model.predict(X.iloc[test])
        truth = y.iloc[test]
        rows.append(
            {"fold": number, "rmse": rmse(truth, predictions), "r2": r2(truth, predictions)}
        )
    return pd.DataFrame(rows)


def out_of_fold(
    make_model: Callable[[], Regressor], X: pd.DataFrame, y: pd.Series, folds: list[Fold]
) -> NDArray[np.float64]:
    """Each row's prediction by the model that did not see it.

    The folds must put every row in exactly one test part.
    """
    predictions = np.full(len(y), np.nan)
    for train, test in folds:
        if not np.isnan(predictions[test]).all():
            raise ValueError("a row is in the test part of more than one fold")
        model = make_model()
        model.fit(X.iloc[train], y.iloc[train])
        predictions[test] = model.predict(X.iloc[test])
    if np.isnan(predictions).any():
        raise ValueError("some rows are in no test part")
    return predictions
