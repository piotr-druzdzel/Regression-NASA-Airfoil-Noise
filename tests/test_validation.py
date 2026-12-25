from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from airfoil_noise import (
    Precomputed,
    evaluate,
    grouped_folds,
    one_group_out,
    out_of_fold,
    r2,
    random_folds,
    rmse,
    share_with_group_in_training,
)

GROUPS = pd.Series(np.repeat(np.arange(10), 6))  # ten "spectra" of six rows each


def test_random_folds_cover_every_row_once_per_seed() -> None:
    folds = random_folds(60, n_splits=5, seeds=[0, 1])

    assert len(folds) == 10
    for start in (0, 5):
        tested = np.sort(np.concatenate([test for _, test in folds[start : start + 5]]))
        assert tested.tolist() == list(range(60))
    for train, test in folds:
        assert not set(train) & set(test)


def test_grouped_folds_never_split_a_group_and_shuffle_with_the_seed() -> None:
    folds = grouped_folds(GROUPS, n_splits=5, seeds=[0, 1])

    for train, test in folds:
        assert not set(GROUPS[train]) & set(GROUPS[test])
    first = [sorted(set(GROUPS[test])) for _, test in folds[:5]]
    second = [sorted(set(GROUPS[test])) for _, test in folds[5:]]
    assert first != second


def test_one_group_out_has_one_fold_per_group() -> None:
    folds = one_group_out(GROUPS)

    assert len(folds) == 10
    assert all(len(set(GROUPS[test])) == 1 for _, test in folds)


def test_random_rows_leave_the_rest_of_each_group_in_training() -> None:
    assert share_with_group_in_training(GROUPS, random_folds(60, seeds=[0])) == 1.0
    assert share_with_group_in_training(GROUPS, grouped_folds(GROUPS, seeds=[0])) == 0.0


def test_rmse_and_r2() -> None:
    truth = [1.0, 2.0, 3.0, 4.0]

    assert rmse(truth, [1.0, 2.0, 3.0, 6.0]) == pytest.approx(1.0)
    assert r2(truth, truth) == 1.0
    assert r2(truth, [2.5] * 4) == 0.0


def test_evaluate_scores_each_fold_on_its_test_rows_only() -> None:
    X = pd.DataFrame({"x": np.arange(60.0)})
    y = 3 * X["x"] + 1

    scores = evaluate(LinearRegression, X, y, grouped_folds(GROUPS, seeds=[0]))

    assert list(scores.columns) == ["fold", "rmse", "r2"]
    assert len(scores) == 5
    assert scores["rmse"].max() < 1e-9


def test_out_of_fold_predicts_every_row_with_a_model_that_did_not_see_it() -> None:
    X = pd.DataFrame({"x": np.zeros(60)})
    y = pd.Series(GROUPS.to_numpy(dtype=float))
    folds = one_group_out(GROUPS)

    predictions = out_of_fold(DummyRegressor, X, y, folds)

    # The mean of the other nine groups: never the group's own value.
    for group in range(10):
        expected = (45 - group) / 9
        assert predictions[GROUPS.eq(group).to_numpy()] == pytest.approx(expected)


def test_out_of_fold_rejects_folds_that_overlap() -> None:
    X = pd.DataFrame({"x": np.zeros(60)})
    y = pd.Series(np.zeros(60))
    folds = random_folds(60, seeds=[0, 1])

    with pytest.raises(ValueError, match="more than one fold"):
        out_of_fold(DummyRegressor, X, y, folds)


def test_precomputed_returns_its_column_and_learns_nothing() -> None:
    X = pd.DataFrame({"physics": [1.0, 2.0], "other": [9.0, 9.0]})

    model = Precomputed("physics").fit(X, pd.Series([100.0, 200.0]))

    assert model.predict(X).tolist() == [1.0, 2.0]
