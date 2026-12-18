"""Unit tests for walk-forward validation: no leakage, correct window sizes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parent.parent))
from src.models.validation import make_model, regression_metrics, walk_forward_splits  # noqa: E402

SLOTS_PER_DAY = 96
TIMESTAMPS = pd.date_range("2016-01-01", "2016-03-01", freq="15min", inclusive="left").values


def test_train_always_precedes_validation():
    for train_t, val_t in walk_forward_splits(TIMESTAMPS, n_splits=5, train_size=28 * SLOTS_PER_DAY,
                                              val_size=7 * SLOTS_PER_DAY):
        assert train_t.max() < val_t.min()          # never train on the future
        assert len(np.intersect1d(train_t, val_t)) == 0


def test_window_sizes_and_sliding():
    splits = list(walk_forward_splits(TIMESTAMPS, n_splits=5, train_size=28 * SLOTS_PER_DAY,
                                      val_size=7 * SLOTS_PER_DAY))
    assert len(splits) == 5
    for train_t, val_t in splits:
        assert len(val_t) == 7 * SLOTS_PER_DAY
        assert len(train_t) <= 28 * SLOTS_PER_DAY
    # validation folds are consecutive and the window slides forward
    for (_, v1), (_, v2) in zip(splits, splits[1:]):
        assert v2.min() > v1.max()
    assert splits[-1][1].max() == TIMESTAMPS.max()


def test_too_many_folds_raises():
    with pytest.raises(ValueError):
        list(walk_forward_splits(TIMESTAMPS[:100], n_splits=5, train_size=50, val_size=30))


def test_metrics():
    m = regression_metrics(np.array([100, 50]), np.array([90, 60]))
    assert m["MAE"] == pytest.approx(10)
    assert m["RMSE"] == pytest.approx(10)
    assert m["MAPE"] == pytest.approx(0.15)


@pytest.mark.parametrize("name", ["linear_regression", "xgboost"])
def test_model_factory(name):
    assert hasattr(make_model(name, {"n_estimators": 5}), "fit")
