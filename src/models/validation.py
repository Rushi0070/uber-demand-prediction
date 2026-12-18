"""
Shared modelling utilities: the model factory used by train.py and
cross_validate.py, walk-forward (sliding-window) splits, and metrics.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

CATEGORICAL = ["region", "day_of_week"]


def make_encoder() -> ColumnTransformer:
    """One-hot encode region and day_of_week (drop first -> no dummy trap), pass the rest through."""
    return ColumnTransformer(
        [("ohe", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
        n_jobs=-1,
    )


def make_model(name: str, xgb_params: dict | None = None):
    """'linear_regression' or 'xgboost'."""
    if name == "linear_regression":
        return LinearRegression()
    if name == "xgboost":
        return XGBRegressor(**(xgb_params or {}))
    raise ValueError(f"unknown model: {name}")


def walk_forward_splits(timestamps, n_splits: int, train_size: int, val_size: int):
    """
    Sliding-window walk-forward splits over sorted, unique timestamps.

    The last n_splits blocks of `val_size` timestamps are the validation folds.
    Each fold trains on the `train_size` timestamps immediately before its
    validation block (fewer for the earliest fold if history is short), so
    the model never sees the future and the window slides forward fold by fold.

    Yields (train_timestamps, val_timestamps).
    """
    ts = np.asarray(timestamps)
    n = len(ts)
    if n_splits * val_size >= n:
        raise ValueError("not enough timestamps for the requested folds")
    for k in range(n_splits, 0, -1):
        val_start = n - k * val_size
        val_end = val_start + val_size
        train_start = max(0, val_start - train_size)
        yield ts[train_start:val_start], ts[val_start:val_end]


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
    }
