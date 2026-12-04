"""The forecasting model and its hyperparameters."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor

HYPERPARAMETERS: dict[str, Any] = {
    "max_iter": 500,
    "learning_rate": 0.05,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 42,
}


def new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**HYPERPARAMETERS)
