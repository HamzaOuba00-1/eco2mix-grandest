"""Train the gradient-boosting model, evaluate it on a held-out year, save a model bundle."""

from __future__ import annotations

import logging
import platform
from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

import wattcast
from wattcast import storage
from wattcast.config import LOCAL_TZ, Settings
from wattcast.evaluation import TEST_START, baselines, metrics
from wattcast.features import HORIZON, build_features, feature_names

log = logging.getLogger(__name__)

HYPERPARAMETERS: dict[str, Any] = {
    "max_iter": 500,
    "learning_rate": 0.05,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 42,
}


@dataclass(frozen=True)
class TrainingReport:
    features: list[str]
    train_hours: int
    test_hours: int
    test_period: tuple[str, str]
    scores: dict[str, dict[str, float]]  # model and baselines on the test period
    mae_by_month: dict[int, float]
    importance: dict[str, float] | None


def new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**HYPERPARAMETERS)


def evaluate(
    frame: pd.DataFrame, test_start: pd.Timestamp = TEST_START, importance: bool = False
) -> tuple[TrainingReport, HistGradientBoostingRegressor]:
    """Fit on hours before test_start, score the model and the baselines after it."""
    data = build_features(frame)
    names = feature_names(data)
    train = data[(data.index < test_start) & data["y"].notna()]
    test = data[(data.index >= test_start) & data["y"].notna()]
    if train.empty or test.empty:
        raise ValueError(f"Need data on both sides of {test_start.date()}")

    model = new_model().fit(train[names], train["y"])
    prediction = pd.Series(model.predict(test[names]), index=test.index)

    reference = baselines(frame, test_start).reindex(test.index)
    scores = {name: metrics(test["y"], reference[name]) for name in reference.columns}
    scores["gradient_boosting"] = metrics(test["y"], prediction)

    error = (test["y"] - prediction).abs()
    by_month = error.groupby(pd.DatetimeIndex(test.index).tz_convert(LOCAL_TZ).month).mean()

    ranking: dict[str, float] | None = None
    if importance:
        result = permutation_importance(
            model,
            test[names],
            test["y"],
            n_repeats=3,
            random_state=42,
            scoring="neg_mean_absolute_error",
        )
        ranking = dict(
            sorted(
                zip(names, map(float, result.importances_mean), strict=True), key=lambda kv: -kv[1]
            )
        )

    report = TrainingReport(
        features=names,
        train_hours=len(train),
        test_hours=len(test),
        test_period=(test.index.min().isoformat(), test.index.max().isoformat()),
        scores=scores,
        mae_by_month={int(str(k)): round(float(v), 1) for k, v in by_month.items()},
        importance=ranking,
    )
    return report, model


def fit_final(frame: pd.DataFrame) -> HistGradientBoostingRegressor:
    """Refit on every available hour: the served model must not ignore the latest year."""
    data = build_features(frame)
    names = feature_names(data)
    known = data[data["y"].notna()]
    return new_model().fit(known[names], known["y"])


def train(settings: Settings, importance: bool = False) -> TrainingReport:
    """Evaluate on the held-out period, then save a model refitted on all data, with metadata."""
    with storage.connect(settings.database_file, read_only=True) as con:
        frame = storage.load_series(con)

    report, _ = evaluate(frame, importance=importance)
    model = fit_final(frame)

    bundle = {
        "model": model,
        "features": report.features,
        "horizon_hours": HORIZON,
        "metadata": {
            "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "data_start": frame.index.min().isoformat(),
            "data_end": frame.index[frame["y"].notna()].max().isoformat(),
            "holdout": {"period": report.test_period, "scores": report.scores},
            "hyperparameters": HYPERPARAMETERS,
            "wattcast_version": wattcast.__version__,
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
        },
    }
    settings.model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, settings.model_file)
    log.info("Model saved to %s", settings.model_file)
    return report
