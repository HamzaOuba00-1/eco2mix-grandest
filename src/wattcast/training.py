"""Train the day-ahead model: score it on a held-out period, then refit on all data and save it."""

from __future__ import annotations

import logging
import platform
from dataclasses import dataclass
from datetime import date
from typing import Any

import joblib
import pandas as pd
import sklearn

import wattcast
from wattcast import backtest, storage
from wattcast.config import Settings
from wattcast.evaluation import summarize
from wattcast.features import ISSUE_HOUR_LOCAL, PUBLICATION_DELAY_HOURS, build_features
from wattcast.modeling import HYPERPARAMETERS, new_model

log = logging.getLogger(__name__)

# Days from this one on are forecast by a model that never saw them (single split).
HOLDOUT_START = date(2025, 8, 1)


@dataclass(frozen=True)
class TrainingReport:
    features: list[str]
    holdout_start: str
    holdout_end: str
    holdout_hours: int
    summary: dict[str, Any]


def fit_final(y: pd.Series) -> tuple[Any, list[str]]:
    """Fit on every observed hour: the served model must not ignore the latest data."""
    observed = y.dropna()
    features = build_features(y, pd.DatetimeIndex(observed.index))
    return new_model().fit(features, observed), list(features.columns)


def train(settings: Settings) -> TrainingReport:
    with storage.connect(settings.database_file, read_only=True) as con:
        y = storage.load_series(con)["y"]

    # One origin, never retrained: a plain train/test split on the held-out period.
    holdout = backtest.run(y, HOLDOUT_START, every_days=100_000)
    summary = summarize(holdout)
    model, names = fit_final(y)

    bundle = {
        "model": model,
        "features": names,
        "kind": "day-ahead",
        "issue_hour_local": ISSUE_HOUR_LOCAL,
        "publication_delay_hours": PUBLICATION_DELAY_HOURS,
        "metadata": {
            "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "data_start": y.dropna().index.min().isoformat(),
            "data_end": y.dropna().index.max().isoformat(),
            "holdout": {"start": HOLDOUT_START.isoformat(), "overall": summary["overall"]},
            "hyperparameters": HYPERPARAMETERS,
            "wattcast_version": wattcast.__version__,
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
        },
    }
    settings.model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, settings.model_file)
    log.info("Model saved to %s", settings.model_file)

    return TrainingReport(
        features=names,
        holdout_start=HOLDOUT_START.isoformat(),
        holdout_end=holdout.index.max().isoformat(),
        holdout_hours=len(holdout),
        summary=summary,
    )
