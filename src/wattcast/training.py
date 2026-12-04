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
from wattcast import backtest, intervals, storage
from wattcast.config import Settings
from wattcast.evaluation import summarize
from wattcast.features import ISSUE_HOUR_LOCAL, PUBLICATION_DELAY_HOURS, build_features
from wattcast.modeling import HYPERPARAMETERS, new_model
from wattcast.weather import FORECAST_MODEL, WeatherStore, training_values, weather_features

log = logging.getLogger(__name__)

# Days from this one on are forecast by a model that never saw them (single split).
HOLDOUT_START = date(2025, 8, 1)


@dataclass(frozen=True)
class TrainingReport:
    weather: str | None
    features: list[str]
    holdout_start: str
    holdout_end: str
    holdout_hours: int
    summary: dict[str, Any]


def fit_final(y: pd.Series, weather: WeatherStore | None = None) -> tuple[Any, list[str]]:
    """Fit on every observed hour: the served model must not ignore the latest data.

    With weather, the hours whose observed weather is not published yet get the forecast that
    was known at their issue time, as in the backtest.
    """
    observed = y.dropna()
    targets = pd.DatetimeIndex(observed.index)
    features = build_features(y, targets)
    if weather is not None:
        observed_weather, forecast_weather = weather.aligned(targets)
        now = pd.Timestamp.now(tz="UTC")
        known = training_values(observed_weather, forecast_weather, now)
        features = features.join(weather_features(known))
    return new_model().fit(features, observed), list(features.columns)


def train(settings: Settings) -> TrainingReport:
    """Train with weather when `wattcast ingest weather` has been run, without it otherwise."""
    with storage.connect(settings.database_file, read_only=True) as con:
        y = storage.load_series(con)["y"]
    weather = WeatherStore.load(settings.weather_dir)
    if weather is None:
        log.warning("No weather data in %s: training without weather", settings.weather_dir)

    # One origin, never retrained: a plain train/test split on the held-out period.
    holdout = backtest.run(
        y, HOLDOUT_START, every_days=100_000, weather=weather,
        mode="none" if weather is None else "forecast",
    )  # fmt: skip
    summary = summarize(holdout)
    # Interval bounds from the latest held-out errors (until the forecast archive takes over).
    _, calibration = intervals.add_intervals(holdout)
    model, names = fit_final(y, weather)
    weather_source = None if weather is None else FORECAST_MODEL

    bundle = {
        "model": model,
        "features": names,
        "weather": weather_source,
        "calibration": calibration,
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
        weather=weather_source,
        features=names,
        holdout_start=HOLDOUT_START.isoformat(),
        holdout_end=holdout.index.max().isoformat(),
        holdout_hours=len(holdout),
        summary=summary,
    )
