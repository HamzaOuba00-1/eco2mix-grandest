"""Produce the current day-ahead forecast exactly as it is evaluated in backtests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from wattcast import intervals
from wattcast.config import LOCAL_TZ
from wattcast.features import (
    ISSUE_HOUR_LOCAL,
    build_features,
    issue_times,
    last_known_hours,
    local_day_hours,
)
from wattcast.weather import VARIABLES, WeatherStore, as_known_at_issue, weather_features


@dataclass(frozen=True)
class DayAheadForecast:
    target_day: date
    issued_at: pd.Timestamp  # UTC
    data_cutoff: pd.Timestamp  # start of the last hour the forecast may use, UTC
    last_observation: pd.Timestamp  # start of the last hour actually available, UTC
    values: pd.Series  # forecast MW, indexed by UTC hour
    missing_weather_hours: int = 0  # hours without a weather forecast (model with weather only)
    bounds: pd.DataFrame | None = None  # lower_80, upper_80, lower_95, upper_95 (MW)
    weather_inputs: pd.DataFrame | None = None  # weather forecast used, per hour

    @property
    def complete_inputs(self) -> bool:
        """False when data was missing at issue time (the forecast is then degraded)."""
        return self.last_observation >= self.data_cutoff and self.missing_weather_hours == 0


def latest_target_day(now: pd.Timestamp) -> date:
    """Day covered by the most recent forecast: tomorrow after 12:00 local, today before."""
    local = now.tz_convert(LOCAL_TZ)
    offset = 1 if local.hour >= ISSUE_HOUR_LOCAL else 0
    return (local + pd.Timedelta(days=offset)).date()


def forecast_day(
    y: pd.Series, bundle: dict[str, Any], day: date, weather: WeatherStore | None = None
) -> DayAheadForecast:
    """Forecast every hour of local `day`, using only data known at its issue time.

    A model trained with weather gets the weather forecast known at issue time; hours without
    one are predicted anyway (the model accepts missing values) and reported as degraded.
    """
    targets = local_day_hours(pd.Timestamp(day))
    issued = issue_times(targets[:1])[0]
    cutoff = last_known_hours(pd.DatetimeIndex([issued]))[0]
    known = y.loc[:cutoff]
    features = build_features(known, targets)
    missing = 0
    forecast: pd.DataFrame | None = None
    if bundle.get("weather"):
        if weather is None:
            forecast = pd.DataFrame(np.nan, index=targets, columns=list(VARIABLES))
        else:
            forecast = as_known_at_issue(weather.forecasts, targets, issue_times(targets))
        missing = int(forecast.isna().any(axis=1).sum())
        features = features.join(weather_features(forecast))
    features = features[bundle["features"]]
    values = pd.Series(bundle["model"].predict(features), index=targets, name="forecast_mw")
    calibration = bundle.get("calibration")
    bounds = (
        None
        if calibration is None
        else intervals.apply(values, features["horizon_hours"], calibration)
    )
    return DayAheadForecast(
        target_day=day,
        issued_at=issued,
        data_cutoff=cutoff,
        last_observation=pd.Timestamp(known.dropna().index.max()),
        values=values,
        missing_weather_hours=missing,
        bounds=bounds,
        weather_inputs=forecast,
    )
