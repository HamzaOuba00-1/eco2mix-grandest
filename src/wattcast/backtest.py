"""Rolling-origin backtest of the day-ahead forecast, with periodic retraining.

For each origin day O (every `retrain_every_days` days from `start`), the model is trained on
target days up to O-2 included and then forecasts days O to O + retrain_every_days - 1, each
issued the day before at 12:00. Day O-1 is excluded from training because at the first issue
time (O-1, 12:00) its afternoon is not known yet: training on it would leak.

Weather modes: "none"; "forecast" (test hours get the weather forecast known at their issue
time; training hours get observed weather where it was already published at the origin's
issue time, the forecast otherwise); "observed" (observed weather everywhere: an upper bound
that no real forecast can reach, used to measure the cost of weather forecast errors).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Literal

import pandas as pd

from wattcast.evaluation import baselines, climatology_profile
from wattcast.features import build_features, issue_times, local_day_hours, target_days
from wattcast.modeling import new_model
from wattcast.weather import WeatherStore, training_values, weather_features

WeatherMode = Literal["none", "forecast", "observed"]

log = logging.getLogger(__name__)


def origins(start: date, end: date, every_days: int) -> list[date]:
    out, current = [], start
    while current <= end:
        out.append(current)
        current += timedelta(days=every_days)
    return out


def run(
    y: pd.Series,
    start: date,
    end: date | None = None,
    every_days: int = 7,
    weather: WeatherStore | None = None,
    mode: WeatherMode = "none",
) -> pd.DataFrame:
    """Forecasts for every hour of local days start..end, with y, baselines and metadata.

    y: hourly consumption on a complete UTC grid (missing hours as NaN).
    """
    if (mode == "none") != (weather is None):
        raise ValueError("weather is required by the 'forecast' and 'observed' modes only")
    observed = y.dropna()
    all_targets = pd.DatetimeIndex(observed.index)
    days = target_days(all_targets)
    last_day = days.max() if end is None else min(end, days.max())
    features = build_features(y, all_targets)
    if weather is not None:
        observed_weather, forecast_weather = weather.aligned(all_targets)
        test_weather = weather_features(
            observed_weather if mode == "observed" else forecast_weather
        )

    chunks = []
    for origin in origins(start, last_day, every_days):
        stop = min(origin + timedelta(days=every_days - 1), last_day)
        train_mask = days <= origin - timedelta(days=2)
        test_mask = (days >= origin) & (days <= stop)
        if not train_mask.any() or not test_mask.any():
            continue

        train_x, test_x = features[train_mask], features[test_mask]
        if weather is not None:
            issued = issue_times(local_day_hours(pd.Timestamp(origin))[:1])[0]
            known = (
                observed_weather
                if mode == "observed"
                else training_values(observed_weather, forecast_weather, issued)
            )
            train_x = train_x.join(weather_features(known)[train_mask])
            test_x = test_x.join(test_weather[test_mask])

        model = new_model().fit(train_x, observed[train_mask])
        test_index = all_targets[test_mask]
        profile = climatology_profile(observed[train_mask])
        chunk = baselines(y, test_index, profile)
        chunk.insert(0, "model", model.predict(test_x))
        chunk.insert(0, "y", observed[test_mask].to_numpy())
        chunk["horizon_hours"] = features.loc[test_mask, "horizon_hours"].to_numpy()
        chunk["issue_time"] = issue_times(test_index)
        chunk["origin"] = pd.Timestamp(origin)
        chunks.append(chunk)
        log.info("origin %s: trained on %d h, forecast %d h", origin, train_mask.sum(), len(chunk))

    if not chunks:
        raise ValueError(f"No complete day to evaluate between {start} and {last_day}")
    return pd.concat(chunks)
