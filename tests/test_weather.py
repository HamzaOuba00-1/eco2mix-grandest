from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import requests

from tests.conftest import fill_database, hourly_frame
from wattcast import backtest, modeling, training, weather
from wattcast.config import Settings
from wattcast.features import issue_times, local_day_hours
from wattcast.forecasting import forecast_day
from wattcast.weather import (
    CITIES,
    VARIABLES,
    WeatherStore,
    as_known_at_issue,
    forecast_columns,
    training_values,
    weather_features,
)

HOUR = pd.Timedelta(hours=1)


def fake_store(start: str, hours: int) -> WeatherStore:
    """Observed weather, and forecasts that differ from it (day1 = obs + 1, day2 = obs + 2)."""
    index = pd.date_range(start, periods=hours, freq="1h", tz="UTC")
    t = np.arange(hours)
    observed = pd.DataFrame(
        {
            "temperature_2m": 10 + 8 * np.sin(2 * np.pi * t / 24),
            "shortwave_radiation": np.clip(400 * np.sin(2 * np.pi * t / 24), 0, None),
            "cloud_cover": np.full(hours, 50.0),
            "wind_speed_10m": np.full(hours, 12.0),
        },
        index=index,
    )
    forecasts = pd.DataFrame(index=index)
    for variable in VARIABLES:
        forecasts[f"{variable}_previous_day1"] = observed[variable] + 1
        forecasts[f"{variable}_previous_day2"] = observed[variable] + 2
    return WeatherStore(observed, forecasts)


def test_a_forecast_is_used_only_once_its_run_is_published() -> None:
    """At D-1 12:00 Paris, the 24 h-old forecast exists for the first hours of D only."""
    day = local_day_hours(pd.Timestamp("2026-01-15"))  # winter: UTC+1, issue at 11:00 UTC
    store = fake_store("2026-01-10", 24 * 10)
    known = as_known_at_issue(store.forecasts, day, issue_times(day))
    expected_day1 = day - 24 * HOUR + weather.RUN_DELAY <= issue_times(day)
    assert expected_day1.sum() == 5  # 23:00 to 03:00 UTC (runs started by 03:00 UTC on D-1)
    shift = known["temperature_2m"] - store.observed["temperature_2m"].reindex(day)
    assert np.allclose(shift[expected_day1], 1)
    assert np.allclose(shift[~expected_day1], 2)


def test_training_uses_observed_weather_only_once_published() -> None:
    store = fake_store("2026-01-01", 24 * 30)
    targets = pd.DatetimeIndex(store.observed.index)
    observed, forecast = store.aligned(targets)
    issued = pd.Timestamp("2026-01-25 11:00", tz="UTC")
    values = training_values(observed, forecast, issued)
    published = targets < issued - weather.OBSERVED_DELAY
    assert values[published].equals(observed[published])
    assert (
        values.loc[~published, "temperature_2m"] > observed.loc[~published, "temperature_2m"]
    ).all()


def test_weather_features_use_the_local_day_mean() -> None:
    store = fake_store("2026-01-01", 24 * 5)
    day = local_day_hours(pd.Timestamp("2026-01-02"))
    features = weather_features(store.observed.reindex(day))
    assert features["temperature_day_mean"].nunique() == 1
    mean = store.observed["temperature_2m"].reindex(day).mean()
    assert features["heating_degrees"].iloc[0] == pytest.approx(max(15 - mean, 0))
    assert list(features.columns) == [
        "temperature", "temperature_day_mean", "heating_degrees", "cooling_degrees",
        "solar_radiation", "cloud_cover", "wind_speed",
    ]  # fmt: skip


def test_city_average_skips_missing_values() -> None:
    times = ["2026-01-01T00:00", "2026-01-01T01:00"]
    first_city = {"time": times, "temperature_2m": [0.0, None]}
    others = {"time": times, "temperature_2m": [10.0, 10.0]}
    results: list[dict[str, Any]] = [{"hourly": first_city}] + [
        {"hourly": others} for _ in CITIES[1:]
    ]
    frame = weather._weighted(results, ["temperature_2m"])
    total = sum(city.weight for city in CITIES)
    assert frame.iloc[0, 0] == pytest.approx(10 * (total - CITIES[0].weight) / total)
    assert frame.iloc[1, 0] == pytest.approx(10.0)  # Strasbourg missing: average of the others


class FakeOpenMeteo:
    """Answers both Open-Meteo APIs with constant values and records the requested periods."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.rate_limited_once = False

    def __call__(self, url: str, params: dict[str, Any], timeout: int) -> Any:
        if not self.rate_limited_once:
            self.rate_limited_once = True
            return FakeResponse(429, {})
        self.calls.append((url, params["start_date"], params["end_date"]))
        times = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="1h")
        hourly: dict[str, list[Any]] = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
        for column in params["hourly"].split(","):
            hourly[column] = [1.0] * len(times)
        return FakeResponse(200, [{"hourly": hourly} for _ in CITIES])


class FakeResponse:
    def __init__(self, status: int, payload: Any) -> None:
        self.status_code, self.payload = status, payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self) -> Any:
        return self.payload


def test_update_store_downloads_then_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FakeOpenMeteo()
    monkeypatch.setattr(requests, "get", api)
    monkeypatch.setattr(weather, "RATE_LIMIT_WAIT_S", 0)
    monkeypatch.setattr(weather, "FORECASTS_START", date(2026, 1, 1))

    first = weather.update_store(tmp_path, today=date(2026, 1, 20))
    assert first.observed.index.min() == pd.Timestamp("2013-01-01", tz="UTC")
    assert first.forecasts.index.max() == pd.Timestamp("2026-01-22 23:00", tz="UTC")
    assert list(first.forecasts.columns) == forecast_columns()

    api.calls.clear()
    second = weather.update_store(tmp_path, today=date(2026, 1, 25))
    assert [(c[1], c[2]) for c in api.calls] == [
        ("2026-01-13", "2026-01-25"),  # observed: the last 7 days are read again
        ("2026-01-19", "2026-01-27"),  # forecasts: the last 3 days are read again
    ]
    assert second.observed.index.is_unique
    assert WeatherStore.load(tmp_path) is not None


@pytest.mark.parametrize("mode", ["forecast", "observed"])
def test_backtest_with_weather_adds_its_features(
    mode: backtest.WeatherMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    y = hourly_frame("2025-01-01", 24 * 70)["y"]
    store = fake_store("2024-12-01", 24 * 110)
    columns: list[list[str]] = []
    real_fit = modeling.new_model

    def spy() -> Any:
        model = real_fit()
        fit = model.fit

        def recording_fit(features: pd.DataFrame, target: pd.Series) -> Any:
            columns.append(list(features.columns))
            return fit(features, target)

        model.fit = recording_fit
        return model

    monkeypatch.setattr(backtest, "new_model", spy)
    predictions = backtest.run(y, date(2025, 2, 20), every_days=14, weather=store, mode=mode)
    assert predictions["model"].notna().all()
    assert all("heating_degrees" in names for names in columns)


def test_backtest_rejects_a_mode_without_weather() -> None:
    y = hourly_frame("2025-01-01", 24 * 40)["y"]
    with pytest.raises(ValueError, match="weather"):
        backtest.run(y, date(2025, 2, 1), mode="forecast")


def test_a_model_trained_with_weather_needs_the_weather_forecast(settings: Settings) -> None:
    frame = hourly_frame("2025-05-01", 24 * 150)
    fill_database(settings, frame)
    fake_store("2025-04-01", 24 * 190).save(settings.weather_dir)
    report = training.train(settings)
    assert report.weather == weather.FORECAST_MODEL
    assert "heating_degrees" in report.features
    bundle = joblib.load(settings.model_file)

    day = frame.index[-1].tz_convert("Europe/Paris").date()
    with_weather = forecast_day(frame["y"], bundle, day, WeatherStore.load(settings.weather_dir))
    assert with_weather.complete_inputs
    without = forecast_day(frame["y"], bundle, day)
    assert without.missing_weather_hours == 24
    assert not without.complete_inputs
    assert without.values.notna().all()
