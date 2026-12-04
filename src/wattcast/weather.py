"""Weather inputs from Open-Meteo (CC BY 4.0), averaged over the main cities of Grand Est.

Two sources, chosen so that backtests never use weather the forecaster could not have had:

- observed weather (ERA5 reanalysis, Archive API, about 5 days of delay) to train models;
- archived ECMWF IFS 0.25 deg forecasts (Previous Runs API, from February 2024) to forecast.

The Previous Runs API gives, for each valid hour T, the value forecast 24 h before T
("previous_day1") and 48 h before T ("previous_day2"). At issue time I (12:00 Paris on D-1),
the 24 h-old forecast of hour T exists only if its run, started around T - 24 h, has been
published, which takes several hours. WattCast uses it only when T - 24 h + RUN_DELAY <= I,
and the 48 h-old forecast otherwise. The same rule is applied in production.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from wattcast.config import LOCAL_TZ
from wattcast.features import issue_times

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
OBSERVED_MODEL = "era5"
FORECAST_MODEL = "ecmwf_ifs025"
FORECASTS_START = date(2024, 2, 4)  # first day with archived ecmwf_ifs025 forecasts
RUN_DELAY = pd.Timedelta(hours=8)  # conservative publication delay of a forecast run
OBSERVED_DELAY = pd.Timedelta(days=6)
RATE_LIMIT_WAIT_S = 65  # ERA5 reaches the Archive API about 5 days late

VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
)


@dataclass(frozen=True)
class City:
    name: str
    latitude: float
    longitude: float
    weight: float  # approximate municipal population, in thousands of inhabitants


# Five largest cities of Grand Est; weights are rounded populations (approximate).
CITIES: tuple[City, ...] = (
    City("Strasbourg", 48.5734, 7.7521, 291),
    City("Reims", 49.2583, 4.0317, 180),
    City("Metz", 49.1193, 6.1757, 120),
    City("Mulhouse", 47.7508, 7.3359, 109),
    City("Nancy", 48.6921, 6.1844, 104),
)


def _request(url: str, params: dict[str, Any], attempts: int = 4) -> list[dict[str, Any]]:
    """GET with a wait on HTTP 429: the free API counts long multi-city requests as many calls
    and limits them per minute."""
    for attempt in range(1, attempts + 1):
        response = requests.get(url, params=params, timeout=300)
        if response.status_code != 429 or attempt == attempts:
            break
        log.info("Open-Meteo rate limit reached, waiting %d s", RATE_LIMIT_WAIT_S)
        time.sleep(RATE_LIMIT_WAIT_S)
    response.raise_for_status()
    payload = response.json()
    results: list[dict[str, Any]] = payload if isinstance(payload, list) else [payload]
    return results


def _weighted(results: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    """Population-weighted average over the cities, ignoring a city where a value is missing."""
    weights = np.array([city.weight for city in CITIES], dtype=float)
    index = pd.DatetimeIndex(pd.to_datetime(results[0]["hourly"]["time"])).tz_localize("UTC")
    out = {}
    for column in columns:
        stack = np.array([r["hourly"][column] for r in results], dtype=float)  # cities x hours
        mask = ~np.isnan(stack)
        total = (np.where(mask, stack, 0.0) * weights[:, None]).sum(axis=0)
        weight = (mask * weights[:, None]).sum(axis=0)
        out[column] = np.where(weight > 0, total / np.where(weight > 0, weight, 1), np.nan)
    return pd.DataFrame(out, index=index)


def _locations() -> dict[str, str]:
    return {
        "latitude": ",".join(str(city.latitude) for city in CITIES),
        "longitude": ",".join(str(city.longitude) for city in CITIES),
    }


def fetch_observed(start: date, end: date) -> pd.DataFrame:
    """Hourly observed (ERA5) regional weather, one request per calendar year."""
    frames = []
    for year in range(start.year, end.year + 1):
        first, last = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        params = {
            **_locations(), "hourly": ",".join(VARIABLES), "models": OBSERVED_MODEL,
            "start_date": first.isoformat(), "end_date": last.isoformat(), "timezone": "GMT",
        }  # fmt: skip
        frames.append(_weighted(_request(ARCHIVE_URL, params), list(VARIABLES)))
        log.info("observed weather %s: %d hours", year, len(frames[-1]))
    return pd.concat(frames).dropna(how="all")


def forecast_columns() -> list[str]:
    return [f"{v}_previous_day{n}" for v in VARIABLES for n in (1, 2)]


def fetch_forecasts(start: date, end: date) -> pd.DataFrame:
    """Archived forecasts made 24 h and 48 h before each valid hour (ECMWF IFS 0.25 deg)."""
    params = {
        **_locations(), "hourly": ",".join(forecast_columns()), "models": FORECAST_MODEL,
        "start_date": max(start, FORECASTS_START).isoformat(), "end_date": end.isoformat(),
        "timezone": "GMT",
    }  # fmt: skip
    return _weighted(_request(PREVIOUS_RUNS_URL, params), forecast_columns()).dropna(how="all")


def as_known_at_issue(
    forecasts: pd.DataFrame, targets: pd.DatetimeIndex, issues: pd.DatetimeIndex
) -> pd.DataFrame:
    """Per target hour, the newest archived forecast whose run was published by issue time."""
    rows = forecasts.reindex(targets)
    day1_ready = np.asarray(targets - pd.Timedelta(hours=24) + RUN_DELAY <= issues)
    out = pd.DataFrame(index=targets)
    for variable in VARIABLES:
        day1 = rows[f"{variable}_previous_day1"].to_numpy(dtype=float)
        day2 = rows[f"{variable}_previous_day2"].to_numpy(dtype=float)
        out[variable] = np.where(day1_ready, day1, day2)
    return out


def training_values(
    observed: pd.DataFrame, forecast: pd.DataFrame, issued_at: pd.Timestamp
) -> pd.DataFrame:
    """Weather to train on at `issued_at`: observed where already published, else forecast.

    Both frames hold VARIABLES on the same index; `forecast` is what was known at each hour's
    own issue time (see as_known_at_issue), so the latest training days stay leak-free.
    """
    published = np.asarray(observed.index < issued_at - OBSERVED_DELAY)[:, None]
    values = np.where(published, observed.to_numpy(), forecast[observed.columns].to_numpy())
    return pd.DataFrame(values, index=observed.index, columns=observed.columns)


def weather_features(values: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from hourly weather values aligned on the target hours."""
    local_day = pd.Index(pd.DatetimeIndex(values.index).tz_convert(LOCAL_TZ).date)
    temperature = values["temperature_2m"]
    daily_mean = temperature.groupby(local_day).transform("mean")
    return pd.DataFrame(
        {
            "temperature": temperature,
            "temperature_day_mean": daily_mean,
            "heating_degrees": (15.0 - daily_mean).clip(lower=0.0),
            "cooling_degrees": (temperature - 22.0).clip(lower=0.0),
            "solar_radiation": values["shortwave_radiation"],
            "cloud_cover": values["cloud_cover"],
            "wind_speed": values["wind_speed_10m"],
        },
        index=values.index,
    )


@dataclass(frozen=True)
class WeatherStore:
    """Raw hourly weather: observed VARIABLES, and archived forecasts (forecast_columns)."""

    observed: pd.DataFrame
    forecasts: pd.DataFrame

    @classmethod
    def load(cls, folder: Path) -> WeatherStore | None:
        observed, forecasts = folder / "observed.parquet", folder / "forecasts.parquet"
        if not (observed.exists() and forecasts.exists()):
            return None
        return cls(pd.read_parquet(observed), pd.read_parquet(forecasts))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.observed.to_parquet(folder / "observed.parquet")
        self.forecasts.to_parquet(folder / "forecasts.parquet")

    def aligned(self, targets: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Observed values, and the forecast known at each target's issue time."""
        observed = self.observed.reindex(targets)[list(VARIABLES)]
        forecast = as_known_at_issue(self.forecasts, targets, issue_times(targets))
        return observed, forecast


def _merge(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Append new rows; overlapping hours take the new values (recent data gets revised)."""
    if old is None or old.empty:
        return new
    merged = pd.concat([old, new])
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def _resume(old: pd.DataFrame | None, first: date, back_days: int) -> date:
    if old is None or old.empty:
        return first
    resume: date = (pd.Timestamp(old.index.max()) - pd.Timedelta(days=back_days)).date()
    return resume


def update_store(folder: Path, today: date | None = None) -> WeatherStore:
    """Download what is missing, re-reading the last few days of each source."""
    end = today or pd.Timestamp.now(tz="UTC").date()
    current = WeatherStore.load(folder)
    old_observed = current.observed if current else None
    old_forecasts = current.forecasts if current else None

    observed = fetch_observed(_resume(old_observed, date(2013, 1, 1), 7), end)
    # Previous Runs also serves upcoming hours (from the latest runs): take two days ahead.
    forecasts = fetch_forecasts(
        _resume(old_forecasts, FORECASTS_START, 3), end + pd.Timedelta(days=2)
    )
    store = WeatherStore(_merge(old_observed, observed), _merge(old_forecasts, forecasts))
    store.save(folder)
    return store
