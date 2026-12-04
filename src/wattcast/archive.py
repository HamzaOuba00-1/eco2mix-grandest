"""Issue the daily forecast: quality checks, then an immutable record in the artifact store.

    forecasts/<target day>.json             the forecast as issued (never overwritten)
    forecasts/rejected/<day>-<time>.json    forecasts that failed the quality checks

Each record has a source: "issued" (published by `wattcast issue`) or "backtest" (days before
the service started, filled from the out-of-sample rolling-origin backtest so that the page
has a history; they are excluded from online monitoring).

The archive is what WattCast actually published: the API serves it, and online monitoring
scores it, instead of recomputing past forecasts with today's model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from wattcast import registry, storage
from wattcast.artifacts import ArtifactStore, open_store, read_json, write_json
from wattcast.config import LOCAL_TZ, Settings
from wattcast.features import local_day_hours
from wattcast.forecasting import DayAheadForecast, forecast_day, latest_target_day
from wattcast.ingest import MAX_PLAUSIBLE_MW as MAX_MW
from wattcast.ingest import MIN_PLAUSIBLE_MW as MIN_MW
from wattcast.weather import WeatherStore

log = logging.getLogger(__name__)

MIN_DAILY_RANGE_MW = 100.0  # a flat forecast means broken inputs


class IssueError(RuntimeError):
    pass


def forecast_key(day: date) -> str:
    return f"forecasts/{day.isoformat()}.json"


def quality_problems(forecast: DayAheadForecast) -> list[str]:
    """Reasons not to publish a forecast; empty when it passes."""
    values = forecast.values
    problems = []
    expected = len(local_day_hours(pd.Timestamp(forecast.target_day)))
    if len(values) != expected:
        problems.append(f"{len(values)} hours instead of {expected}")
    if values.isna().any():
        problems.append(f"{int(values.isna().sum())} missing values")
    if ((values < MIN_MW) | (values > MAX_MW)).any():
        problems.append(f"values outside {MIN_MW:.0f}-{MAX_MW:.0f} MW")
    if values.max() - values.min() < MIN_DAILY_RANGE_MW:
        problems.append(f"daily range below {MIN_DAILY_RANGE_MW:.0f} MW")
    if forecast.bounds is not None:
        b = forecast.bounds
        ordered = (
            (b["lower_95"] <= b["lower_80"])
            & (b["lower_80"] <= values)
            & (values <= b["upper_80"])
            & (b["upper_80"] <= b["upper_95"])
        )
        if not ordered.all():
            problems.append("prediction intervals not nested around the forecast")
    return problems


def to_record(forecast: DayAheadForecast, version: str, issued_at: pd.Timestamp) -> dict[str, Any]:
    points = []
    bounds = None if forecast.bounds is None else forecast.bounds.to_dict("records")
    weather = (
        None if forecast.weather_inputs is None else forecast.weather_inputs.to_dict("records")
    )
    for i, ts in enumerate(pd.DatetimeIndex(forecast.values.index)):
        value = float(forecast.values.iloc[i])
        point: dict[str, Any] = {"timestamp": ts.isoformat(), "forecast_mw": round(value, 1)}
        if bounds is not None:
            point |= {f"{k}_mw": round(float(v), 1) for k, v in bounds[i].items()}
        if weather is not None:
            point["weather"] = {
                str(k): None if pd.isna(v) else round(float(v), 2) for k, v in weather[i].items()
            }
        points.append(point)
    return {
        "target_day": forecast.target_day.isoformat(),
        "issued_at": issued_at.isoformat(timespec="seconds"),
        "nominal_issue_time": forecast.issued_at.isoformat(),
        "data_cutoff": forecast.data_cutoff.isoformat(),
        "last_observation": forecast.last_observation.isoformat(),
        "complete_inputs": forecast.complete_inputs,
        "missing_weather_hours": forecast.missing_weather_hours,
        "model_version": version,
        "source": "issued",
        "points": points,
    }


def read(store: ArtifactStore, day: date) -> dict[str, Any] | None:
    key = forecast_key(day)
    if not store.exists(key):
        return None
    record: dict[str, Any] = read_json(store, key)
    return record


def issued_days(store: ArtifactStore) -> list[date]:
    keys = [k for k in store.list("forecasts/") if k.count("/") == 1 and k.endswith(".json")]
    return [date.fromisoformat(k.removeprefix("forecasts/").removesuffix(".json")) for k in keys]


def backfill(settings: Settings, predictions: pd.DataFrame) -> int:
    """Archive the complete days of a backtest (as written by `wattcast evaluate`).

    Never overwrites a day already in the archive. Returns the number of days written.
    """
    store = open_store(settings.artifacts_uri)
    local_days = pd.DatetimeIndex(predictions.index).tz_convert(LOCAL_TZ).date
    written = 0
    for day in sorted(set(local_days)):
        rows = predictions[local_days == day]
        hours = local_day_hours(pd.Timestamp(day))
        if len(rows) != len(hours) or not rows.index.equals(hours):
            continue  # incomplete day
        issue_time = pd.Timestamp(rows["issue_time"].iloc[0])
        trained_until = (pd.Timestamp(rows["origin"].iloc[0]) - pd.Timedelta(days=2)).date()
        points = []
        for ts, row in zip(hours, rows.to_dict("records"), strict=True):
            point: dict[str, Any] = {
                "timestamp": ts.isoformat(),
                "forecast_mw": round(float(row["model"]), 1),
            }
            for name in ("lower_80", "upper_80", "lower_95", "upper_95"):
                if name in row and pd.notna(row[name]):
                    point[f"{name}_mw"] = round(float(row[name]), 1)
            points.append(point)
        record = {
            "target_day": str(day),
            "issued_at": issue_time.isoformat(),
            "nominal_issue_time": issue_time.isoformat(),
            "data_cutoff": (issue_time - pd.Timedelta(hours=2)).isoformat(),
            "last_observation": (issue_time - pd.Timedelta(hours=2)).isoformat(),
            "complete_inputs": True,
            "missing_weather_hours": 0,
            "model_version": f"backtest, trained up to {trained_until}",
            "source": "backtest",
            "points": points,
        }
        written += write_json(store, forecast_key(day), record, if_absent=True)
    return written


@dataclass(frozen=True)
class IssueResult:
    target_day: str
    status: str  # "issued" or "already issued"
    model_version: str
    complete_inputs: bool


def issue(settings: Settings, now: pd.Timestamp | None = None) -> IssueResult:
    """Issue the forecast of the latest target day with the champion, once."""
    now = now or pd.Timestamp.now(tz="UTC")
    store = open_store(settings.artifacts_uri)
    day = latest_target_day(now)
    existing = read(store, day)
    if existing is not None:
        return IssueResult(
            day.isoformat(),
            "already issued",
            existing["model_version"],
            existing["complete_inputs"],
        )

    pointer = registry.champion(store)
    if pointer is None:
        raise IssueError("No champion model: run `wattcast train` first")
    bundle = registry.load(store, pointer["version"])
    with storage.connect(settings.database_file, read_only=True) as con:
        y = storage.load_series(con)["y"]
    forecast = forecast_day(y, bundle, day, WeatherStore.load(settings.weather_dir))
    record = to_record(forecast, pointer["version"], now)

    problems = quality_problems(forecast)
    if problems:
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        write_json(store, f"forecasts/rejected/{day}-{stamp}.json", record | {"qc": problems})
        raise IssueError(f"Forecast for {day} rejected: {'; '.join(problems)}")
    if not write_json(store, forecast_key(day), record, if_absent=True):
        return IssueResult(day.isoformat(), "already issued", pointer["version"], True)
    if not forecast.complete_inputs:
        log.warning("Forecast for %s issued with incomplete inputs", day)
    return IssueResult(day.isoformat(), "issued", pointer["version"], forecast.complete_inputs)
