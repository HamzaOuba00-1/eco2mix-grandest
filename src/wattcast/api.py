"""WattCast HTTP API.

Run locally: uvicorn wattcast.api:app --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated, Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import wattcast
from wattcast import storage
from wattcast.config import get_settings
from wattcast.forecasting import forecast_day, latest_target_day
from wattcast.weather import WeatherStore

STATE: dict[str, Any] = {}


class Point(BaseModel):
    timestamp: datetime = Field(description="Start of the hour, UTC")
    consumption_mw: float


class ForecastPoint(BaseModel):
    timestamp: datetime = Field(description="Start of the hour, UTC")
    forecast_mw: float
    lower_80_mw: float | None = Field(None, description="80 % prediction interval, low bound")
    upper_80_mw: float | None = Field(None, description="80 % prediction interval, high bound")
    lower_95_mw: float | None = Field(None, description="95 % prediction interval, low bound")
    upper_95_mw: float | None = Field(None, description="95 % prediction interval, high bound")
    actual_mw: float | None = Field(description="Observed value, once available")


class Forecast(BaseModel):
    target_day: date = Field(description="Local (Europe/Paris) day covered by the forecast")
    issued_at: datetime = Field(description="Issue time: 12:00 Europe/Paris the day before, UTC")
    data_cutoff: datetime = Field(description="Start of the newest hour the forecast may use")
    complete_inputs: bool = Field(description="False if data was missing at issue time")
    model_trained_at: str | None
    points: list[ForecastPoint]


class Health(BaseModel):
    status: str = Field(description="'ok' or 'stale'")
    model_loaded: bool
    last_observation: datetime
    data_age_hours: float
    max_data_age_hours: float
    hours_in_database: int


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup."""
    model_file = get_settings().model_file
    if not model_file.exists():
        raise RuntimeError(f"{model_file} not found. Run: wattcast train")
    STATE.update(joblib.load(model_file))
    yield
    STATE.clear()


app = FastAPI(
    title="WattCast API",
    description=(
        "Hourly electricity consumption forecasts for the Grand Est region (France), "
        "built on RTE eCO2mix open data. Not affiliated with RTE."
    ),
    version=wattcast.__version__,
    lifespan=lifespan,
)


def load_series() -> pd.DataFrame:
    with storage.connect(get_settings().database_file, read_only=True) as con:
        return storage.load_series(con)


def data_age_hours(last: pd.Timestamp) -> float:
    """Hours between the end of the last observed hour and now."""
    end = last + pd.Timedelta(hours=1)
    return round((pd.Timestamp.now(tz="UTC") - end).total_seconds() / 3600, 1)


@app.get("/health", response_model=Health, responses={503: {"model": Health}})
def health() -> Any:
    """Service health: 200 only if the model is loaded and the data is fresh, 503 otherwise."""
    try:
        frame = load_series()
    except Exception as error:  # the database itself is unreachable
        raise HTTPException(503, f"Database unavailable: {error}") from error

    observed = frame[frame["y"].notna()]
    last = pd.Timestamp(observed.index.max())
    age = data_age_hours(last)
    limit = get_settings().max_data_age_hours
    body = Health(
        status="ok" if age <= limit else "stale",
        model_loaded=bool(STATE),
        last_observation=last.to_pydatetime(),
        data_age_hours=age,
        max_data_age_hours=limit,
        hours_in_database=len(observed),
    )
    healthy = body.status == "ok" and body.model_loaded
    return JSONResponse(body.model_dump(mode="json"), status_code=200 if healthy else 503)


def interval_fields(bounds: pd.DataFrame | None, ts: pd.Timestamp) -> dict[str, float]:
    """lower_80_mw ... upper_95_mw of one hour, or nothing when the model has no calibration."""
    if bounds is None:
        return {}
    row = bounds.loc[ts].to_numpy(dtype=float)
    return {f"{name}_mw": round(float(v), 1) for name, v in zip(bounds.columns, row, strict=True)}


@app.get("/forecast", response_model=Forecast)
def forecast(
    day: Annotated[
        date | None, Query(description="Local day; default: the latest issued forecast")
    ] = None,
) -> Forecast:
    """Day-ahead forecast of every hour of a local day, issued the day before at 12:00.

    Past days are recomputed with the data known at their issue time, next to the actuals.
    """
    if not STATE:
        raise HTTPException(503, "Model not loaded")
    latest = latest_target_day(pd.Timestamp.now(tz="UTC"))
    target = day or latest
    if target > latest:
        raise HTTPException(404, f"The forecast for {target} is issued on the day before at 12:00")
    y = load_series()["y"]
    result = forecast_day(y, STATE, target, WeatherStore.load(get_settings().weather_dir))
    actual = y.reindex(result.values.index)
    return Forecast(
        target_day=result.target_day,
        issued_at=result.issued_at.to_pydatetime(),
        data_cutoff=result.data_cutoff.to_pydatetime(),
        complete_inputs=result.complete_inputs,
        model_trained_at=STATE.get("metadata", {}).get("trained_at"),
        points=[
            ForecastPoint(
                timestamp=ts.to_pydatetime(),
                forecast_mw=round(float(value), 1),
                actual_mw=None if pd.isna(real) else float(real),
                **interval_fields(result.bounds, ts),
            )
            for ts, value, real in zip(
                pd.DatetimeIndex(result.values.index),
                result.values.to_numpy(),
                actual.to_numpy(),
                strict=True,
            )
        ],
    )


@app.get("/history", response_model=list[Point])
def history(
    hours: int = Query(168, ge=1, le=8760, description="Number of most recent hours"),
) -> list[Point]:
    """Most recent observed hours."""
    observed = load_series()["y"].dropna().tail(hours)
    return [
        Point(timestamp=ts.to_pydatetime(), consumption_mw=float(v))
        for ts, v in zip(pd.DatetimeIndex(observed.index), observed.to_numpy(), strict=True)
    ]
