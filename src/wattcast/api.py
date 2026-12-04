"""WattCast HTTP API.

Run locally: uvicorn wattcast.api:app --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import wattcast
from wattcast import storage
from wattcast.config import get_settings
from wattcast.forecasting import forecast_next

STATE: dict[str, Any] = {}


class Point(BaseModel):
    timestamp: datetime = Field(description="Start of the hour, UTC")
    consumption_mw: float


class Forecast(BaseModel):
    generated_at: datetime
    last_observation: datetime
    data_age_hours: float = Field(description="Hours since the end of the last observed hour")
    stale: bool = Field(description="True when the data is older than the freshness threshold")
    horizon_hours: int
    model_trained_at: str | None
    points: list[Point]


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


@app.get("/forecast", response_model=Forecast)
def forecast() -> Forecast:
    """Forecast for the hours that follow the last observation. Check `stale` before use."""
    if not STATE:
        raise HTTPException(503, "Model not loaded")
    frame = load_series()
    values = forecast_next(frame, STATE)
    last = values.index.min() - pd.Timedelta(hours=1)
    age = data_age_hours(last)
    return Forecast(
        generated_at=pd.Timestamp.now(tz="UTC").to_pydatetime(),
        last_observation=last.to_pydatetime(),
        data_age_hours=age,
        stale=age > get_settings().max_data_age_hours,
        horizon_hours=int(STATE["horizon_hours"]),
        model_trained_at=STATE.get("metadata", {}).get("trained_at"),
        points=[
            Point(timestamp=ts.to_pydatetime(), consumption_mw=round(float(v), 1))
            for ts, v in zip(pd.DatetimeIndex(values.index), values.to_numpy(), strict=True)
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
