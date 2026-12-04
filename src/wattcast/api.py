"""WattCast HTTP API.

Run locally: uvicorn wattcast.api:app --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import wattcast
from wattcast import archive, datasync, registry, storage
from wattcast.artifacts import open_store, read_json
from wattcast.config import get_settings
from wattcast.forecasting import forecast_day, latest_target_day
from wattcast.monitoring import MONITORING
from wattcast.weather import WeatherStore

STATE: dict[str, Any] = {}
WEB_DIR = Path(__file__).parent / "web"
DATA: dict[str, Any] = {}
DATA_CHECK_SECONDS = 300  # new data from the hourly job is picked up within 5 minutes
CHAMPION_CHECK_SECONDS = 300  # a promotion or rollback is picked up within 5 minutes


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
    model_version: str
    source: str = Field(
        description="'issued': as published that day; 'backtest': out-of-sample backtest "
        "forecast (days before the service started); 'recomputed': computed now by the "
        "current model with the data known at issue time (that model may have been trained "
        "on that day)"
    )
    points: list[ForecastPoint]


class Health(BaseModel):
    status: str = Field(description="'ok' or 'stale'")
    model_loaded: bool
    last_observation: datetime
    data_age_hours: float
    max_data_age_hours: float
    hours_in_database: int


def champion_bundle() -> dict[str, Any]:
    """The champion model, reloaded when the champion pointer changes."""
    now = pd.Timestamp.now(tz="UTC")
    if STATE and (now - STATE["checked_at"]).total_seconds() < CHAMPION_CHECK_SECONDS:
        return dict(STATE["bundle"])
    store = open_store(get_settings().artifacts_uri)
    pointer = registry.champion(store)
    if pointer is None:
        raise RuntimeError("No champion model in the artifact store. Run: wattcast train")
    if STATE.get("version") != pointer["version"]:
        STATE["bundle"] = registry.load(store, pointer["version"])
        STATE["version"] = pointer["version"]
    STATE["checked_at"] = now
    return dict(STATE["bundle"])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the champion model (and the data, in production) at startup: no model, no service."""
    refresh_data()
    champion_bundle()
    yield
    STATE.clear()
    DATA.clear()


app = FastAPI(
    title="WattCast API",
    description=(
        "Hourly electricity consumption forecasts for the Grand Est region (France), "
        "built on RTE eCO2mix open data. Not affiliated with RTE."
    ),
    version=wattcast.__version__,
    lifespan=lifespan,
)


def refresh_data() -> None:
    """With WATTCAST_SYNC_DATA=1, download the data again when the scheduled job updated it."""
    settings = get_settings()
    if not settings.sync_data:
        return
    now = pd.Timestamp.now(tz="UTC")
    checked = DATA.get("checked_at")
    if checked is not None and (now - checked).total_seconds() < DATA_CHECK_SECONDS:
        return
    store = open_store(settings.artifacts_uri)
    remote = datasync.remote_version(store)
    if remote is not None and remote != DATA.get("version"):
        DATA["version"] = datasync.pull(settings, store)
    DATA["checked_at"] = now


def load_series() -> pd.DataFrame:
    refresh_data()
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
        model_loaded=bool(STATE.get("bundle")),
        last_observation=last.to_pydatetime(),
        data_age_hours=age,
        max_data_age_hours=limit,
        hours_in_database=len(observed),
    )
    healthy = body.status == "ok" and body.model_loaded
    return JSONResponse(body.model_dump(mode="json"), status_code=200 if healthy else 503)


@app.get("/forecast", response_model=Forecast)
def forecast(
    day: Annotated[
        date | None, Query(description="Local day; default: the latest issued forecast")
    ] = None,
) -> Forecast:
    """Day-ahead forecast of every hour of a local day, issued the day before at 12:00.

    Served as archived when it was issued; otherwise recomputed with the data known at its
    issue time. Actuals are added once known.
    """
    bundle = champion_bundle()
    latest = latest_target_day(pd.Timestamp.now(tz="UTC"))
    target = day or latest
    if target > latest:
        raise HTTPException(404, f"The forecast for {target} is issued on the day before at 12:00")
    settings = get_settings()
    y = load_series()["y"]
    record = archive.read(open_store(settings.artifacts_uri), target)
    source = "recomputed" if record is None else str(record.get("source", "issued"))
    if record is None:
        result = forecast_day(y, bundle, target, WeatherStore.load(settings.weather_dir))
        record = archive.to_record(result, bundle["version"], pd.Timestamp.now(tz="UTC"))
    points = []
    for point in record["points"]:
        ts = pd.Timestamp(point["timestamp"])
        actual = y.get(ts)
        fields = {k: v for k, v in point.items() if k in ForecastPoint.model_fields}
        fields["actual_mw"] = None if actual is None or pd.isna(actual) else float(actual)
        points.append(ForecastPoint(**fields))
    return Forecast(
        target_day=date.fromisoformat(record["target_day"]),
        issued_at=pd.Timestamp(record["nominal_issue_time"]).to_pydatetime(),
        data_cutoff=pd.Timestamp(record["data_cutoff"]).to_pydatetime(),
        complete_inputs=record["complete_inputs"],
        model_version=record["model_version"],
        source=source,
        points=points,
    )


@app.get("/monitoring")
def monitoring() -> Any:
    """Online scores of the forecasts actually issued (written by `wattcast monitor`)."""
    store = open_store(get_settings().artifacts_uri)
    if not store.exists(MONITORING):
        raise HTTPException(404, "No monitoring results yet")
    return read_json(store, MONITORING)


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


@app.get("/model")
def model() -> dict[str, Any]:
    """The champion model: version, training data and held-out scores."""
    bundle = champion_bundle()
    meta = bundle["metadata"]
    store = open_store(get_settings().artifacts_uri)
    pointer = registry.champion(store) or {}
    return {
        "version": bundle["version"],
        "champion_since": pointer.get("since"),
        "trained_at": meta["trained_at"],
        "data_start": meta["data_start"],
        "data_end": meta["data_end"],
        "weather": bundle.get("weather"),
        "holdout_start": meta["holdout"]["start"],
        "holdout_mae_mw": round(meta["holdout"]["overall"]["model"]["mae_mw"], 1),
        "features": len(bundle["features"]),
    }


# The web page (index.html and its assets), mounted last so the API routes above win.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
