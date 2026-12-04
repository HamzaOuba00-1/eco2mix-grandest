from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import fill_database, hourly_frame
from wattcast import training
from wattcast.api import app
from wattcast.config import Settings


def client_with_data(settings: Settings, end: pd.Timestamp) -> Iterator[TestClient]:
    # Start before the held-out period so that training has data on both sides of it.
    start = pd.Timestamp("2025-06-01", tz="UTC")
    hours = int((end - start) / pd.Timedelta(hours=1)) + 1
    frame = hourly_frame(start.isoformat(), hours)
    fill_database(settings, frame)
    training.train(settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def fresh(settings: Settings) -> Iterator[TestClient]:
    last_complete_hour = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=1)
    yield from client_with_data(settings, last_complete_hour)


@pytest.fixture
def stale(settings: Settings) -> Iterator[TestClient]:
    yield from client_with_data(
        settings, pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(days=9)
    )


def test_health_ok_with_fresh_data(fresh: TestClient) -> None:
    response = fresh.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_is_503_with_stale_data(stale: TestClient) -> None:
    """Regression: /health answered 200 with data 223 h old, so container checks passed."""
    response = stale.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "stale"


def test_forecast_with_missing_inputs_is_flagged(stale: TestClient) -> None:
    body = stale.get("/forecast").json()
    assert body["complete_inputs"] is False
    assert len(body["points"]) in (23, 24, 25)


def test_latest_forecast_covers_a_local_day(fresh: TestClient) -> None:
    body = fresh.get("/forecast").json()
    assert body["complete_inputs"] is True
    assert body["model_version"] and body["source"] == "recomputed"
    first = pd.Timestamp(body["points"][0]["timestamp"]).tz_convert("Europe/Paris")
    assert first.hour == 0 and str(first.date()) == body["target_day"]
    issued = pd.Timestamp(body["issued_at"]).tz_convert("Europe/Paris")
    assert issued.hour == 12 and (first.normalize() - issued.normalize()).days == 1


def test_past_forecast_comes_with_actuals(fresh: TestClient) -> None:
    yesterday = (pd.Timestamp.now(tz="Europe/Paris") - pd.Timedelta(days=2)).date()
    body = fresh.get("/forecast", params={"day": str(yesterday)}).json()
    assert all(point["actual_mw"] is not None for point in body["points"])


def test_future_forecast_is_not_issued_yet(fresh: TestClient) -> None:
    later = (pd.Timestamp.now(tz="Europe/Paris") + pd.Timedelta(days=3)).date()
    assert fresh.get("/forecast", params={"day": str(later)}).status_code == 404


def test_history_returns_requested_hours(fresh: TestClient) -> None:
    assert len(fresh.get("/history", params={"hours": 5}).json()) == 5
    assert fresh.get("/history", params={"hours": 0}).status_code == 422


def test_missing_model_prevents_startup(settings: Settings) -> None:
    fill_database(settings, hourly_frame("2026-01-01", 48))
    with pytest.raises(RuntimeError, match="wattcast train"), TestClient(app):
        pass


def test_forecast_points_carry_nested_intervals(fresh: TestClient) -> None:
    for point in fresh.get("/forecast").json()["points"]:
        assert point["lower_95_mw"] <= point["lower_80_mw"] <= point["forecast_mw"]
        assert point["forecast_mw"] <= point["upper_80_mw"] <= point["upper_95_mw"]
