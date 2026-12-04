from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import fill_database, hourly_frame
from wattcast import archive, forecasting, monitoring, registry, training
from wattcast.api import app
from wattcast.artifacts import open_store
from wattcast.config import Settings
from wattcast.forecasting import DayAheadForecast, latest_target_day

# Any time after 12:00 Paris on 2025-11-09: issues the forecast of 2025-11-10.
NOW = pd.Timestamp("2025-11-09 13:00", tz="UTC")


@pytest.fixture
def trained(settings: Settings) -> Iterator[Settings]:
    frame = hourly_frame("2025-05-01", 24 * 200)  # up to 2025-11-17
    fill_database(settings, frame[frame.index <= NOW - pd.Timedelta(hours=3)])
    training.train(settings)
    yield settings


def test_a_forecast_is_issued_once_and_never_overwritten(trained: Settings) -> None:
    first = archive.issue(trained, NOW)
    assert first.status == "issued" and first.target_day == "2025-11-10"
    again = archive.issue(trained, NOW + pd.Timedelta(hours=2))
    assert again.status == "already issued"

    record = archive.read(open_store(trained.artifacts_uri), latest_target_day(NOW))
    assert record is not None
    assert record["model_version"] == first.model_version
    assert record["issued_at"].startswith("2025-11-09T13:00")
    assert len(record["points"]) == 24
    assert {"forecast_mw", "lower_80_mw", "upper_95_mw"} <= set(record["points"][0])


def test_a_forecast_that_fails_quality_checks_is_not_published(
    trained: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = forecasting.forecast_day

    def broken(*args: object, **kwargs: object) -> DayAheadForecast:
        result = real(*args, **kwargs)  # type: ignore[arg-type]
        result.values.iloc[:] = 20_000.0
        return result

    monkeypatch.setattr(archive, "forecast_day", broken)
    with pytest.raises(archive.IssueError, match="outside"):
        archive.issue(trained, NOW)
    store = open_store(trained.artifacts_uri)
    assert archive.read(store, latest_target_day(NOW)) is None
    assert len(store.list("forecasts/rejected/")) == 1


def test_issue_needs_a_champion(settings: Settings) -> None:
    fill_database(settings, hourly_frame("2025-10-01", 24 * 30))
    with pytest.raises(archive.IssueError, match="No champion"):
        archive.issue(settings, NOW)


def test_api_serves_the_archived_forecast(
    trained: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive.issue(trained, NOW)
    store = open_store(trained.artifacts_uri)
    issued = archive.read(store, latest_target_day(NOW))
    assert issued is not None
    with TestClient(app) as client:
        body = client.get("/forecast", params={"day": "2025-11-10"}).json()
    assert body["source"] == "issued"
    assert [p["forecast_mw"] for p in body["points"]] == [
        p["forecast_mw"] for p in issued["points"]
    ]


def test_monitoring_scores_issued_forecasts_once_actuals_are_known(trained: Settings) -> None:
    for day in range(16):  # issue 16 consecutive days, as the daily job would
        archive.issue(trained, NOW - pd.Timedelta(days=15 - day))
    frame = hourly_frame("2025-05-01", 24 * 200)
    fill_database(trained, frame)  # actuals of the issued days arrive

    result = monitoring.run(trained)
    assert result["scored_days"] == 16
    assert result["status"] in {"ok", "degraded"}
    assert 0 < result["recent_mae_mw"] < 500
    assert 0 <= result["recent_coverage_80_pct"] <= 100
    store = open_store(trained.artifacts_uri)
    assert store.exists(monitoring.MONITORING)
    assert result["champion"] == registry.champion(store)["version"]  # type: ignore[index]

    with TestClient(app) as client:
        assert client.get("/monitoring").json()["scored_days"] == 16


def test_monitoring_waits_for_enough_days() -> None:
    days = pd.DataFrame(
        {"hours": [24] * 5, "mae_mw": [150.0] * 5, "coverage_80_pct": [80.0] * 5,
         "coverage_95_pct": [95.0] * 5},
        index=pd.Index(pd.date_range("2026-01-01", periods=5).date),
    )  # fmt: skip
    assert monitoring.summarize(days, 147.0)["status"] == "insufficient data"
    many = pd.concat([days] * 4)
    assert monitoring.summarize(many, 147.0)["status"] == "ok"
    assert monitoring.summarize(many, 100.0)["status"] == "degraded"


def test_backfill_archives_complete_backtest_days_but_monitoring_ignores_them(
    trained: Settings,
) -> None:
    from wattcast import backtest, intervals

    y = hourly_frame("2025-05-01", 24 * 200)["y"]
    predictions, _ = intervals.add_intervals(
        backtest.run(y, pd.Timestamp("2025-10-01").date(), every_days=14)
    )
    written = archive.backfill(trained, predictions)
    assert written >= 40
    store = open_store(trained.artifacts_uri)
    record = archive.read(store, pd.Timestamp("2025-10-26").date())  # 25-hour day
    assert record is not None and record["source"] == "backtest"
    assert len(record["points"]) == 25
    assert archive.backfill(trained, predictions) == 0  # never overwrites

    fill_database(trained, hourly_frame("2025-05-01", 24 * 200))
    assert monitoring.run(trained)["scored_days"] == 0


def test_page_and_model_endpoint(trained: Settings) -> None:
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "not affiliated with RTE" in page.text
        assert "Open-Meteo" in page.text
        assert client.get("/app.js").status_code == 200
        model = client.get("/model").json()
    store = open_store(trained.artifacts_uri)
    assert model["version"] == registry.champion(store)["version"]  # type: ignore[index]
    assert model["holdout_mae_mw"] > 0
