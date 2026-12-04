from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from wattcast import archive, cycle, datasync, registry
from wattcast.artifacts import LocalStore, open_store, write_json
from wattcast.config import Settings
from wattcast.monitoring import MONITORING

# 2025-11-09 is in winter time: Paris = UTC + 1.
MORNING = pd.Timestamp("2025-11-09 08:30", tz="UTC")  # 09:30 Paris
AFTERNOON = pd.Timestamp("2025-11-09 13:00", tz="UTC")  # 14:00 Paris
NIGHT = pd.Timestamp("2025-11-09 02:10", tz="UTC")  # 03:10 Paris


@pytest.fixture
def store(settings: Settings) -> LocalStore:
    result = open_store(settings.artifacts_uri)
    assert isinstance(result, LocalStore)
    return result


def register(store: LocalStore, trained_at: pd.Timestamp, promote: bool = True) -> None:
    bundle: dict[str, Any] = {
        "model": None,
        "features": [],
        "metadata": {"trained_at": trained_at.isoformat()},
    }
    version = registry.register(store, bundle)
    if promote:
        registry.promote(store, version, "test")


def test_a_new_deployment_trains_and_monitors_but_issues_only_after_noon(
    store: LocalStore,
) -> None:
    assert cycle.due(store, MORNING) == {
        "weather": False,
        "train": True,
        "issue": False,
        "monitor": True,
    }
    assert cycle.due(store, AFTERNOON)["issue"] is True
    assert cycle.due(store, AFTERNOON)["weather"] is True  # fresh weather for the forecast
    assert cycle.due(store, NIGHT)["weather"] is True


def test_retraining_is_weekly_and_monitoring_daily(store: LocalStore) -> None:
    register(store, MORNING - pd.Timedelta(days=9))
    register(store, MORNING - pd.Timedelta(days=2), promote=False)  # failed the guardrails
    write_json(store, MONITORING, {"computed_at": (MORNING - pd.Timedelta(hours=3)).isoformat()})
    todo = cycle.due(store, MORNING)
    assert not todo["train"] and not todo["monitor"]
    later = MORNING + pd.Timedelta(days=5)
    assert cycle.due(store, later)["train"] and cycle.due(store, later)["monitor"]


def test_the_lock_prevents_overlapping_runs(store: LocalStore) -> None:
    cycle._acquire(store, MORNING)
    with pytest.raises(cycle.CycleLocked):
        cycle._acquire(store, MORNING + pd.Timedelta(minutes=30))
    cycle._acquire(store, MORNING + cycle.LOCK_TIMEOUT)  # left by a crashed run: taken over
    cycle._release(store)
    cycle._acquire(store, MORNING + cycle.LOCK_TIMEOUT + pd.Timedelta(minutes=1))


def test_a_failed_step_does_not_stop_the_others(
    settings: Settings, store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def failing_ingest(settings: Settings) -> Any:
        calls.append("ingest")
        raise RuntimeError("ODRÉ is down")

    def step(name: str) -> Any:
        def action(*args: object) -> dict[str, str]:
            calls.append(name)
            return {"ok": name}

        return action

    monkeypatch.setattr(cycle, "ingest_realtime", failing_ingest)
    monkeypatch.setattr(cycle, "_weather", step("weather"))
    monkeypatch.setattr(cycle, "_train", step("train"))
    monkeypatch.setattr(cycle, "_monitor", step("monitor"))
    monkeypatch.setattr(archive, "issue", lambda settings, now: calls.append("issue"))
    monkeypatch.setattr(cycle, "asdict", lambda result: {"ok": "issue"})

    report = cycle.run(settings, AFTERNOON)
    assert calls == ["ingest", "weather", "train", "issue", "monitor"]
    assert report["failed"] == ["ingest"]
    assert "ODRÉ is down" in report["steps"]["ingest"]["error"]
    cycle._acquire(store, AFTERNOON)  # the lock was released


def test_sync_pulls_first_and_pushes_last(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setenv("WATTCAST_SYNC_DATA", "1")
    settings = Settings()
    monkeypatch.setattr(datasync, "pull", lambda s, st: calls.append("pull"))
    monkeypatch.setattr(datasync, "push", lambda s, st: calls.append("push"))
    monkeypatch.setattr(cycle, "ingest_realtime", lambda s: calls.append("ingest"))
    monkeypatch.setattr(cycle, "asdict", lambda result: {})
    monkeypatch.setattr(
        cycle,
        "due",
        lambda store, now: dict.fromkeys(("weather", "train", "issue", "monitor"), False),
    )
    report = cycle.run(settings, MORNING)
    assert calls == ["pull", "ingest", "push"]
    assert report["failed"] == []
