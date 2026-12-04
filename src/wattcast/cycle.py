"""One scheduled run that does whatever is due, so production needs a single scheduler job.

Every step is idempotent and decides for itself whether it is due:

- ingest the latest RTE data (every run);
- update the weather (when the day's forecast is about to be issued, and once a night);
- issue the day-ahead forecast (after 12:00 Paris, once per target day);
- retrain (when the latest model is RETRAIN_DAYS old, or there is no champion; promoted
  only if it passes the guardrails);
- score the issued forecasts online (once a day).

A failed step is reported and the others still run; the command then exits non-zero so the
failure shows in the job history. A lock in the artifact store prevents overlapping runs.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

import pandas as pd

from wattcast import archive, datasync, monitoring, registry, training, weather
from wattcast.artifacts import ArtifactStore, open_store, read_json, write_json
from wattcast.config import LOCAL_TZ, Settings
from wattcast.forecasting import latest_target_day
from wattcast.ingest import ingest_realtime

log = logging.getLogger(__name__)

LOCK = "locks/cycle.json"
LOCK_TIMEOUT = pd.Timedelta(hours=2)  # a lock older than this was left by a crashed run
RETRAIN_DAYS = 7
NIGHTLY_HOUR = 3  # local hour of the nightly weather update
MONITOR_EVERY = pd.Timedelta(hours=23)


class CycleLocked(RuntimeError):
    pass


def _acquire(store: ArtifactStore, now: pd.Timestamp) -> None:
    payload = {"since": now.isoformat()}
    if write_json(store, LOCK, payload, if_absent=True):
        return
    since = pd.Timestamp(read_json(store, LOCK)["since"])
    if now - since < LOCK_TIMEOUT:
        raise CycleLocked(f"Another run holds the lock since {since}")
    log.warning("Taking over a stale lock from %s", since)
    write_json(store, LOCK, payload)


def _release(store: ArtifactStore) -> None:
    store.delete(LOCK)


def due(store: ArtifactStore, now: pd.Timestamp) -> dict[str, bool]:
    local = now.tz_convert(LOCAL_TZ)
    issue_pending = local.hour >= 12 and archive.read(store, latest_target_day(now)) is None
    # Age of the latest *trained* model, promoted or not: a challenger that failed the
    # guardrails must not trigger a new training every hour.
    trained = registry.versions(store)
    model_age = (
        now - pd.Timestamp(registry.metadata(store, trained[-1])["trained_at"]) if trained else None
    )
    monitored = (
        pd.Timestamp(read_json(store, monitoring.MONITORING)["computed_at"])
        if store.exists(monitoring.MONITORING)
        else None
    )
    return {
        "weather": issue_pending or local.hour == NIGHTLY_HOUR,
        "train": registry.champion(store) is None
        or model_age is None
        or model_age >= pd.Timedelta(days=RETRAIN_DAYS),
        "issue": issue_pending,
        "monitor": monitored is None or now - monitored >= MONITOR_EVERY,
    }


def run(settings: Settings, now: pd.Timestamp | None = None) -> dict[str, Any]:
    now = now or pd.Timestamp.now(tz="UTC")
    store = open_store(settings.artifacts_uri)
    _acquire(store, now)
    report: dict[str, Any] = {"started_at": now.isoformat(timespec="seconds"), "steps": {}}
    steps = report["steps"]

    def attempt(name: str, action: Any) -> None:
        try:
            steps[name] = action()
        except Exception as error:  # one failed step must not stop the others
            log.exception("Step %s failed", name)
            steps[name] = {"error": f"{type(error).__name__}: {error}"}

    try:
        if settings.sync_data:
            attempt("pull", lambda: {"data_version": datasync.pull(settings, store)})
        todo = due(store, now)
        report["due"] = todo
        attempt("ingest", lambda: asdict(ingest_realtime(settings)))
        if todo["weather"]:
            attempt("weather", lambda: _weather(settings))
        if todo["train"]:
            attempt("train", lambda: _train(settings))
        if todo["issue"]:
            attempt("issue", lambda: asdict(archive.issue(settings, now)))
        if todo["monitor"]:
            attempt("monitor", lambda: _monitor(settings))
        if settings.sync_data:
            attempt("push", lambda: {"data_version": datasync.push(settings, store)})
    finally:
        _release(store)
    report["failed"] = sorted(name for name, result in steps.items() if "error" in result)
    return report


def _weather(settings: Settings) -> dict[str, Any]:
    store = weather.update_store(settings.weather_dir)
    return {
        "observed_last": str(store.observed.index.max()),
        "forecasts_last": str(store.forecasts.index.max()),
    }


def _train(settings: Settings) -> dict[str, Any]:
    result = training.train(settings)
    return {
        "version": result.version,
        "promoted": result.promoted,
        "checks": result.decision["checks"],
    }


def _monitor(settings: Settings) -> dict[str, Any]:
    result = monitoring.run(settings)
    return {k: result.get(k) for k in ("status", "scored_days", "recent_mae_mw")}
