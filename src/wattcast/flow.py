"""Prefect flow for the hourly ingestion (requires the `orchestration` extra).

Run once:            wattcast flow
Serve every hour:    wattcast flow --serve   (needs a Prefect server, see docker-compose.yml)
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
from prefect import flow, get_run_logger, task

from wattcast import ingest, storage
from wattcast.config import get_settings
from wattcast.odre import IngestionError


@task(retries=3, retry_delay_seconds=[30, 120, 300], timeout_seconds=600)
def ingest_realtime() -> ingest.IngestionReport:
    """API call, transformation, quality checks and upsert. Retried: the network and the
    monthly reload of the realtime dataset are the fragile parts."""
    report = ingest.ingest_realtime(get_settings())
    get_run_logger().info(
        "%s rows fetched, %s complete hours, %s inserted, %s updated",
        report.fetched_rows,
        report.hours,
        report.inserted,
        report.updated,
    )
    return report


@task
def check_freshness() -> float:
    """Fail the run if the newest stored hour is older than the freshness threshold."""
    settings = get_settings()
    with storage.connect(settings.database_file, read_only=True) as con:
        last = storage.last_timestamp(con)
    if last is None:
        raise IngestionError("The database is empty")
    age = (pd.Timestamp.now(tz="UTC") - (last + pd.Timedelta(hours=1))).total_seconds() / 3600
    if age > settings.max_data_age_hours:
        raise IngestionError(f"Stale data: last complete hour ended {age:.1f} h ago")
    get_run_logger().info("Freshness OK: %.1f h", age)
    return age


@flow(name="wattcast-hourly-ingestion", log_prints=True)
def hourly_ingestion() -> dict[str, float]:
    report = ingest_realtime()
    age = check_freshness()
    return {"inserted": report.inserted, "updated": report.updated, "data_age_hours": age}


def serve() -> None:
    hourly_ingestion.serve(
        name="hourly", interval=timedelta(hours=1), tags=["wattcast", "ingestion"]
    )
