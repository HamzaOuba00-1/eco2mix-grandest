"""Ingestion: historical backfill and incremental realtime updates, normalised to hourly UTC."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wattcast import odre, storage
from wattcast.config import MEASURES, REGION, Settings

log = logging.getLogger(__name__)

SELECT = ["date_heure", *MEASURES]
REGION_FILTER = f'libelle_region = "{REGION}"'
OVERLAP_DAYS = 2  # realtime values get revised: always re-read the last two days
FIRST_RUN_DAYS = 60

# Plausible bounds for the hourly regional consumption, in MW. The 2013-2026 history
# ranges from about 1,840 to 8,490 MW; values far outside are data errors, not records.
MIN_PLAUSIBLE_MW = 1_000.0
MAX_PLAUSIBLE_MW = 12_000.0


@dataclass(frozen=True)
class IngestionReport:
    fetched_rows: int
    hours: int
    inserted: int
    updated: int
    last_hour: pd.Timestamp | None


def to_hourly(
    raw: pd.DataFrame, samples_per_hour: int | None, now: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Type, deduplicate and average sub-hourly power values to hourly UTC rows.

    Power is averaged, never summed. With samples_per_hour set, an hour is kept only if
    every sub-hourly consumption value is present: a partial hour would be biased, and
    the next run will bring it complete. Hours that have not ended yet are dropped.
    """
    if raw.empty:
        return pd.DataFrame(columns=["date_heure", *MEASURES])

    frame = raw.copy()
    frame["date_heure"] = pd.to_datetime(frame["date_heure"], utc=True)
    for column in MEASURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_values("date_heure").drop_duplicates("date_heure", keep="last")

    grouped = frame.set_index("date_heure")[list(MEASURES)].resample("1h")
    hourly = grouped.mean().round(2)
    hourly = hourly[hourly["consommation"].notna()]

    if samples_per_hour is not None:
        complete = grouped["consommation"].count() >= samples_per_hour
        hourly = hourly[complete.reindex(hourly.index, fill_value=False)]

    current = now if now is not None else pd.Timestamp.now(tz="UTC")
    ends = pd.DatetimeIndex(hourly.index) + pd.Timedelta(hours=1)
    hourly = hourly[ends <= current]
    return hourly.reset_index()


def check_quality(hourly: pd.DataFrame) -> list[str]:
    """Return blocking problems: duplicate hours or implausible consumption values."""
    problems: list[str] = []
    if hourly.empty:
        return problems
    duplicated = int(hourly["date_heure"].duplicated().sum())
    if duplicated:
        problems.append(f"{duplicated} duplicate hours")
    consumption = hourly["consommation"]
    out_of_range = consumption[(consumption < MIN_PLAUSIBLE_MW) | (consumption > MAX_PLAUSIBLE_MW)]
    if not out_of_range.empty:
        problems.append(
            f"{len(out_of_range)} hours outside "
            f"[{MIN_PLAUSIBLE_MW:.0f}, {MAX_PLAUSIBLE_MW:.0f}] MW, "
            f"e.g. {out_of_range.iloc[0]:.0f} MW"
        )
    return problems


def ingest_history(settings: Settings, refresh: bool = False) -> IngestionReport:
    """One-off backfill from the consolidated dataset (2013 to end of month M-1)."""
    raw_file = settings.raw_history_file
    if refresh or not raw_file.exists():
        log.info("Downloading %s (a few minutes)", odre.HISTORICAL_DATASET)
        odre.download_to_file(odre.HISTORICAL_DATASET, REGION_FILTER, SELECT, raw_file)
    else:
        log.info("Reusing %s (pass refresh=True to download again)", raw_file)

    hourly = to_hourly(pd.read_json(raw_file, dtype=False), samples_per_hour=None)
    problems = check_quality(hourly)
    if problems:
        raise odre.IngestionError("Historical data failed quality checks: " + "; ".join(problems))

    hourly["source"] = "historical"
    _write_parquet(hourly, settings.history_file)
    with storage.connect(settings.database_file) as con:
        inserted, skipped = storage.upsert(con, hourly, overwrite=False)
        last = storage.last_timestamp(con)
    return IngestionReport(len(hourly), len(hourly), inserted, skipped, last)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def realtime_start(last_hour: pd.Timestamp | None, now: pd.Timestamp) -> str:
    """First day to request: two days before the last stored hour, or 60 days back."""
    start = (
        now - pd.Timedelta(days=FIRST_RUN_DAYS)
        if last_hour is None
        else last_hour - pd.Timedelta(days=OVERLAP_DAYS)
    )
    return start.tz_convert("UTC").strftime("%Y-%m-%d")


def fetch_realtime(since: str) -> pd.DataFrame:
    where = f"{REGION_FILTER} and date_heure >= date'{since}'"
    return pd.DataFrame(odre.export_rows(odre.REALTIME_DATASET, where, SELECT))


def ingest_realtime(settings: Settings, now: pd.Timestamp | None = None) -> IngestionReport:
    """Incremental update from the realtime dataset. Safe to run any number of times."""
    current = now if now is not None else pd.Timestamp.now(tz="UTC")
    with storage.connect(settings.database_file) as con:
        since = realtime_start(storage.last_timestamp(con), current)

    raw = fetch_realtime(since)
    hourly = to_hourly(raw, samples_per_hour=4, now=current)
    problems = check_quality(hourly)
    if problems:
        raise odre.IngestionError("Realtime data failed quality checks: " + "; ".join(problems))

    hourly["source"] = "realtime"
    with storage.connect(settings.database_file) as con:
        inserted, updated = storage.upsert(con, hourly, overwrite=True)
        last = storage.last_timestamp(con)
    return IngestionReport(len(raw), len(hourly), inserted, updated, last)
