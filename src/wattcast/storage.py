"""DuckDB storage: schema, connections, idempotent upserts and the hourly series."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

from wattcast.config import LOCAL_TZ, MEASURES

TABLE = "consumption"
COLUMNS: tuple[str, ...] = ("date_heure", *MEASURES, "source")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    date_heure     TIMESTAMPTZ PRIMARY KEY,
    consommation   DOUBLE,
    thermique      DOUBLE,
    nucleaire      DOUBLE,
    eolien         DOUBLE,
    solaire        DOUBLE,
    hydraulique    DOUBLE,
    pompage        DOUBLE,
    bioenergies    DOUBLE,
    ech_physiques  DOUBLE,
    source         VARCHAR,
    ingested_at    TIMESTAMPTZ DEFAULT now()
);
"""

# DuckDB allows a single writing process per file. A reader that arrives while the
# ingestion holds the file gets an IOException: retry a few times before giving up.
LOCK_RETRIES = 5
LOCK_BACKOFF_SECONDS = 0.5


def _open(path: Path, read_only: bool) -> duckdb.DuckDBPyConnection:
    for attempt in range(LOCK_RETRIES):
        try:
            return duckdb.connect(str(path), read_only=read_only)
        except duckdb.IOException:
            if attempt == LOCK_RETRIES - 1:
                raise
            time.sleep(LOCK_BACKOFF_SECONDS * (attempt + 1))
    raise AssertionError("unreachable")


@contextmanager
def connect(path: Path, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open the database, create the schema if needed, and always close the connection."""
    if read_only and not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: wattcast ingest history")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = _open(path, read_only)
    try:
        if not read_only:
            con.execute(SCHEMA)
        yield con
    finally:
        con.close()


def row_count(con: duckdb.DuckDBPyConnection) -> int:
    result = con.execute(f"SELECT count(*) FROM {TABLE}").fetchone()
    return int(result[0]) if result else 0


def upsert(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame, overwrite: bool) -> tuple[int, int]:
    """Insert hourly rows keyed by timestamp. Returns (inserted, updated_or_skipped).

    overwrite=True replaces existing hours (realtime data refreshes itself),
    overwrite=False keeps them (historical backfill never overwrites).
    """
    if frame.empty:
        return 0, 0
    frame = frame.loc[:, list(COLUMNS)].copy()
    # DuckDB reads object columns reliably; pandas' pyarrow-backed strings are not always supported.
    frame["source"] = frame["source"].astype(object)

    columns = ", ".join(COLUMNS)
    if overwrite:
        updates = ", ".join(f"{c} = excluded.{c}" for c in (*MEASURES, "source"))
        conflict = f"DO UPDATE SET {updates}, ingested_at = now()"
    else:
        conflict = "DO NOTHING"

    before = row_count(con)
    con.register("incoming", frame)
    try:
        con.execute(
            f"INSERT INTO {TABLE} ({columns}) SELECT {columns} FROM incoming "
            f"ON CONFLICT (date_heure) {conflict};"
        )
    finally:
        con.unregister("incoming")
    inserted = row_count(con) - before
    return inserted, len(frame) - inserted


def last_timestamp(con: duckdb.DuckDBPyConnection) -> pd.Timestamp | None:
    """Most recent hour with a consumption value, in UTC."""
    result = con.execute(
        f"SELECT max(date_heure) FROM {TABLE} WHERE consommation IS NOT NULL"
    ).fetchone()
    if not result or result[0] is None:
        return None
    last: pd.Timestamp = pd.Timestamp(result[0]).tz_convert("UTC")
    return last


def load_series(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Hourly consumption on a complete UTC grid (missing hours are NaN), with calendar columns.

    Columns: y (MW), month, weekday, hour (local time).
    """
    raw = con.execute(
        f"SELECT date_heure, consommation FROM {TABLE} "
        "WHERE consommation IS NOT NULL ORDER BY date_heure"
    ).df()
    if raw.empty:
        raise ValueError("The database holds no consumption data")

    series = raw.set_index("date_heure")["consommation"].astype(float)
    index = pd.DatetimeIndex(series.index)
    series.index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")

    grid = pd.date_range(series.index.min(), series.index.max(), freq="1h", tz="UTC")
    frame = pd.DataFrame({"y": series.reindex(grid)})
    return add_calendar(frame)


def add_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    """Add month, weekday and hour in local time. The index must be a UTC DatetimeIndex."""
    frame = frame.copy()
    local = pd.DatetimeIndex(frame.index).tz_convert(LOCAL_TZ)
    frame["month"] = local.month
    frame["weekday"] = local.dayofweek
    frame["hour"] = local.hour
    return frame
