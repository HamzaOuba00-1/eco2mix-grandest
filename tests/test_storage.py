from __future__ import annotations

import subprocess
import sys

import pandas as pd

from tests.conftest import as_rows, fill_database, hourly_frame
from wattcast import storage
from wattcast.config import Settings


def test_upsert_is_idempotent(settings: Settings) -> None:
    rows = as_rows(hourly_frame("2026-01-01", 48))
    with storage.connect(settings.database_file) as con:
        assert storage.upsert(con, rows, overwrite=False) == (48, 0)
        assert storage.upsert(con, rows, overwrite=False) == (0, 48)
        assert storage.row_count(con) == 48


def test_overwrite_updates_existing_hours(settings: Settings) -> None:
    rows = as_rows(hourly_frame("2026-01-01", 3))
    with storage.connect(settings.database_file) as con:
        storage.upsert(con, rows, overwrite=False)
        rows["consommation"] = 4242.0
        storage.upsert(con, rows, overwrite=True)
        values = con.execute("SELECT DISTINCT consommation FROM consumption").fetchall()
    assert values == [(4242.0,)]


def test_series_is_on_a_complete_hourly_grid(settings: Settings) -> None:
    frame = hourly_frame("2026-01-01", 10)
    fill_database(settings, frame.drop(frame.index[4]))
    with storage.connect(settings.database_file, read_only=True) as con:
        series = storage.load_series(con)
        last = storage.last_timestamp(con)
    assert len(series) == 10
    assert series["y"].isna().sum() == 1
    assert last == pd.Timestamp("2026-01-01 09:00", tz="UTC")


def test_reader_waits_for_a_writer_process_to_release_the_file(settings: Settings) -> None:
    """Regression: API and ingestion run in separate processes on one DuckDB file.
    A reader arriving while the writer holds the file must retry, not fail."""
    fill_database(settings, hourly_frame("2026-01-01", 5))
    holder = (
        "import sys, time, duckdb\n"
        "con = duckdb.connect(sys.argv[1])\n"
        "print('locked', flush=True)\n"
        "time.sleep(1.5)\n"
        "con.close()\n"
    )
    writer = subprocess.Popen(
        [sys.executable, "-c", holder, str(settings.database_file)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert writer.stdout is not None and writer.stdout.readline().strip() == "locked"
        with storage.connect(settings.database_file, read_only=True) as con:
            assert storage.row_count(con) == 5
    finally:
        writer.wait(timeout=30)
