"""Transformation, quality checks and realtime ingestion (HTTP mocked)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
import requests

from wattcast import ingest, odre, storage
from wattcast.config import MEASURES, Settings

NOW = pd.Timestamp("2026-12-01 12:00", tz="UTC")


def quarter_hours(start: str, hours: int, value: float = 1000.0) -> pd.DataFrame:
    """Synthetic rows at a 15-minute step, like the realtime API."""
    index = pd.date_range(start, periods=hours * 4, freq="15min", tz="UTC")
    rows: dict[str, Any] = {"date_heure": index.astype(str), "consommation": value}
    for column in MEASURES[1:]:
        rows[column] = 0
    return pd.DataFrame(rows)


def test_quarter_hours_become_one_hourly_row() -> None:
    hourly = ingest.to_hourly(quarter_hours("2020-01-01", 5), samples_per_hour=4, now=NOW)
    assert len(hourly) == 5
    assert hourly["consommation"].iloc[0] == 1000


def test_power_is_averaged_not_summed() -> None:
    raw = quarter_hours("2020-01-01", 1)
    raw["consommation"] = [1000, 2000, 3000, 4000]
    assert ingest.to_hourly(raw, samples_per_hour=4, now=NOW)["consommation"].iloc[0] == 2500


def test_text_values_are_coerced_not_fatal() -> None:
    raw = quarter_hours("2020-01-01", 1)
    raw["eolien"] = ["100", "100", "100", "abc"]
    assert ingest.to_hourly(raw, samples_per_hour=4, now=NOW)["eolien"].iloc[0] == 100


def test_unfinished_hours_are_dropped() -> None:
    raw = quarter_hours((NOW - pd.Timedelta(minutes=30)).isoformat(), 2)
    assert ingest.to_hourly(raw, samples_per_hour=4, now=NOW).empty


def test_partial_hours_are_dropped_in_realtime_mode() -> None:
    """An hour with 3 of its 4 quarter-hours would be biased: wait for the next run."""
    raw = quarter_hours("2020-01-01", 2)
    raw.loc[7, "consommation"] = None
    hourly = ingest.to_hourly(raw, samples_per_hour=4, now=NOW)
    assert list(hourly["date_heure"]) == [pd.Timestamp("2020-01-01 00:00", tz="UTC")]


def test_empty_input() -> None:
    assert ingest.to_hourly(pd.DataFrame(), samples_per_hour=4, now=NOW).empty


def test_quality_flags_implausible_values() -> None:
    hourly = ingest.to_hourly(
        quarter_hours("2020-01-01", 2, value=50.0), samples_per_hour=4, now=NOW
    )
    assert ingest.check_quality(hourly)


def test_realtime_start_overlaps_two_days() -> None:
    assert ingest.realtime_start(pd.Timestamp("2026-11-20 05:00", tz="UTC"), NOW) == "2026-11-18"
    assert ingest.realtime_start(None, NOW) == "2026-10-02"


class FakeApi:
    """Stands in for the ODRE endpoints: a count, then an export, then a count again."""

    def __init__(self, rows: list[Any], counts: list[int]) -> None:
        self.rows, self.counts = rows, counts

    def __call__(self, url: str, params: dict[str, Any], timeout: float) -> Any:
        payload: Any
        if url.endswith("/records"):
            payload = {"results": [{"n": self.counts.pop(0)}]}
        else:
            payload = self.rows
        return type(
            "Response", (), {"json": lambda _: payload, "raise_for_status": lambda _: None}
        )()


def test_realtime_ingestion_is_idempotent(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = quarter_hours("2026-11-30", 24).to_dict("records")
    for _ in range(2):  # the second run re-reads the same hours and must not duplicate them
        monkeypatch.setattr(requests, "get", FakeApi(rows, [len(rows), len(rows)]))
        report = ingest.ingest_realtime(settings, now=NOW)
    assert report.inserted == 0 and report.updated == 24
    with storage.connect(settings.database_file, read_only=True) as con:
        assert storage.row_count(con) == 24


def test_dataset_reload_during_download_is_an_error(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: on 2026-12-01 RTE reloaded the dataset mid-download and the old
    paginated client silently stored a truncated series."""
    rows = quarter_hours("2026-11-30", 24).to_dict("records")
    monkeypatch.setattr(requests, "get", FakeApi(rows, [8832, 3334]))
    with pytest.raises(odre.IngestionError, match="changed during the download"):
        ingest.ingest_realtime(settings, now=NOW)


def test_truncated_export_is_an_error(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = quarter_hours("2026-11-30", 24).to_dict("records")
    monkeypatch.setattr(requests, "get", FakeApi(rows[:50], [len(rows), len(rows)]))
    with pytest.raises(odre.IngestionError, match="received 50 rows"):
        ingest.ingest_realtime(settings, now=NOW)
