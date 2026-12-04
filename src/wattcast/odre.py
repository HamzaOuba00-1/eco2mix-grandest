"""Client for the ODRE open-data API (Opendatasoft Explore v2.1) that publishes RTE eCO2mix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

BASE_URL = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"

# Consolidated and definitive data, 30-minute step, from 2013 to the end of month M-1.
HISTORICAL_DATASET = "eco2mix-regional-cons-def"
# Realtime data, 15-minute step, covering the last few months. RTE reloads it at the start
# of each month, so it is only a buffer: continuous ingestion is what keeps the history.
REALTIME_DATASET = "eco2mix-regional-tr"


class IngestionError(RuntimeError):
    """The API answered, but the data received cannot be trusted."""


def count_rows(dataset: str, where: str, timeout: float = 60) -> int:
    """Number of rows the API holds for a filter."""
    response = requests.get(
        f"{BASE_URL}/{dataset}/records",
        params={"select": "count(*) as n", "where": where},
        timeout=timeout,
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    return int(results[0]["n"]) if results else 0


def export_rows(
    dataset: str, where: str, select: list[str], timeout: float = 900
) -> list[dict[str, Any]]:
    """All rows for a filter, through the export endpoint (no pagination, no 10,000-row cap).

    The row count is checked before and after the download: RTE reloads the realtime
    dataset in place, and a reload during the download would silently truncate it.
    """
    expected = count_rows(dataset, where)
    response = requests.get(
        f"{BASE_URL}/{dataset}/exports/json",
        params={
            "select": ",".join(select),
            "where": where,
            "order_by": "date_heure",
            "timezone": "UTC",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    rows: list[dict[str, Any]] = response.json()
    after = count_rows(dataset, where)

    if expected != after:
        raise IngestionError(
            f"{dataset} changed during the download ({expected} rows before, {after} after): "
            "the dataset is probably being reloaded, retry later"
        )
    if len(rows) != expected:
        raise IngestionError(f"{dataset}: received {len(rows)} rows, the API announces {expected}")
    return rows


def download_to_file(dataset: str, where: str, select: list[str], target: Path) -> Path:
    """Stream a large export to disk (used once for the historical backfill)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with requests.get(
        f"{BASE_URL}/{dataset}/exports/json",
        params={
            "select": ",".join(select),
            "where": where,
            "order_by": "date_heure",
            "timezone": "UTC",
        },
        stream=True,
        timeout=900,
    ) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                handle.write(chunk)
    # Only a complete download gets the final name: an interrupted one is never reused.
    partial.replace(target)
    return target
