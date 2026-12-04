"""Keep the working data (DuckDB database, weather) in the artifact store between runs.

Cloud Run containers have no persistent disk: the scheduled job downloads the data, updates
it and uploads it back; the API downloads it at startup and again when it has changed.

    data/wattcast.duckdb, data/weather/observed.parquet, data/weather/forecasts.parquet
    data/manifest.json   {"updated_at": ..., "sha256": {key: digest}}, rewritten after every upload

Only files that changed are uploaded: Cloud Storage write operations are the scarcest part of
the free tier (5,000 a month), and the job runs every hour.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from wattcast.artifacts import ArtifactStore, read_json, write_json
from wattcast.config import Settings

log = logging.getLogger(__name__)

MANIFEST = "data/manifest.json"


def files(settings: Settings) -> dict[str, Path]:
    """Store key -> local path of every synchronized file."""
    return {
        "data/wattcast.duckdb": settings.database_file,
        "data/weather/observed.parquet": settings.weather_dir / "observed.parquet",
        "data/weather/forecasts.parquet": settings.weather_dir / "forecasts.parquet",
    }


def _manifest(store: ArtifactStore) -> dict[str, Any] | None:
    return read_json(store, MANIFEST) if store.exists(MANIFEST) else None


def remote_version(store: ArtifactStore) -> str | None:
    manifest = _manifest(store)
    return None if manifest is None else str(manifest["updated_at"])


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pull(settings: Settings, store: ArtifactStore) -> str | None:
    """Download every file present in the store; returns the data version (None if empty)."""
    version = remote_version(store)
    if version is None:
        log.info("No data in the artifact store yet")
        return None
    for key, path in files(settings).items():
        if store.exists(key):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".part")
            temporary.write_bytes(store.read_bytes(key))
            temporary.replace(path)  # atomic: a reader never sees half a file
    log.info("Pulled data version %s", version)
    return version


def push(settings: Settings, store: ArtifactStore) -> str:
    """Upload the files that changed, then the manifest (last, so readers never see a mix).

    Returns the data version, unchanged when no file changed.
    """
    manifest = _manifest(store) or {}
    known: dict[str, str] = manifest.get("sha256", {})
    digests: dict[str, str] = {}
    changed = []
    for key, path in files(settings).items():
        if not path.exists():
            continue
        data = path.read_bytes()
        digests[key] = _digest(data)
        if known.get(key) != digests[key]:
            store.write_bytes(key, data)
            changed.append(key)
    if not changed and manifest:
        log.info("Data unchanged, nothing uploaded")
        return str(manifest["updated_at"])
    version = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    write_json(store, MANIFEST, {"updated_at": version, "sha256": digests})
    log.info("Pushed data version %s (%s)", version, ", ".join(changed))
    return version
