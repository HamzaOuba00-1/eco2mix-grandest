from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from wattcast import api, datasync
from wattcast.artifacts import LocalStore, open_store, write_json
from wattcast.config import Settings


def test_pull_from_an_empty_store_does_nothing(settings: Settings, tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "remote")
    assert datasync.remote_version(store) is None
    assert datasync.pull(settings, store) is None
    assert not settings.database_file.exists()


def test_push_then_pull_restores_every_file(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "remote")
    local = datasync.files(settings)
    for i, path in enumerate(local.values()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"content {i}".encode())

    version = datasync.push(settings, store)
    assert datasync.remote_version(store) == version
    assert set(store.list("data/")) == {*local, datasync.MANIFEST}

    # A fresh container: the data directory is empty.
    monkeypatch.setenv("WATTCAST_DATA_DIR", str(tmp_path / "fresh"))
    fresh = Settings()
    assert datasync.pull(fresh, store) == version
    for i, path in enumerate(datasync.files(fresh).values()):
        assert path.read_bytes() == f"content {i}".encode()
        assert not path.with_name(path.name + ".part").exists()


def test_only_changed_files_are_uploaded(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "remote")
    for path in datasync.files(settings).values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
    first = datasync.push(settings, store)

    written: list[str] = []
    real = store.write_bytes

    def recording(key: str, data: bytes, if_absent: bool = False) -> bool:
        written.append(key)
        return real(key, data, if_absent=if_absent)

    monkeypatch.setattr(store, "write_bytes", recording)
    assert datasync.push(settings, store) == first
    assert written == []
    settings.database_file.write_bytes(b"one more hour")
    datasync.push(settings, store)
    assert written == ["data/wattcast.duckdb", datasync.MANIFEST]


def test_push_skips_files_that_do_not_exist_yet(settings: Settings, tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "remote")
    settings.database_file.parent.mkdir(parents=True, exist_ok=True)
    settings.database_file.write_bytes(b"db")
    datasync.push(settings, store)
    assert store.list("data/weather/") == []


def test_the_api_downloads_new_data_at_most_every_few_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setenv("WATTCAST_ARTIFACTS_URI", str(tmp_path / "remote"))
    monkeypatch.setenv("WATTCAST_DATA_DIR", str(tmp_path / "job"))
    job = Settings()
    job.database_file.parent.mkdir(parents=True)
    job.database_file.write_bytes(b"v1")
    store = open_store(job.artifacts_uri)
    first = datasync.push(job, store)

    monkeypatch.setenv("WATTCAST_DATA_DIR", str(tmp_path / "api"))
    monkeypatch.setenv("WATTCAST_SYNC_DATA", "1")
    api.DATA.clear()
    served = Settings().database_file

    api.refresh_data()
    assert served.read_bytes() == b"v1" and api.DATA["version"] == first

    write_json(store, datasync.MANIFEST, {"updated_at": "later"})
    store.write_bytes("data/wattcast.duckdb", b"v2")
    api.refresh_data()  # checked a moment ago: not yet
    assert served.read_bytes() == b"v1"

    api.DATA["checked_at"] -= pd.Timedelta(seconds=api.DATA_CHECK_SECONDS)
    api.refresh_data()
    assert served.read_bytes() == b"v2" and api.DATA["version"] == "later"
    api.DATA.clear()
