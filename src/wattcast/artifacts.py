"""Where models, issued forecasts and monitoring results live: a local folder or a GCS bucket.

The same code runs on a laptop (WATTCAST_ARTIFACTS_URI=artifacts) and in production
(WATTCAST_ARTIFACTS_URI=gs://bucket/prefix). Keys are slash-separated paths.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Protocol


class ArtifactStore(Protocol):
    def read_bytes(self, key: str) -> bytes: ...

    def write_bytes(self, key: str, data: bytes, *, if_absent: bool = False) -> bool:
        """Write `key`; with if_absent, refuse to overwrite and return False if it exists."""
        ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None:
        """Remove `key` if it exists."""
        ...

    def list(self, prefix: str) -> list[str]:
        """Keys under `prefix`, sorted."""
        ...


class LocalStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key

    def read_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def write_bytes(self, key: str, data: bytes, *, if_absent: bool = False) -> bool:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        if if_absent:
            try:
                with path.open("xb") as handle:  # atomic create-only
                    handle.write(data)
            except FileExistsError:
                return False
            return True
        temporary = path.with_name(path.name + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
        return True

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def list(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.exists():
            return []
        return sorted(
            p.relative_to(self.root).as_posix()
            for p in base.rglob("*")
            if p.is_file() and not p.name.endswith(".part")
        )


class GcsStore:  # pragma: no cover - needs a bucket; exercised in deployment
    def __init__(self, bucket: str, prefix: str) -> None:
        from google.cloud import storage  # optional dependency: the `gcp` extra

        self.bucket = storage.Client().bucket(bucket)
        self.prefix = prefix.strip("/")

    def _name(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def read_bytes(self, key: str) -> bytes:
        data: bytes = self.bucket.blob(self._name(key)).download_as_bytes()
        return data

    def write_bytes(self, key: str, data: bytes, *, if_absent: bool = False) -> bool:
        from google.api_core.exceptions import PreconditionFailed

        blob = self.bucket.blob(self._name(key))
        try:
            # generation 0 = "only if the object does not exist", enforced by GCS itself
            blob.upload_from_string(data, if_generation_match=0 if if_absent else None)
        except PreconditionFailed:
            return False
        return True

    def exists(self, key: str) -> bool:
        return bool(self.bucket.blob(self._name(key)).exists())

    def delete(self, key: str) -> None:
        from google.api_core.exceptions import NotFound

        with contextlib.suppress(NotFound):
            self.bucket.blob(self._name(key)).delete()  # deletes are free operations in GCS

    def list(self, prefix: str) -> list[str]:
        start = len(self.prefix) + 1 if self.prefix else 0
        blobs = self.bucket.client.list_blobs(self.bucket, prefix=self._name(prefix))
        return sorted(blob.name[start:] for blob in blobs)


def open_store(uri: str) -> ArtifactStore:
    if uri.startswith("gs://"):
        bucket, _, prefix = uri.removeprefix("gs://").partition("/")
        return GcsStore(bucket, prefix)
    return LocalStore(Path(uri))


def read_json(store: ArtifactStore, key: str) -> Any:
    return json.loads(store.read_bytes(key))


def write_json(store: ArtifactStore, key: str, payload: Any, *, if_absent: bool = False) -> bool:
    data = json.dumps(payload, indent=2, default=str).encode("utf-8")
    return store.write_bytes(key, data, if_absent=if_absent)
