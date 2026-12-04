"""Model registry: immutable versions, a champion pointer, guarded promotion and rollback.

Layout in the artifact store:
    models/<version>/model.joblib    the bundle (never overwritten)
    models/<version>/metadata.json   training metadata and holdout scores
    champion.json                    the version served, with the history of promotions

A newly trained model is a challenger. It replaces the champion only if it passes the
guardrails in `check_challenger`; any earlier champion can be restored with `rollback`.
"""

from __future__ import annotations

import io
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import joblib
import pandas as pd

from wattcast.artifacts import ArtifactStore, read_json, write_json

log = logging.getLogger(__name__)

CHAMPION = "champion.json"
MAX_SAME_SECOND = 100  # versions registered within one second of each other
# Guardrails (see check_challenger)
MIN_SKILL_VS_BASELINE = 0.20  # holdout MAE at least 20 % below the best baseline
MAX_DEGRADATION = 0.10  # holdout MAE at most 10 % above the champion's


class RegistryError(RuntimeError):
    pass


def model_key(version: str) -> str:
    return f"models/{version}/model.joblib"


def metadata_key(version: str) -> str:
    return f"models/{version}/metadata.json"


def new_version(trained_at: str) -> str:
    """Sortable version id from the training time, e.g. 20261204T113000Z."""
    return pd.Timestamp(trained_at).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def register(store: ArtifactStore, bundle: dict[str, Any]) -> str:
    """Store a new immutable version. Two trainings finished in the same second get distinct
    versions (20261204T100000Z, then 20261204T100000Z-2), which still sort in time order."""
    base = new_version(bundle["metadata"]["trained_at"])
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    data = buffer.getvalue()
    for attempt in range(1, MAX_SAME_SECOND + 1):
        version = base if attempt == 1 else f"{base}-{attempt}"
        if store.write_bytes(model_key(version), data, if_absent=True):
            break
    else:
        raise RegistryError(f"{MAX_SAME_SECOND} versions already exist for {base}")
    metadata = {"version": version, **bundle["metadata"], "features": bundle["features"]}
    write_json(store, metadata_key(version), metadata, if_absent=True)
    log.info("Registered model version %s", version)
    return version


def versions(store: ArtifactStore) -> list[str]:
    return sorted({key.split("/")[1] for key in store.list("models/")})


def load(store: ArtifactStore, version: str) -> dict[str, Any]:
    bundle: dict[str, Any] = joblib.load(io.BytesIO(store.read_bytes(model_key(version))))
    bundle["version"] = version
    return bundle


def metadata(store: ArtifactStore, version: str) -> dict[str, Any]:
    result: dict[str, Any] = read_json(store, metadata_key(version))
    return result


def champion(store: ArtifactStore) -> dict[str, Any] | None:
    if not store.exists(CHAMPION):
        return None
    result: dict[str, Any] = read_json(store, CHAMPION)
    return result


def _set_champion(store: ArtifactStore, version: str, action: str, reason: str) -> dict[str, Any]:
    if not store.exists(model_key(version)):
        raise RegistryError(f"Unknown model version {version}")
    current = champion(store)
    history = current["history"] if current else []
    event = {
        "version": version,
        "action": action,
        "reason": reason,
        "at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }
    pointer = {"version": version, "since": event["at"], "history": [*history, event]}
    write_json(store, CHAMPION, pointer)
    log.info("Champion is now %s (%s: %s)", version, action, reason)
    return pointer


def promote(store: ArtifactStore, version: str, reason: str) -> dict[str, Any]:
    return _set_champion(store, version, "promote", reason)


def rollback(store: ArtifactStore, reason: str) -> dict[str, Any]:
    """Serve again the champion that preceded the current one."""
    current = champion(store)
    if current is None:
        raise RegistryError("No champion to roll back from")
    earlier = [e["version"] for e in current["history"] if e["version"] != current["version"]]
    if not earlier:
        raise RegistryError("No earlier champion to roll back to")
    return _set_champion(store, earlier[-1], "rollback", reason)


@dataclass
class Decision:
    challenger: str
    champion: str | None
    promote: bool
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, float | None] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_challenger(
    challenger: dict[str, Any], current: dict[str, Any] | None
) -> dict[str, tuple[bool, float | None]]:
    """Guardrails on holdout scores (metadata of each version). Each check: (passed, value).

    They catch broken training runs (bad data, a bug, a failed fit), not small regressions:
    the holdout period of the two versions differs, so their scores are only comparable
    up to that.
    """
    overall = challenger["holdout"]["overall"]
    mae = overall["model"]["mae_mw"]
    baselines = [v["mae_mw"] for k, v in overall.items() if k != "model"]
    checks: dict[str, tuple[bool, float | None]] = {
        "finite_holdout_mae": (bool(pd.notna(mae)), mae),
        "beats_best_baseline": (
            mae <= (1 - MIN_SKILL_VS_BASELINE) * min(baselines),
            min(baselines),
        ),
        "has_intervals": (challenger.get("calibrated", False), None),
    }
    if current is not None:
        reference = current["holdout"]["overall"]["model"]["mae_mw"]
        checks["not_worse_than_champion"] = (mae <= (1 + MAX_DEGRADATION) * reference, reference)
    return checks


def decide(store: ArtifactStore, challenger: str) -> Decision:
    current = champion(store)
    current_meta = metadata(store, current["version"]) if current else None
    checks = check_challenger(metadata(store, challenger), current_meta)
    return Decision(
        challenger=challenger,
        champion=current["version"] if current else None,
        promote=all(passed for passed, _ in checks.values()),
        checks={name: passed for name, (passed, _) in checks.items()},
        details={name: value for name, (_, value) in checks.items()},
    )
