from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wattcast import registry
from wattcast.artifacts import LocalStore


def bundle(trained_at: str, mae: float, best_baseline: float = 300.0) -> dict[str, Any]:
    overall = {
        "model": {"mae_mw": mae},
        "mean_d2_d7": {"mae_mw": best_baseline},
        "climatology": {"mae_mw": best_baseline + 50},
    }
    return {
        "model": "a fitted model",
        "features": ["lag_48"],
        "metadata": {"trained_at": trained_at, "holdout": {"overall": overall}, "calibrated": True},
    }


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    return LocalStore(tmp_path)


@pytest.fixture(autouse=True)
def production_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "MIN_SKILL_VS_BASELINE", 0.20)


def test_versions_are_immutable(store: LocalStore) -> None:
    version = registry.register(store, bundle("2026-12-04T10:00:00+00:00", 150))
    assert version == "20261204T100000Z"
    assert registry.load(store, version)["model"] == "a fitted model"
    assert registry.metadata(store, version)["holdout"]["overall"]["model"]["mae_mw"] == 150


def test_trainings_in_the_same_second_get_distinct_versions(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: on a fast CI runner, two `wattcast train` in a row collided."""
    first = registry.register(store, bundle("2026-12-04T10:00:00+00:00", 150))
    second = registry.register(store, bundle("2026-12-04T10:00:00.700+00:00", 999))
    assert (first, second) == ("20261204T100000Z", "20261204T100000Z-2")
    assert registry.versions(store) == [first, second]
    assert registry.metadata(store, first)["holdout"]["overall"]["model"]["mae_mw"] == 150
    assert registry.metadata(store, second)["version"] == second

    monkeypatch.setattr(registry, "MAX_SAME_SECOND", 2)
    with pytest.raises(registry.RegistryError, match="already exist"):
        registry.register(store, bundle("2026-12-04T10:00:00+00:00", 1))


def test_first_model_is_promoted_if_it_beats_the_baselines(store: LocalStore) -> None:
    good = registry.register(store, bundle("2026-12-01T10:00:00+00:00", 150))
    assert registry.decide(store, good).promote
    weak = registry.register(store, bundle("2026-12-02T10:00:00+00:00", 260))
    decision = registry.decide(store, weak)
    assert not decision.promote
    assert decision.checks["beats_best_baseline"] is False


def test_challenger_must_not_be_much_worse_than_the_champion(store: LocalStore) -> None:
    champion = registry.register(store, bundle("2026-12-01T10:00:00+00:00", 150))
    registry.promote(store, champion, "first")
    slightly_worse = registry.register(store, bundle("2026-12-08T10:00:00+00:00", 160))
    assert registry.decide(store, slightly_worse).promote
    much_worse = registry.register(store, bundle("2026-12-15T10:00:00+00:00", 180))
    decision = registry.decide(store, much_worse)
    assert decision.champion == champion
    assert decision.checks == {
        "finite_holdout_mae": True,
        "beats_best_baseline": True,
        "has_intervals": True,
        "not_worse_than_champion": False,
    }


def test_rollback_restores_the_previous_champion(store: LocalStore) -> None:
    first = registry.register(store, bundle("2026-12-01T10:00:00+00:00", 150))
    second = registry.register(store, bundle("2026-12-08T10:00:00+00:00", 148))
    with pytest.raises(registry.RegistryError, match="No champion"):
        registry.rollback(store, "nothing yet")
    registry.promote(store, first, "first")
    with pytest.raises(registry.RegistryError, match="No earlier"):
        registry.rollback(store, "nothing earlier")
    registry.promote(store, second, "weekly retraining")

    pointer = registry.rollback(store, "online MAE degraded")
    assert pointer["version"] == first
    assert [e["action"] for e in pointer["history"]] == ["promote", "promote", "rollback"]
    assert registry.versions(store) == [first, second]


def test_promoting_an_unknown_version_fails(store: LocalStore) -> None:
    with pytest.raises(registry.RegistryError, match="Unknown"):
        registry.promote(store, "20990101T000000Z", "typo")


def test_local_store_refuses_to_overwrite_when_asked(store: LocalStore) -> None:
    assert store.write_bytes("a/b.json", b"1", if_absent=True)
    assert not store.write_bytes("a/b.json", b"2", if_absent=True)
    assert store.read_bytes("a/b.json") == b"1"
    assert store.write_bytes("a/b.json", b"3")
    assert store.read_bytes("a/b.json") == b"3"
    assert store.list("a/") == ["a/b.json"]
    assert store.list("missing/") == []
