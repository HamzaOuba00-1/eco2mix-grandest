"""Runtime configuration, read from environment variables prefixed with WATTCAST_."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGION = "Grand Est"
LOCAL_TZ = "Europe/Paris"

# Measures published by eCO2mix for each region, in MW.
MEASURES: tuple[str, ...] = (
    "consommation",
    "thermique",
    "nucleaire",
    "eolien",
    "solaire",
    "hydraulique",
    "pompage",
    "bioenergies",
    "ech_physiques",
)


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    """Paths and thresholds. Every field can be overridden by an environment variable."""

    data_dir: Path = field(
        default_factory=lambda: _env_path("WATTCAST_DATA_DIR", PROJECT_ROOT / "data")
    )
    # Models, issued forecasts and monitoring: a local folder or gs://bucket/prefix.
    artifacts_uri: str = field(
        default_factory=lambda: os.environ.get(
            "WATTCAST_ARTIFACTS_URI", str(PROJECT_ROOT / "artifacts")
        )
    )
    # Production (Cloud Run has no persistent disk): download the database and the weather
    # from the artifact store before working, upload them after (see datasync).
    sync_data: bool = field(default_factory=lambda: os.environ.get("WATTCAST_SYNC_DATA") == "1")
    # Data older than this (hours since the last complete hour) is considered stale.
    max_data_age_hours: float = field(
        default_factory=lambda: _env_float("WATTCAST_MAX_DATA_AGE_HOURS", 6.0)
    )

    @property
    def raw_history_file(self) -> Path:
        return self.data_dir / "raw" / "history.json"

    @property
    def history_file(self) -> Path:
        return self.data_dir / "history.parquet"

    @property
    def database_file(self) -> Path:
        return self.data_dir / "wattcast.duckdb"

    @property
    def weather_dir(self) -> Path:
        return self.data_dir / "weather"


def get_settings() -> Settings:
    """Build settings from the current environment (read at call time, not import time)."""
    return Settings()
