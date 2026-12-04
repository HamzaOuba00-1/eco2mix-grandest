from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wattcast import storage, training
from wattcast.config import MEASURES, Settings
from wattcast.storage import add_calendar


def hourly_frame(start: str, hours: int, seed: int = 0) -> pd.DataFrame:
    """Realistic-looking hourly series: daily and weekly cycles plus noise, in MW."""
    index = pd.date_range(start, periods=hours, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    y = 5000 + 600 * np.sin(2 * np.pi * t / 24) + 200 * np.sin(2 * np.pi * t / 168)
    return add_calendar(pd.DataFrame({"y": y + rng.normal(0, 30, hours)}, index=index))


def as_rows(frame: pd.DataFrame, source: str = "historical") -> pd.DataFrame:
    """Turn a y series into rows shaped like the consumption table."""
    rows = pd.DataFrame({"date_heure": frame.index, "consommation": frame["y"].to_numpy()})
    for column in MEASURES[1:]:
        rows[column] = 0.0
    rows["source"] = source
    return rows


@pytest.fixture(autouse=True)
def fast_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests check behaviour, not accuracy: a small, fast model is enough."""
    monkeypatch.setitem(training.HYPERPARAMETERS, "max_iter", 40)
    monkeypatch.setitem(training.HYPERPARAMETERS, "learning_rate", 0.3)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    monkeypatch.setenv("WATTCAST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("WATTCAST_MODELS_DIR", str(tmp_path / "models"))
    yield Settings()


def fill_database(settings: Settings, frame: pd.DataFrame) -> None:
    with storage.connect(settings.database_file) as con:
        storage.upsert(con, as_rows(frame), overwrite=False)
