from __future__ import annotations

import joblib
import pandas as pd

from tests.conftest import fill_database, hourly_frame
from wattcast import training
from wattcast.config import Settings
from wattcast.evaluation import TEST_START, baselines, metrics
from wattcast.forecasting import forecast_next


def test_metrics_ignore_missing_hours() -> None:
    actual = pd.Series([100.0, 200.0, None])
    predicted = pd.Series([110.0, None, 300.0])
    assert metrics(actual, predicted) == {
        "mae_mw": 10.0,
        "rmse_mw": 10.0,
        "mape_pct": 10.0,
        "hours": 1.0,
    }


def test_baselines_only_use_the_past() -> None:
    frame = hourly_frame("2025-07-01", 24 * 60)
    reference = baselines(frame)
    assert reference.index.min() == TEST_START
    t = reference.index[200]
    assert reference.loc[t, "persistence_d1"] == frame.loc[t - pd.Timedelta(hours=24), "y"]


def test_train_beats_baselines_and_saves_a_documented_bundle(settings: Settings) -> None:
    fill_database(settings, hourly_frame("2025-05-01", 24 * 150))
    report = training.train(settings)

    assert report.scores["gradient_boosting"]["mae_mw"] < report.scores["mean_d1_d7"]["mae_mw"]
    bundle = joblib.load(settings.model_file)
    assert bundle["features"] == report.features
    assert bundle["horizon_hours"] == 24
    assert {"trained_at", "data_end", "holdout", "sklearn_version"} <= set(bundle["metadata"])


def test_forecast_covers_the_next_24_hours(settings: Settings) -> None:
    frame = hourly_frame("2025-05-01", 24 * 150)
    fill_database(settings, frame)
    training.train(settings)
    forecast = forecast_next(frame, joblib.load(settings.model_file))
    assert len(forecast) == 24
    assert forecast.index[0] == frame.index[-1] + pd.Timedelta(hours=1)
    assert forecast.between(3000, 7000).all()
