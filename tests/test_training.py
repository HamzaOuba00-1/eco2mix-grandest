from __future__ import annotations

from datetime import date
from typing import Any

import joblib
import pandas as pd
import pytest

from tests.conftest import fill_database, hourly_frame
from wattcast import backtest, modeling, training
from wattcast.config import Settings
from wattcast.evaluation import baselines, bootstrap_mae, climatology_profile, metrics, summarize
from wattcast.forecasting import forecast_day, latest_target_day

HOUR = pd.Timedelta(hours=1)


def test_metrics_ignore_missing_hours() -> None:
    actual = pd.Series([100.0, 200.0, None])
    predicted = pd.Series([110.0, None, 300.0])
    assert metrics(actual, predicted) == {
        "mae_mw": 10.0,
        "rmse_mw": 10.0,
        "mape_pct": 10.0,
        "hours": 1.0,
    }


def test_day_ahead_baselines_use_d2_and_d7() -> None:
    y = hourly_frame("2025-01-01", 24 * 40)["y"]
    targets = pd.DatetimeIndex(y.index[-24:])
    reference = baselines(y, targets, climatology_profile(y))
    t = targets[5]
    assert reference.loc[t, "persistence_d2"] == y[t - 48 * HOUR]
    assert reference.loc[t, "persistence_d7"] == y[t - 168 * HOUR]
    assert reference["climatology"].notna().all()


def test_backtest_never_trains_on_the_day_before_the_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Day O-1 is only partly known at the first issue time (O-1, 12:00): training on it leaks."""
    y = hourly_frame("2025-01-01", 24 * 90)["y"]
    trained_until: list[pd.Timestamp] = []
    real_model = modeling.new_model

    def spy() -> Any:
        model = real_model()
        fit = model.fit

        def recording_fit(features: pd.DataFrame, target: pd.Series) -> Any:
            trained_until.append(pd.DatetimeIndex(features.index).max())
            return fit(features, target)

        model.fit = recording_fit
        return model

    monkeypatch.setattr(backtest, "new_model", spy)
    predictions = backtest.run(y, date(2025, 3, 1), date(2025, 3, 14), every_days=7)

    assert predictions["origin"].nunique() == 2
    assert len(predictions) == 14 * 24
    # first origin 2025-03-01: last training hour is 2025-02-27 23:00 Paris (22:00 UTC)
    assert trained_until[0] == pd.Timestamp("2025-02-27 22:00", tz="UTC")


def test_summary_and_bootstrap_are_consistent() -> None:
    y = hourly_frame("2025-01-01", 24 * 90)["y"]
    predictions = backtest.run(y, date(2025, 3, 1), every_days=14)
    summary = summarize(predictions)
    low, high = summary["mae_ci95_mw"]
    assert low <= summary["overall"]["model"]["mae_mw"] <= high
    assert summary["best_baseline"] in summary["overall"]
    assert bootstrap_mae(predictions, "model", "model") == (0.0, 0.0)


def test_train_saves_a_documented_day_ahead_bundle(settings: Settings) -> None:
    fill_database(settings, hourly_frame("2025-05-01", 24 * 150))
    report = training.train(settings)
    overall = report.summary["overall"]
    assert overall["model"]["mae_mw"] < overall["mean_d2_d7"]["mae_mw"]
    bundle = joblib.load(settings.model_file)
    assert bundle["kind"] == "day-ahead"
    assert bundle["features"] == report.features
    assert {"trained_at", "data_end", "holdout", "sklearn_version"} <= set(bundle["metadata"])


def test_forecast_covers_a_whole_local_day(settings: Settings) -> None:
    frame = hourly_frame("2025-05-01", 24 * 150)
    fill_database(settings, frame)
    training.train(settings)
    bundle = joblib.load(settings.model_file)
    day = frame.index[-1].tz_convert("Europe/Paris").date()
    result = forecast_day(frame["y"], bundle, day)
    assert len(result.values) == 24
    assert result.complete_inputs
    assert result.values.between(3000, 7000).all()


def test_latest_target_day_switches_at_noon_paris() -> None:
    assert latest_target_day(pd.Timestamp("2026-12-04 10:59", tz="UTC")) == date(2026, 12, 4)
    assert latest_target_day(pd.Timestamp("2026-12-04 11:00", tz="UTC")) == date(2026, 12, 5)
