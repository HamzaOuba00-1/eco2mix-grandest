"""Day-ahead setup: no feature may use data after the issue-time cutoff."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wattcast.features import (
    build_features,
    french_holidays,
    issue_times,
    last_known_hours,
    local_day_hours,
)

HOUR = pd.Timedelta(hours=1)


def series(hours: int = 2000, start: str = "2024-01-01") -> pd.Series:
    index = pd.date_range(start, periods=hours, freq="1h", tz="UTC")
    return pd.Series(np.arange(hours, dtype=float), index=index)


def test_issue_time_is_noon_paris_the_day_before() -> None:
    # 2024-07-02 00:00 in Paris (UTC+2) is 2024-07-01 22:00 UTC
    targets = pd.DatetimeIndex([pd.Timestamp("2024-07-01 22:00", tz="UTC")])
    assert issue_times(targets)[0] == pd.Timestamp("2024-07-01 10:00", tz="UTC")
    assert last_known_hours(issue_times(targets))[0] == pd.Timestamp("2024-07-01 08:00", tz="UTC")


def test_local_days_have_23_24_or_25_hours() -> None:
    assert len(local_day_hours(pd.Timestamp("2024-03-31"))) == 23
    assert len(local_day_hours(pd.Timestamp("2024-06-15"))) == 24
    assert len(local_day_hours(pd.Timestamp("2024-10-27"))) == 25


def test_horizons_range_from_14_to_38_hours() -> None:
    y = series()
    for day, longest in (("2024-02-01", 37), ("2024-10-27", 38)):
        horizons = build_features(y, local_day_hours(pd.Timestamp(day)))["horizon_hours"]
        assert horizons.min() == 14
        assert horizons.max() == longest


def test_changing_data_after_the_cutoff_changes_no_feature() -> None:
    """The decisive leakage test, covering every feature of every hour of a target day."""
    y = series()
    targets = local_day_hours(pd.Timestamp("2024-02-20"))
    cutoff = last_known_hours(issue_times(targets[:1]))[0]
    altered = y.copy()
    altered[altered.index > cutoff] = -1.0
    pd.testing.assert_frame_equal(build_features(y, targets), build_features(altered, targets))


def test_same_hour_yesterday_only_when_known() -> None:
    features = build_features(series(), local_day_hours(pd.Timestamp("2024-02-20")))
    local_hours = pd.DatetimeIndex(features.index).tz_convert("Europe/Paris").hour
    known = features["same_hour_d1"].notna()
    # cutoff = 10:00 on D-1: the same hour on D-1 is known for 00:00..10:00 only
    assert set(local_hours[known]) == set(range(11))


def test_forecasting_beyond_the_data() -> None:
    """Targets may lie after the last observation (that is how the next day is forecast)."""
    y = series(hours=24 * 40)
    tomorrow = local_day_hours(pd.Timestamp(y.index[-1].tz_convert("Europe/Paris").date()))
    features = build_features(y.loc[: y.index[-1] - 10 * HOUR], tomorrow)
    assert len(features) == len(tomorrow)
    assert features["last_known"].notna().all()


def test_holidays_are_not_limited_to_a_fixed_range() -> None:
    """Regression: holidays were hard-coded up to 2027, so 2028+ silently had none."""
    features = build_features(
        series(start="2029-12-01"), local_day_hours(pd.Timestamp("2030-01-01"))
    )
    assert features["holiday"].all()
    assert len(french_holidays(pd.DatetimeIndex(features.index))) >= 11


def test_feature_list_is_stable() -> None:
    names = list(build_features(series(), local_day_hours(pd.Timestamp("2024-02-20"))).columns)
    assert len(names) == 21
    assert names[0] == "horizon_hours"
