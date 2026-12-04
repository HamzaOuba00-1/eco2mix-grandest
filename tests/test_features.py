"""No feature may carry information from after T - 24 h."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wattcast.features import HORIZON, build_features, feature_names, french_holidays
from wattcast.storage import add_calendar


def increasing(hours: int = 1000, start: str = "2020-01-01") -> pd.DataFrame:
    index = pd.date_range(start, periods=hours, freq="1h", tz="UTC")
    return add_calendar(pd.DataFrame({"y": np.arange(hours, dtype=float)}, index=index))


def test_no_feature_exceeds_value_known_at_t_minus_horizon() -> None:
    """y is 0, 1, 2, ... so a correctly built level feature can never exceed y[T-24]."""
    frame = build_features(increasing())
    ceiling = frame["y"].shift(HORIZON)
    levels = [c for c in frame.columns if c.startswith(("lag_", "mean_", "min_", "max_"))]
    assert levels
    for name in levels:
        leaks = int((frame[name] > ceiling + 1e-9).sum())
        assert leaks == 0, f"LEAK: '{name}' uses future information ({leaks} rows)"


def test_changing_the_future_does_not_change_features() -> None:
    """Stronger check, covering every feature: rewrite all values after T-24 and compare row T."""
    frame = increasing()
    t = frame.index[600]
    altered = frame.copy()
    altered.loc[altered.index > t - pd.Timedelta(hours=HORIZON), "y"] = -1.0
    original_row = build_features(frame).drop(columns="y").loc[t]
    altered_row = build_features(altered).drop(columns="y").loc[t]
    pd.testing.assert_series_equal(original_row, altered_row)


def test_lag_24_is_shifted_by_24_hours() -> None:
    frame = build_features(increasing())
    assert frame["lag_24"].iloc[100] == frame["y"].iloc[76]


def test_feature_count_matches_documentation() -> None:
    assert len(feature_names(build_features(increasing()))) == 22


def test_calendar_features() -> None:
    frame = build_features(increasing())
    assert set(frame["weekend"].unique()) <= {0, 1}
    assert frame["holiday"].sum() > 0  # 1 January 2020
    assert frame["hour_sin"].abs().max() <= 1.0


def test_holidays_are_not_limited_to_a_fixed_range() -> None:
    """Regression: holidays were hard-coded up to 2027, so 2028+ silently had none."""
    frame = build_features(increasing(hours=48, start="2030-01-01"))
    assert frame["holiday"].iloc[:23].all()
    assert len(french_holidays(pd.DatetimeIndex(frame.index))) >= 11


def test_lags_shorter_than_horizon_are_refused() -> None:
    with pytest.raises(ValueError):
        build_features(increasing(), horizon=36)
