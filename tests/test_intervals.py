from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wattcast import intervals
from wattcast.features import build_features, issue_times
from wattcast.intervals import add_intervals, calibrate, column, coverage, horizon_group

LOWER_80, UPPER_80 = column("lower", 0.8), column("upper", 0.8)


def fake_backtest(days: int, noise: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Backtest-shaped frame: weekly origins, model = y with relative Gaussian errors."""
    index = pd.date_range("2025-01-01", periods=24 * days, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    y = pd.Series(5000 + 500 * np.sin(2 * np.pi * np.arange(len(index)) / 24), index=index)
    frame = pd.DataFrame({"y": y, "model": y * (1 + rng.normal(0, noise, len(index)))})
    frame["horizon_hours"] = build_features(y, index)["horizon_hours"]
    local_days = pd.DatetimeIndex(index.tz_convert("Europe/Paris").tz_localize(None).normalize())
    first = local_days.min()
    frame["origin"] = first + pd.to_timedelta((local_days - first).days // 7 * 7, unit="D")
    frame["issue_time"] = issue_times(index)
    return frame


def test_horizon_groups_follow_the_report_bins() -> None:
    assert list(horizon_group(np.array([14, 18, 18.5, 24, 30, 38]))) == [0, 0, 1, 1, 2, 3]


def test_no_interval_without_enough_known_days() -> None:
    frame = fake_backtest(40)
    assert calibrate(frame, {0.8: 0.2, 0.95: 0.05}) is None
    with_bounds, final = add_intervals(frame)
    assert with_bounds[LOWER_80].isna().all()
    assert final is None


def test_intervals_reach_their_nominal_coverage() -> None:
    with_bounds, final = add_intervals(fake_backtest(300))
    result = coverage(with_bounds)
    assert result["0.8"]["coverage_pct"] == pytest.approx(80, abs=2)
    assert result["0.95"]["coverage_pct"] == pytest.approx(95, abs=1.5)
    assert final is not None and set(final["bounds"]) == {"0.8", "0.95"}


def test_intervals_only_use_errors_known_at_issue_time() -> None:
    """Changing actuals from day O-1 on must not change the intervals issued for origin O."""
    frame = fake_backtest(150)
    origin = sorted(frame["origin"].unique())[14]
    reference, _ = add_intervals(frame)

    changed = frame.copy()
    days = pd.DatetimeIndex(
        pd.DatetimeIndex(changed.index).tz_convert("Europe/Paris").tz_localize(None).normalize()
    )
    late = days >= pd.Timestamp(origin) - pd.Timedelta(days=1)
    changed.loc[late, "y"] *= 1.5
    result, _ = add_intervals(changed)

    rows = frame["origin"] == origin
    assert reference.loc[rows, LOWER_80].notna().all()
    pd.testing.assert_frame_equal(
        reference.loc[rows, [LOWER_80, UPPER_80]], result.loc[rows, [LOWER_80, UPPER_80]]
    )


def test_adaptation_restores_coverage_after_errors_grow(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = fake_backtest(240, noise=0.02)
    late = frame.index >= frame.index[24 * 120]
    noisy = fake_backtest(240, noise=0.05, seed=1)
    frame.loc[late, "model"] = noisy.loc[late, "model"]  # errors grow 2.5 times

    def late_coverage(frame: pd.DataFrame) -> float:
        with_bounds, _ = add_intervals(frame)
        return float(coverage(with_bounds[late])["0.8"]["coverage_pct"])

    adaptive = late_coverage(frame)
    monkeypatch.setattr(intervals, "ADAPTATION_RATE", 0.0)
    assert adaptive > late_coverage(frame)
