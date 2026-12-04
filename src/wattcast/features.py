"""Day-ahead forecasting setup and features.

WattCast forecasts every hour of local day D in a single forecast issued on day D-1 at
12:00 Europe/Paris, like an operational day-ahead forecast. At issue time the newest
complete hour that can be relied on is 10:00-11:00 local (one hour of publication delay),
so the horizon of a target hour ranges from 14 h (00:00 on D) to 37 h (23:00 on D),
38 h on the day clocks go back.

Every feature of a target hour uses only consumption up to that cutoff ("last known hour").
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from wattcast.config import LOCAL_TZ

ISSUE_HOUR_LOCAL = 12
PUBLICATION_DELAY_HOURS = 1
# Lags measured from the target hour. All are >= 48 h, hence always before the cutoff (<= 37 h).
TARGET_LAGS: tuple[int, ...] = (48, 72, 168, 336)
HOUR = pd.Timedelta(hours=1)


def french_holidays(index: pd.DatetimeIndex) -> set[object]:
    """French public holidays for every year the index covers (no hard-coded range)."""
    local = index.tz_convert(LOCAL_TZ)
    years = range(int(local.year.min()), int(local.year.max()) + 1)
    return set(holidays.country_holidays("FR", years=years).keys())


def issue_times(targets: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Issue time (UTC) of the forecast covering each target hour: 12:00 local, the day before."""
    local = targets.tz_convert(LOCAL_TZ)
    day = local.tz_localize(None).normalize()
    issue_local = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=ISSUE_HOUR_LOCAL)).tz_localize(
        LOCAL_TZ
    )  # 12:00 is never ambiguous: clocks change at night
    return issue_local.tz_convert("UTC")


def last_known_hours(issues: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Start (UTC) of the newest hour whose value is available at each issue time."""
    return issues - (1 + PUBLICATION_DELAY_HOURS) * HOUR


def local_day_hours(day: pd.Timestamp) -> pd.DatetimeIndex:
    """The 23, 24 or 25 hours (UTC) of one local calendar day."""
    start = pd.Timestamp(day.date()).tz_localize(LOCAL_TZ)
    end = (pd.Timestamp(day.date()) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    return pd.date_range(start, end, freq="1h", inclusive="left").tz_convert("UTC")


def _at(series: pd.Series, when: pd.DatetimeIndex) -> np.ndarray:
    return series.reindex(when).to_numpy(dtype=float)


def build_features(y: pd.Series, targets: pd.DatetimeIndex) -> pd.DataFrame:
    """Features for each target hour, using only values known at that target's issue time.

    y: hourly consumption (MW) on a UTC index; values after a cutoff are simply ignored.
    targets: UTC hours to forecast (they may lie beyond the end of y).
    """
    targets = pd.DatetimeIndex(targets)
    known_until = last_known_hours(issue_times(targets))

    grid = pd.date_range(
        min(y.index.min(), (targets - max(TARGET_LAGS) * HOUR).min()),
        max(y.index.max(), targets.max()),
        freq="1h",
        tz="UTC",
    )
    series = y.reindex(grid).astype(float)

    out = pd.DataFrame(index=targets)
    out["horizon_hours"] = ((targets - known_until) / HOUR).astype(float)

    for lag in TARGET_LAGS:
        out[f"lag_{lag}"] = _at(series, targets - lag * HOUR)
    # Same hour the day before: known for the night and morning hours only.
    day_before = targets - 24 * HOUR
    out["same_hour_d1"] = np.where(day_before <= known_until, _at(series, day_before), np.nan)

    # Recent level, measured on the window that ends at the last known hour.
    out["last_known"] = _at(series, known_until)
    for window in (24, 168):
        rolling = series.rolling(window, min_periods=window // 2).mean()
        out[f"mean_{window}"] = _at(rolling, known_until)
    out["min_24"] = _at(series.rolling(24, min_periods=12).min(), known_until)
    out["max_24"] = _at(series.rolling(24, min_periods=12).max(), known_until)

    local = targets.tz_convert(LOCAL_TZ)
    out["month"] = local.month
    out["weekday"] = local.dayofweek
    out["hour"] = local.hour
    out["day_of_year"] = local.dayofyear
    out["weekend"] = (local.dayofweek >= 5).astype(int)
    out["holiday"] = pd.Series(local.date, index=targets).isin(french_holidays(targets)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["year_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["year_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)
    return out


def target_days(targets: pd.DatetimeIndex) -> pd.Index:
    """Local calendar day of each target hour."""
    return pd.Index(targets.tz_convert(LOCAL_TZ).date)
