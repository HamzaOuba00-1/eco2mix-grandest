"""Feature engineering. Every feature at hour T only uses consumption known at T - HORIZON."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from wattcast.config import LOCAL_TZ

HORIZON = 24  # hours between the newest value used and the hour being forecast
LAGS: tuple[int, ...] = (24, 25, 26, 48, 72, 168, 336)
WINDOWS: tuple[int, ...] = (24, 168)


def french_holidays(index: pd.DatetimeIndex) -> set[object]:
    """French public holidays for every year the index covers (no hard-coded range)."""
    local = index.tz_convert(LOCAL_TZ)
    years = range(int(local.year.min()), int(local.year.max()) + 1)
    return set(holidays.country_holidays("FR", years=years).keys())


def build_features(frame: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Add lag, rolling, calendar and cyclical features to a frame with y, month, weekday, hour.

    The index must be a complete hourly UTC DatetimeIndex (missing hours as NaN rows).
    """
    if any(lag < horizon for lag in LAGS):
        raise ValueError(f"Every lag must be >= horizon ({horizon} h)")

    out = frame.copy()
    index = pd.DatetimeIndex(out.index)

    for lag in LAGS:
        out[f"lag_{lag}"] = out["y"].shift(lag)

    known = out["y"].shift(horizon)  # nothing more recent than T - horizon
    for window in WINDOWS:
        out[f"mean_{window}"] = known.rolling(window).mean()
    out["min_24"] = known.rolling(24).min()
    out["max_24"] = known.rolling(24).max()
    out["range_24"] = out["max_24"] - out["min_24"]

    local = index.tz_convert(LOCAL_TZ)
    out["day_of_year"] = local.dayofyear
    out["weekend"] = (out["weekday"] >= 5).astype(int)
    out["holiday"] = pd.Series(local.date, index=out.index).isin(french_holidays(index)).astype(int)

    # Cyclical encoding: 23:00 and 00:00 must be close.
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["year_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["year_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)
    return out


def feature_names(frame: pd.DataFrame) -> list[str]:
    """Model inputs: every column except the target."""
    return [column for column in frame.columns if column != "y"]
