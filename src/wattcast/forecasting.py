"""Produce the current day-ahead forecast exactly as it is evaluated in backtests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from wattcast.config import LOCAL_TZ
from wattcast.features import (
    ISSUE_HOUR_LOCAL,
    build_features,
    issue_times,
    last_known_hours,
    local_day_hours,
)


@dataclass(frozen=True)
class DayAheadForecast:
    target_day: date
    issued_at: pd.Timestamp  # UTC
    data_cutoff: pd.Timestamp  # start of the last hour the forecast may use, UTC
    last_observation: pd.Timestamp  # start of the last hour actually available, UTC
    values: pd.Series  # forecast MW, indexed by UTC hour

    @property
    def complete_inputs(self) -> bool:
        """False when data was missing at issue time (the forecast is then degraded)."""
        return self.last_observation >= self.data_cutoff


def latest_target_day(now: pd.Timestamp) -> date:
    """Day covered by the most recent forecast: tomorrow after 12:00 local, today before."""
    local = now.tz_convert(LOCAL_TZ)
    offset = 1 if local.hour >= ISSUE_HOUR_LOCAL else 0
    return (local + pd.Timedelta(days=offset)).date()


def forecast_day(y: pd.Series, bundle: dict[str, Any], day: date) -> DayAheadForecast:
    """Forecast every hour of local `day`, using only data known at its issue time."""
    targets = local_day_hours(pd.Timestamp(day))
    issued = issue_times(targets[:1])[0]
    cutoff = last_known_hours(pd.DatetimeIndex([issued]))[0]
    known = y.loc[:cutoff]
    features = build_features(known, targets)[bundle["features"]]
    values = pd.Series(bundle["model"].predict(features), index=targets, name="forecast_mw")
    return DayAheadForecast(
        target_day=day,
        issued_at=issued,
        data_cutoff=cutoff,
        last_observation=pd.Timestamp(known.dropna().index.max()),
        values=values,
    )
