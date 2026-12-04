"""Produce the forecast for the hours that follow the last observation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from wattcast.features import build_features
from wattcast.storage import add_calendar


def forecast_next(frame: pd.DataFrame, bundle: dict[str, Any]) -> pd.Series:
    """Forecast the `horizon_hours` hours after the last observed hour.

    Each forecast hour T uses only values up to T - horizon, all of which are observed.
    """
    horizon = int(bundle["horizon_hours"])
    observed = frame[frame["y"].notna()]
    last = pd.Timestamp(observed.index.max())
    future = pd.date_range(last + pd.Timedelta(hours=1), periods=horizon, freq="1h", tz="UTC")

    extended = frame.loc[:last, ["y"]].reindex(frame.loc[:last].index.union(future))
    features = build_features(add_calendar(extended), horizon).loc[future, bundle["features"]]
    values = bundle["model"].predict(features)
    return pd.Series(values, index=future, name="forecast_mw")
