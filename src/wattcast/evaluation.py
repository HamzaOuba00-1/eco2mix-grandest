"""Error metrics, day-ahead baselines and the breakdowns used in evaluation reports."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wattcast.config import LOCAL_TZ
from wattcast.features import HOUR

SEASONS = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}  # fmt: skip
BASELINES: tuple[str, ...] = ("persistence_d2", "persistence_d7", "mean_d2_d7", "climatology")


def metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """MAE, RMSE (MW) and MAPE (%) on the hours where both series are defined."""
    mask = actual.notna() & predicted.notna()
    truth, guess = actual[mask], predicted[mask]
    error = truth - guess
    return {
        "mae_mw": float(error.abs().mean()),
        "rmse_mw": float((error**2).mean() ** 0.5),
        "mape_pct": float((error.abs() / truth).mean() * 100),
        "hours": float(mask.sum()),
    }


def climatology_profile(y: pd.Series) -> pd.Series:
    """Mean consumption by local (month, weekday, hour), learnt on the series given."""
    local = pd.DatetimeIndex(y.index).tz_convert(LOCAL_TZ)
    keys = [local.month, local.dayofweek, local.hour]
    return y.groupby(keys).mean()


def baselines(y: pd.Series, targets: pd.DatetimeIndex, profile: pd.Series) -> pd.DataFrame:
    """Reference forecasts available at day-ahead issue time (D-1 at 12:00).

    'Same hour yesterday' is not available for most hours of D at issue time, so the
    persistence baselines use two days (D-2) and one week (D-7) back.
    """
    d2 = y.reindex(targets - 48 * HOUR).to_numpy(dtype=float)
    d7 = y.reindex(targets - 168 * HOUR).to_numpy(dtype=float)
    local = targets.tz_convert(LOCAL_TZ)
    keys = pd.MultiIndex.from_arrays([local.month, local.dayofweek, local.hour])
    return pd.DataFrame(
        {
            "persistence_d2": d2,
            "persistence_d7": d7,
            "mean_d2_d7": (d2 + d7) / 2,
            "climatology": profile.reindex(keys).to_numpy(dtype=float),
        },
        index=targets,
    )


def _daily_blocks(predictions: pd.DataFrame, column: str) -> pd.DataFrame:
    """Per local day: sum of absolute errors and number of hours (for block bootstrap)."""
    error = (predictions["y"] - predictions[column]).abs()
    day = pd.DatetimeIndex(predictions.index).tz_convert(LOCAL_TZ).date
    return error.groupby(day).agg(["sum", "count"])


def bootstrap_mae(
    predictions: pd.DataFrame,
    column: str,
    reference: str | None = None,
    samples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95 % interval of the MAE (or of MAE(column) - MAE(reference)), resampling whole days.

    Resampling days rather than hours keeps the strong hour-to-hour correlation of errors.
    """
    rows = predictions.dropna(subset=["y", column] + ([reference] if reference else []))
    blocks = _daily_blocks(rows, column)
    other = _daily_blocks(rows, reference) if reference else None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(blocks), size=(samples, len(blocks)))
    sums, counts = blocks["sum"].to_numpy(), blocks["count"].to_numpy()
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    if other is not None:
        values = values - other["sum"].to_numpy()[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def daily_peak_errors(predictions: pd.DataFrame, column: str) -> dict[str, float]:
    """Error on each day's peak: its level (MW) and its timing (hours)."""
    local = pd.DatetimeIndex(predictions.index).tz_convert(LOCAL_TZ)
    frame = predictions[["y", column]].assign(day=local.date, hour=local.hour).dropna()
    level_errors, timing_errors = [], []
    for _, day in frame.groupby("day"):
        if len(day) < 23:
            continue
        actual = day["y"].to_numpy(dtype=float)
        forecast = day[column].to_numpy(dtype=float)
        hours = day["hour"].to_numpy()
        level_errors.append(abs(actual.max() - forecast.max()))
        timing_errors.append(abs(int(hours[actual.argmax()]) - int(hours[forecast.argmax()])))
    return {
        "peak_level_mae_mw": float(np.mean(level_errors)),
        "peak_timing_mae_hours": float(np.mean(timing_errors)),
        "days": float(len(level_errors)),
    }


def summarize(predictions: pd.DataFrame, model: str = "model") -> dict[str, Any]:
    """Every figure of an evaluation report, from a frame with y, the model and the baselines."""
    columns = [model, *BASELINES]
    overall = {name: metrics(predictions["y"], predictions[name]) for name in columns}
    best = min(BASELINES, key=lambda name: overall[name]["mae_mw"])

    local = pd.DatetimeIndex(predictions.index).tz_convert(LOCAL_TZ)
    error = (predictions["y"] - predictions[model]).abs()
    best_error = (predictions["y"] - predictions[best]).abs()
    seasons = pd.Series(local.month, index=predictions.index).map(SEASONS)
    peak_hours = predictions["y"] >= predictions["y"].quantile(0.95)

    return {
        "overall": overall,
        "best_baseline": best,
        "skill_vs_best_baseline_pct": 100
        * (1 - overall[model]["mae_mw"] / overall[best]["mae_mw"]),
        "mae_ci95_mw": bootstrap_mae(predictions, model),
        "mae_difference_vs_best_baseline_ci95_mw": bootstrap_mae(predictions, model, best),
        "mae_by_season_mw": {
            "model": error.groupby(seasons).mean().round(1).to_dict(),
            best: best_error.groupby(seasons).mean().round(1).to_dict(),
        },
        "mae_by_local_hour_mw": error.groupby(local.hour).mean().round(1).to_dict(),
        "mae_by_horizon_mw": error.groupby(
            pd.cut(predictions["horizon_hours"], [0, 18, 24, 30, 40]), observed=True
        )
        .mean()
        .round(1)
        .rename(index=str)
        .to_dict(),
        "mae_top5pct_load_hours_mw": {
            "model": float(error[peak_hours].mean()),
            best: float(best_error[peak_hours].mean()),
        },
        "daily_peak": {
            "model": daily_peak_errors(predictions, model),
            best: daily_peak_errors(predictions, best),
        },
    }
