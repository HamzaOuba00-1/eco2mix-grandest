"""Prediction intervals by adaptive split conformal prediction on past forecast errors.

For each forecast, the interval comes from the relative errors (y - forecast) / forecast of
the previous CALIBRATION_DAYS of forecasts whose actuals are known at issue time (target days
up to D-2), taken separately for each horizon group (Mondrian conformal prediction): errors
grow with the horizon. Errors are autocorrelated and their level changes with the season, so
the nominal miscoverage is adapted after each batch of forecasts, as in Adaptive Conformal
Inference (Gibbs and Candes, 2021): alpha <- alpha + rate * (target - observed miscoverage).

The method (relative errors, 4 horizon groups, 84 days, rate 0.05) was chosen among about ten
variants on the 2024-12 to 2026-12 backtest; see the README for the measured coverage.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from wattcast.config import LOCAL_TZ
from wattcast.evaluation import SEASONS
from wattcast.features import target_days

LEVELS: tuple[float, ...] = (0.8, 0.95)
HORIZON_BINS: tuple[float, ...] = (0, 18, 24, 30, 40)
CALIBRATION_DAYS = 84
MIN_CALIBRATION_DAYS = 70  # fewer known days: no interval rather than an unreliable one
ADAPTATION_RATE = 0.05

Calibration = dict[str, Any]  # JSON-friendly: stored in the model bundle


def horizon_group(horizons: pd.Series | np.ndarray) -> np.ndarray:
    """Index of the horizon group (0 to len(HORIZON_BINS) - 2) of each horizon in hours."""
    groups: np.ndarray = np.digitize(
        np.asarray(horizons, dtype=float), HORIZON_BINS[1:-1], right=True
    ).astype(int)
    return groups


def column(kind: str, level: float) -> str:
    return f"{kind}_{round(level * 100)}"


def _quantiles(errors: np.ndarray, alpha: float) -> tuple[float, float]:
    """Conformal bounds of relative errors for a two-sided miscoverage alpha."""
    n = len(errors)
    alpha = float(np.clip(alpha, 1e-3, 0.999))
    low = max(0.0, np.floor((n + 1) * alpha / 2) / n)
    high = min(1.0, np.ceil((n + 1) * (1 - alpha / 2)) / n)
    return (
        float(np.quantile(errors, low, method="lower")),
        float(np.quantile(errors, high, method="higher")),
    )


def calibrate(history: pd.DataFrame, alphas: dict[float, float]) -> Calibration | None:
    """Bounds of relative errors per level and horizon group, from known past forecasts.

    history: columns y, model and horizon_hours, over the calibration window.
    """
    known = history.dropna(subset=["y", "model"])
    if target_days(pd.DatetimeIndex(known.index)).nunique() < MIN_CALIBRATION_DAYS:
        return None
    errors = ((known["y"] - known["model"]) / known["model"]).to_numpy()
    groups = horizon_group(known["horizon_hours"])
    bounds = {}
    for level in LEVELS:
        bounds[str(level)] = [
            _quantiles(errors[groups == g], alphas[level]) for g in range(len(HORIZON_BINS) - 1)
        ]
    return {
        "method": "adaptive split conformal, relative errors, by horizon group",
        "calibration_days": CALIBRATION_DAYS,
        "horizon_bins": list(HORIZON_BINS),
        "alphas": {str(level): alphas[level] for level in LEVELS},
        "bounds": bounds,
        "calibrated_until": pd.DatetimeIndex(known.index).max().isoformat(),
    }


def apply(forecast: pd.Series, horizons: pd.Series, calibration: Calibration) -> pd.DataFrame:
    """Interval bounds (MW) around a forecast, one column per level and side."""
    groups = horizon_group(horizons)
    out = pd.DataFrame(index=forecast.index)
    values = forecast.to_numpy(dtype=float)
    for level in LEVELS:
        bounds = np.array(calibration["bounds"][str(level)])  # groups x (low, high)
        out[column("lower", level)] = values * (1 + bounds[groups, 0])
        out[column("upper", level)] = values * (1 + bounds[groups, 1])
    return out


def _window(predictions: pd.DataFrame, days: pd.Index, last_known: object) -> pd.DataFrame:
    start = pd.Timestamp(str(last_known)) - pd.Timedelta(days=CALIBRATION_DAYS - 1)
    mask = (days <= last_known) & (days >= start.date())
    return predictions[mask]


def add_intervals(predictions: pd.DataFrame) -> tuple[pd.DataFrame, Calibration | None]:
    """Intervals for a backtest, issued origin by origin with only errors known at issue time.

    Returns the predictions with lower_/upper_ columns (NaN while fewer than
    MIN_CALIBRATION_DAYS are known), and the calibration to use for the next forecast.
    """
    out = predictions.copy()
    for level in LEVELS:
        out[column("lower", level)] = np.nan
        out[column("upper", level)] = np.nan
    days = target_days(pd.DatetimeIndex(out.index))
    alphas = {level: 1 - level for level in LEVELS}
    pending: list[pd.Index] = []  # row labels of issued intervals awaiting their actuals

    def adapt(last_known: object) -> None:
        for labels in [p for p in pending if days[out.index.isin(p)].max() <= last_known]:
            batch = out.loc[labels].dropna(subset=["y"])
            for level in LEVELS:
                lower, upper = batch[column("lower", level)], batch[column("upper", level)]
                missed = 1 - float(((batch["y"] >= lower) & (batch["y"] <= upper)).mean())
                alphas[level] += ADAPTATION_RATE * ((1 - level) - missed)
            pending.remove(labels)

    for origin in sorted(out["origin"].unique()):
        last_known = (pd.Timestamp(origin) - pd.Timedelta(days=2)).date()
        adapt(last_known)
        calibration = calibrate(_window(out, days, last_known), alphas)
        if calibration is None:
            continue
        rows = out["origin"] == origin
        bounds = apply(out.loc[rows, "model"], out.loc[rows, "horizon_hours"], calibration)
        out.loc[rows, bounds.columns] = bounds
        pending.append(out.index[rows])

    final = days.max()
    adapt(final)
    return out, calibrate(_window(out, days, final), alphas)


def coverage(predictions: pd.DataFrame) -> dict[str, Any]:
    """Share of actuals inside each interval, and mean width, overall and by group."""
    covered = predictions.dropna(subset=["y", column("lower", LEVELS[0])])
    local = pd.DatetimeIndex(covered.index).tz_convert(LOCAL_TZ)
    seasons = pd.Series(local.month, index=covered.index).map(SEASONS)
    labels = [f"({a:g}, {b:g}]" for a, b in pairwise(HORIZON_BINS)]
    groups = pd.Series(horizon_group(covered["horizon_hours"]), index=covered.index).map(
        dict(enumerate(labels))
    )
    result: dict[str, Any] = {
        "first_hour_utc": pd.DatetimeIndex(covered.index).min().isoformat(),
        "hours": len(covered),
    }
    for level in LEVELS:
        lower, upper = covered[column("lower", level)], covered[column("upper", level)]
        inside = (covered["y"] >= lower) & (covered["y"] <= upper)
        result[str(level)] = {
            "coverage_pct": round(100 * float(inside.mean()), 1),
            "mean_width_mw": round(float((upper - lower).mean()), 1),
            "coverage_by_season_pct": (100 * inside.groupby(seasons).mean()).round(1).to_dict(),
            "coverage_by_horizon_pct": (100 * inside.groupby(groups).mean()).round(1).to_dict(),
        }
    return result
