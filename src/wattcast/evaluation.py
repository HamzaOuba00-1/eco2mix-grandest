"""Error metrics and reference baselines."""

from __future__ import annotations

import pandas as pd

TEST_START = pd.Timestamp("2025-08-01", tz="UTC")  # everything after is used only for evaluation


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


def baselines(frame: pd.DataFrame, test_start: pd.Timestamp = TEST_START) -> pd.DataFrame:
    """Four reference forecasts for every test hour, each using data known 24 h ahead.

    frame needs y, month, weekday, hour on a complete hourly UTC index.
    """
    train = frame[frame.index < test_start]
    test = frame[frame.index >= test_start]

    same_hour_yesterday = frame["y"].shift(24).reindex(test.index)
    same_hour_last_week = frame["y"].shift(168).reindex(test.index)

    keys = ["month", "weekday", "hour"]
    profile = train.groupby(keys)["y"].mean().rename("climatology")
    climatology = test[keys].join(profile, on=keys)["climatology"]

    return pd.DataFrame(
        {
            "persistence_d1": same_hour_yesterday,
            "persistence_d7": same_hour_last_week,
            "mean_d1_d7": (same_hour_yesterday + same_hour_last_week) / 2,
            "climatology": climatology,
        },
        index=test.index,
    )
