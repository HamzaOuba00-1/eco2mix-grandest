"""Online monitoring: score the forecasts WattCast actually issued against the actuals.

Writes monitoring.json in the artifact store. The status turns "degraded" when the MAE of
the last RECENT_DAYS days exceeds the champion's backtest MAE by DEGRADATION_FACTOR, which
is the signal to investigate and, if a new version is to blame, to run `wattcast rollback`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wattcast import archive, registry, storage
from wattcast.artifacts import ArtifactStore, open_store, write_json
from wattcast.config import Settings

MONITORING = "monitoring.json"
RECENT_DAYS = 28
MIN_DAYS = 14  # fewer scored days: too early to judge
DEGRADATION_FACTOR = 1.3


def issued_points(store: ArtifactStore) -> pd.DataFrame:
    """Every archived forecast hour, with the model version and issue day."""
    rows = []
    for day in archive.issued_days(store):
        record = archive.read(store, day)
        if record is None:  # pragma: no cover - deleted between list and read
            continue
        if record.get("source", "issued") != "issued":
            continue  # backtest days are not live forecasts
        for point in record["points"]:
            rows.append(
                {
                    "timestamp": pd.Timestamp(point["timestamp"]),
                    "target_day": day,
                    "model_version": record["model_version"],
                    "forecast_mw": point["forecast_mw"],
                    "lower_80_mw": point.get("lower_80_mw", np.nan),
                    "upper_80_mw": point.get("upper_80_mw", np.nan),
                    "lower_95_mw": point.get("lower_95_mw", np.nan),
                    "upper_95_mw": point.get("upper_95_mw", np.nan),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("timestamp")


def daily_scores(points: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Per issued day: hours with actuals, MAE and interval coverage (complete days only)."""
    scored = points.join(y.rename("actual_mw"), how="left")
    scored = scored[scored["actual_mw"].notna()]
    error = (scored["actual_mw"] - scored["forecast_mw"]).abs()
    inside = {
        level: (scored["actual_mw"] >= scored[f"lower_{level}_mw"])
        & (scored["actual_mw"] <= scored[f"upper_{level}_mw"])
        for level in (80, 95)
    }
    groups = scored.groupby("target_day")
    days = pd.DataFrame(
        {
            "hours": groups.size(),
            "mae_mw": error.groupby(scored["target_day"]).mean(),
            "coverage_80_pct": 100 * inside[80].groupby(scored["target_day"]).mean(),
            "coverage_95_pct": 100 * inside[95].groupby(scored["target_day"]).mean(),
            "model_version": groups["model_version"].first(),
        }
    )
    expected = points.groupby("target_day").size()
    return days[days["hours"] == expected.reindex(days.index)]


def summarize(days: pd.DataFrame, reference_mae: float | None) -> dict[str, Any]:
    recent = days.tail(RECENT_DAYS)
    result: dict[str, Any] = {
        "scored_days": len(days),
        "recent_days": len(recent),
        "reference_backtest_mae_mw": reference_mae,
    }
    if recent.empty:
        return result | {"status": "insufficient data"}
    weights = recent["hours"]
    result |= {
        "recent_first_day": str(recent.index.min()),
        "recent_last_day": str(recent.index.max()),
        "recent_mae_mw": round(float(np.average(recent["mae_mw"], weights=weights)), 1),
        "recent_coverage_80_pct": round(
            float(np.average(recent["coverage_80_pct"].fillna(0), weights=weights)), 1
        ),
        "recent_coverage_95_pct": round(
            float(np.average(recent["coverage_95_pct"].fillna(0), weights=weights)), 1
        ),
    }
    if len(recent) < MIN_DAYS or reference_mae is None:
        result["status"] = "insufficient data"
    elif result["recent_mae_mw"] > DEGRADATION_FACTOR * reference_mae:
        result["status"] = "degraded"
    else:
        result["status"] = "ok"
    return result


def run(settings: Settings) -> dict[str, Any]:
    store = open_store(settings.artifacts_uri)
    points = issued_points(store)
    with storage.connect(settings.database_file, read_only=True) as con:
        y = storage.load_series(con)["y"]
    days = daily_scores(points, y) if not points.empty else pd.DataFrame()

    pointer = registry.champion(store)
    reference = None
    if pointer is not None:
        meta = registry.metadata(store, pointer["version"])
        reference = meta["holdout"]["overall"]["model"]["mae_mw"]
    result = {
        "computed_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "champion": pointer["version"] if pointer else None,
        **summarize(days, reference),
        "days": [] if days.empty else days.round(1).reset_index().to_dict("records"),
    }
    write_json(store, MONITORING, result)
    return result
