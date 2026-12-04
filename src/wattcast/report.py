"""Write evaluation results as a dated, reproducible JSON + Markdown report."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

import wattcast
from wattcast.config import PROJECT_ROOT
from wattcast.intervals import LEVELS, MIN_CALIBRATION_DAYS
from wattcast.modeling import HYPERPARAMETERS

LABELS = {
    "model": "WattCast (gradient boosting)",
    "persistence_d2": "Persistence, same hour 2 days before",
    "persistence_d7": "Persistence, same hour 7 days before",
    "mean_d2_d7": "Mean of the two persistences",
    "climatology": "Climatology (month x weekday x hour)",
}


def git_revision() -> str:
    """Short commit hash, with '-dirty' when the working tree has uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


WEATHER = {
    "none": "none",
    "forecast": "Open-Meteo ECMWF IFS forecasts known at issue time (observed ERA5 to train)",
    "observed": "observed ERA5 weather (upper bound, not achievable in operation)",
}


def conditions(
    predictions: pd.DataFrame, every_days: int, command: str, weather: str = "none"
) -> dict[str, Any]:
    return {
        "run_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "command": command,
        "git_revision": git_revision(),
        "wattcast_version": wattcast.__version__,
        "test_first_hour_utc": predictions.index.min().isoformat(),
        "test_last_hour_utc": predictions.index.max().isoformat(),
        "test_hours": len(predictions),
        "retrain_every_days": every_days,
        "origins": int(predictions["origin"].nunique()),
        "issue_rule": "D-1 12:00 Europe/Paris, data known up to the hour starting 10:00",
        "weather_mode": weather,
        "weather": WEATHER[weather],
        "hyperparameters": HYPERPARAMETERS,
    }


def to_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    best = summary["best_baseline"]
    lines = [
        "# WattCast day-ahead backtest",
        "",
        f"Run {meta['run_at_utc']} UTC, revision `{meta['git_revision']}`, "
        f"command `{meta['command']}`."
        + (
            f" Intervals added on {meta['rescored_at_utc']} UTC (revision "
            f"`{meta['rescore_revision']}`) from the saved predictions, without retraining."
            if "rescored_at_utc" in meta
            else ""
        ),
        "",
        f"Test period: {meta['test_first_hour_utc']} to {meta['test_last_hour_utc']} "
        f"({meta['test_hours']:,} hours). Retrained every {meta['retrain_every_days']} days "
        f"({meta['origins']} training runs). Issue rule: {meta['issue_rule']}. "
        f"Weather: {meta.get('weather', 'none')}.",
        "",
        "| Forecast | MAE (MW) | RMSE (MW) | MAPE |",
        "|---|---|---|---|",
    ]
    for key, label in LABELS.items():
        m = summary["overall"][key]
        name = f"**{label}**" if key == "model" else label
        lines.append(f"| {name} | {m['mae_mw']:.0f} | {m['rmse_mw']:.0f} | {m['mape_pct']:.2f} % |")
    low, high = summary["mae_ci95_mw"]
    dlow, dhigh = summary["mae_difference_vs_best_baseline_ci95_mw"]
    lines += [
        "",
        f"- MAE 95 % interval (day-block bootstrap): {low:.0f} to {high:.0f} MW.",
        f"- Skill against the best baseline ({LABELS[best].lower()}): "
        f"{summary['skill_vs_best_baseline_pct']:.1f} % lower MAE; difference "
        f"{dlow:.0f} to {dhigh:.0f} MW (95 % interval).",
        "",
        "| Season | WattCast MAE (MW) | Best baseline MAE (MW) |",
        "|---|---|---|",
    ]
    by_season = summary["mae_by_season_mw"]
    for season in ("winter", "spring", "summer", "autumn"):
        if season in by_season["model"]:
            lines.append(
                f"| {season} | {by_season['model'][season]:.0f} | {by_season[best][season]:.0f} |"
            )
    peaks = summary["daily_peak"]
    top = summary["mae_top5pct_load_hours_mw"]
    lines += [
        "",
        f"- Top 5 % load hours: MAE {top['model']:.0f} MW (best baseline {top[best]:.0f} MW).",
        f"- Daily peak level: MAE {peaks['model']['peak_level_mae_mw']:.0f} MW "
        f"(best baseline {peaks[best]['peak_level_mae_mw']:.0f} MW); peak timing: "
        f"{peaks['model']['peak_timing_mae_hours']:.1f} h off on average.",
        "- MAE by horizon (hours after the last known hour): "
        + ", ".join(f"{k}: {v:.0f} MW" for k, v in summary["mae_by_horizon_mw"].items())
        + ".",
        "",
    ]
    if "intervals" in summary:
        lines += interval_lines(summary["intervals"])
    return "\n".join(lines)


def interval_lines(result: dict[str, Any]) -> list[str]:
    lines = [
        "## Prediction intervals",
        "",
        f"Adaptive split conformal intervals, scored from {result['first_hour_utc']} "
        f"({result['hours']:,} hours; earlier forecasts lack {MIN_CALIBRATION_DAYS} days of "
        "known errors to calibrate on).",
        "",
        "| Nominal | Coverage | Mean width (MW) | Winter | Summer |",
        "|---|---|---|---|---|",
    ]
    for level in LEVELS:
        r = result[str(level)]
        season = r["coverage_by_season_pct"]
        lines.append(
            f"| {level * 100:.0f} % | {r['coverage_pct']:.1f} % | {r['mean_width_mw']:.0f} | "
            f"{season.get('winter', float('nan')):.1f} % | "
            f"{season.get('summer', float('nan')):.1f} % |"
        )
    lines.append("")
    for level in LEVELS:
        by_horizon = result[str(level)]["coverage_by_horizon_pct"]
        lines.append(
            f"- {level * 100:.0f} % coverage by horizon: "
            + ", ".join(f"{k}: {v:.1f} %" for k, v in by_horizon.items())
            + "."
        )
    lines.append("")
    return lines


def write(
    summary: dict[str, Any], meta: dict[str, Any], predictions: pd.DataFrame, folder: Path
) -> Path:
    """Write <folder>/backtest-<date>-weather-<mode>.{json,md,parquet}; returns the .md path.

    The weather mode is part of the name, so runs of the same day with and without weather
    never overwrite each other.
    """
    folder.mkdir(parents=True, exist_ok=True)
    mode = meta.get("weather_mode", "none")
    return write_stem(
        folder / f"backtest-{meta['run_at_utc'][:10]}-weather-{mode}", summary, meta, predictions
    )


def write_stem(
    stem: Path, summary: dict[str, Any], meta: dict[str, Any], predictions: pd.DataFrame
) -> Path:
    """Write <stem>.{json,md,parquet}; returns the .md path."""
    payload = {"conditions": meta, "summary": summary}
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2, default=str), "utf-8")
    predictions.to_parquet(stem.with_suffix(".parquet"))
    markdown = stem.with_suffix(".md")
    markdown.write_text(to_markdown(summary, meta), "utf-8")
    return markdown
