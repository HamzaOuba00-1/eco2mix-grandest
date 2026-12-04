"""Command-line interface: `wattcast <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from wattcast import (
    archive,
    backtest,
    cycle,
    ingest,
    intervals,
    monitoring,
    registry,
    report,
    storage,
    training,
    weather,
)
from wattcast.artifacts import open_store
from wattcast.config import PROJECT_ROOT, get_settings
from wattcast.evaluation import summarize


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    if args.source == "weather":
        store = weather.update_store(settings.weather_dir)
        _print(
            {
                name: {"hours": len(frame), "first": frame.index.min(), "last": frame.index.max()}
                for name, frame in (("observed", store.observed), ("forecasts", store.forecasts))
            }
        )
        return
    if args.source == "history":
        result = ingest.ingest_history(settings, refresh=args.refresh)
    else:
        result = ingest.ingest_realtime(settings)
    _print(asdict(result))


def _train(args: argparse.Namespace) -> None:
    result = training.train(get_settings(), promote=not args.no_promote)
    _print(asdict(result))


def _models(args: argparse.Namespace) -> None:
    store = open_store(get_settings().artifacts_uri)
    pointer = registry.champion(store)
    if args.action == "list":
        _print({"champion": pointer, "versions": registry.versions(store)})
        return
    try:
        if args.action == "promote":
            if not args.version:
                raise SystemExit("promote needs a version: wattcast models promote <version>")
            result = registry.promote(store, args.version, args.reason or "manual promotion")
        else:
            result = registry.rollback(store, args.reason or "manual rollback")
    except registry.RegistryError as error:
        raise SystemExit(str(error)) from error
    _print(result)


def _issue(args: argparse.Namespace) -> None:
    try:
        result = archive.issue(get_settings())
    except archive.IssueError as error:
        raise SystemExit(str(error)) from error
    _print(asdict(result))


def _cycle(args: argparse.Namespace) -> None:
    try:
        result = cycle.run(get_settings())
    except cycle.CycleLocked as error:
        raise SystemExit(str(error)) from error
    _print(result)
    if result["failed"]:
        raise SystemExit(f"Failed steps: {', '.join(result['failed'])}")


def _backfill(args: argparse.Namespace) -> None:
    predictions = pd.read_parquet(args.predictions)
    _print({"days_written": archive.backfill(get_settings(), predictions)})


def _monitor(args: argparse.Namespace) -> None:
    result = monitoring.run(get_settings())
    _print({k: v for k, v in result.items() if k != "days"})


def _evaluate(args: argparse.Namespace) -> None:
    settings = get_settings()
    with storage.connect(settings.database_file, read_only=True) as con:
        y = storage.load_series(con)["y"]
    store = None
    if args.weather != "none":
        store = weather.WeatherStore.load(settings.weather_dir)
        if store is None:
            raise SystemExit("No weather data: run `wattcast ingest weather` first")
    predictions = backtest.run(y, args.start, args.end, args.every, store, args.weather)
    predictions, _ = intervals.add_intervals(predictions)
    summary = summarize(predictions)
    summary["intervals"] = intervals.coverage(predictions)
    command = f"wattcast evaluate --start {args.start} --every {args.every}"
    if args.end:
        command += f" --end {args.end}"
    command += f" --weather {args.weather}"
    meta = report.conditions(predictions, args.every, command, args.weather)
    path = report.write(summary, meta, predictions, args.output)
    print(path.read_text(encoding="utf-8"))
    print(f"Report written to {path}")


def _rescore(args: argparse.Namespace) -> None:
    """Recompute a report from its saved predictions (adds the prediction intervals)."""
    stem = args.report.with_suffix("")
    payload = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    predictions = pd.read_parquet(stem.with_suffix(".parquet"))
    predictions, _ = intervals.add_intervals(
        predictions[
            predictions.columns.drop(
                [c for c in predictions.columns if c.startswith(("lower_", "upper_"))]
            )
        ]
    )
    summary = summarize(predictions)
    summary["intervals"] = intervals.coverage(predictions)
    meta = payload["conditions"] | {
        "rescored_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "rescore_revision": report.git_revision(),
    }
    path = report.write_stem(stem, summary, meta, predictions)
    print(path.read_text(encoding="utf-8"))
    print(f"Report updated: {path}")


def _flow(args: argparse.Namespace) -> None:
    try:
        from wattcast import flow
    except ImportError as error:  # pragma: no cover - depends on installed extras
        raise SystemExit("Prefect is not installed: uv sync --extra orchestration") from error
    if args.serve:
        flow.serve()
    else:
        _print(flow.hourly_ingestion())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wattcast", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = commands.add_parser(
        "ingest", help="load RTE eCO2mix data into the database, or Open-Meteo weather"
    )
    ingest_cmd.add_argument("source", choices=["history", "realtime", "weather"])
    ingest_cmd.add_argument(
        "--refresh", action="store_true", help="history: download again even if cached"
    )
    ingest_cmd.set_defaults(handler=_ingest)

    train_cmd = commands.add_parser(
        "train", help="score on the held-out period, register the model, promote it if it passes"
    )
    train_cmd.add_argument(
        "--no-promote", action="store_true", help="register only, keep the current champion"
    )
    train_cmd.set_defaults(handler=_train)

    models_cmd = commands.add_parser("models", help="list, promote or roll back model versions")
    models_cmd.add_argument("action", choices=["list", "promote", "rollback"])
    models_cmd.add_argument("version", nargs="?", help="promote: the version to serve")
    models_cmd.add_argument("--reason", help="recorded in the champion history")
    models_cmd.set_defaults(handler=_models)

    issue_cmd = commands.add_parser(
        "issue", help="issue and archive the latest day-ahead forecast (after 12:00 Paris)"
    )
    issue_cmd.set_defaults(handler=_issue)

    cycle_cmd = commands.add_parser(
        "cycle", help="scheduled run: ingest, weather, retrain, issue and monitor when due"
    )
    cycle_cmd.set_defaults(handler=_cycle)

    backfill_cmd = commands.add_parser(
        "backfill", help="archive the days of a backtest (history before the service started)"
    )
    backfill_cmd.add_argument("predictions", type=Path, help="reports/backtest-<...>.parquet")
    backfill_cmd.set_defaults(handler=_backfill)

    monitor_cmd = commands.add_parser("monitor", help="score the issued forecasts online")
    monitor_cmd.set_defaults(handler=_monitor)

    evaluate_cmd = commands.add_parser(
        "evaluate", help="rolling-origin day-ahead backtest, written to reports/"
    )
    evaluate_cmd.add_argument(
        "--start", type=date.fromisoformat, default=date(2024, 12, 1),
        help="first forecast day (default 2024-12-01: two full winters)",
    )  # fmt: skip
    evaluate_cmd.add_argument("--end", type=date.fromisoformat, default=None, help="last day")
    evaluate_cmd.add_argument(
        "--every", type=int, default=7, help="retrain every N days (default 7, as in production)"
    )
    evaluate_cmd.add_argument(
        "--weather", choices=["none", "forecast", "observed"], default="none",
        help="weather inputs: none, forecasts known at issue time, or observed (upper bound)",
    )  # fmt: skip
    evaluate_cmd.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports", help="report folder"
    )
    evaluate_cmd.set_defaults(handler=_evaluate)

    rescore_cmd = commands.add_parser(
        "rescore", help="recompute a backtest report from its saved predictions, no retraining"
    )
    rescore_cmd.add_argument("report", type=Path, help="reports/backtest-<...>.md or .json")
    rescore_cmd.set_defaults(handler=_rescore)

    flow_cmd = commands.add_parser("flow", help="run the Prefect ingestion flow")
    flow_cmd.add_argument("--serve", action="store_true", help="serve it every hour")
    flow_cmd.set_defaults(handler=_flow)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.handler(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
