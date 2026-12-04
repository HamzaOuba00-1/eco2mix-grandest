"""Command-line interface: `wattcast <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from wattcast import ingest, training
from wattcast.config import get_settings


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    if args.source == "history":
        report = ingest.ingest_history(settings, refresh=args.refresh)
    else:
        report = ingest.ingest_realtime(settings)
    _print(asdict(report))


def _train(args: argparse.Namespace) -> None:
    report = training.train(get_settings(), importance=args.importance)
    _print(asdict(report))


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

    ingest_cmd = commands.add_parser("ingest", help="load RTE eCO2mix data into the database")
    ingest_cmd.add_argument("source", choices=["history", "realtime"])
    ingest_cmd.add_argument(
        "--refresh", action="store_true", help="history: download again even if cached"
    )
    ingest_cmd.set_defaults(handler=_ingest)

    train_cmd = commands.add_parser("train", help="evaluate on the held-out year, save the model")
    train_cmd.add_argument(
        "--importance", action="store_true", help="also compute permutation importance (slower)"
    )
    train_cmd.set_defaults(handler=_train)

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
