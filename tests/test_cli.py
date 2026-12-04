from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import fill_database, hourly_frame
from wattcast.cli import build_parser, main
from wattcast.config import Settings

ALL_FORECASTS = {"model", "persistence_d2", "persistence_d7", "mean_d2_d7", "climatology"}


def test_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["deploy"])


def test_train_command_prints_a_json_report(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    fill_database(settings, hourly_frame("2025-05-01", 24 * 180))
    assert main(["train"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["summary"]["overall"]) == ALL_FORECASTS
    assert report["promoted"] is True


def test_evaluate_writes_a_dated_report(
    settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fill_database(settings, hourly_frame("2025-01-01", 24 * 100))
    output = tmp_path / "reports"
    args = ["evaluate", "--start", "2025-03-01", "--every", "14", "--output", str(output)]
    assert main(args) == 0
    markdown = next(output.glob("backtest-*.md")).read_text(encoding="utf-8")
    assert "Retrained every 14 days" in markdown
    payload = json.loads(next(output.glob("backtest-*.json")).read_text(encoding="utf-8"))
    assert set(payload["summary"]["overall"]) == ALL_FORECASTS
    assert payload["conditions"]["command"].startswith("wattcast evaluate --start 2025-03-01")
    assert next(output.glob("backtest-*-weather-none.parquet")).exists()
    assert "Report written to" in capsys.readouterr().out


def test_evaluate_with_weather_requires_weather_data(settings: Settings) -> None:
    fill_database(settings, hourly_frame("2025-01-01", 24 * 40))
    with pytest.raises(SystemExit, match="wattcast ingest weather"):
        main(["evaluate", "--start", "2025-02-01", "--weather", "forecast"])


def test_rescore_rewrites_a_report_from_its_predictions(
    settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fill_database(settings, hourly_frame("2025-01-01", 24 * 100))
    output = tmp_path / "reports"
    main(["evaluate", "--start", "2025-03-01", "--every", "14", "--output", str(output)])
    markdown = next(output.glob("backtest-*.md"))
    before = json.loads(markdown.with_suffix(".json").read_text(encoding="utf-8"))

    assert main(["rescore", str(markdown)]) == 0
    after = json.loads(markdown.with_suffix(".json").read_text(encoding="utf-8"))
    assert after["conditions"]["run_at_utc"] == before["conditions"]["run_at_utc"]
    assert "rescored_at_utc" in after["conditions"]
    assert after["summary"]["overall"] == before["summary"]["overall"]
    assert "Intervals added on" in markdown.read_text(encoding="utf-8")


def test_model_commands_list_promote_and_roll_back(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    fill_database(settings, hourly_frame("2025-05-01", 24 * 180))
    main(["train"])
    first = json.loads(capsys.readouterr().out)["version"]
    main(["train", "--no-promote"])
    second = json.loads(capsys.readouterr().out)
    assert second["promoted"] is False

    main(["models", "list"])
    listed = json.loads(capsys.readouterr().out)
    assert listed["champion"]["version"] == first
    assert listed["versions"] == [first, second["version"]]

    main(["models", "promote", second["version"], "--reason", "test"])
    assert json.loads(capsys.readouterr().out)["version"] == second["version"]
    main(["models", "rollback"])
    assert json.loads(capsys.readouterr().out)["version"] == first
    with pytest.raises(SystemExit, match="needs a version"):
        main(["models", "promote"])
    with pytest.raises(SystemExit, match="Unknown"):
        main(["models", "promote", "20990101T000000Z"])


def test_issue_without_a_model_exits_with_a_message(settings: Settings) -> None:
    fill_database(settings, hourly_frame("2025-05-01", 24 * 30))
    with pytest.raises(SystemExit, match="No champion"):
        main(["issue"])
