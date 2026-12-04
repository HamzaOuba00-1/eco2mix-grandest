from __future__ import annotations

import json

import pytest

from tests.conftest import fill_database, hourly_frame
from wattcast.cli import build_parser, main
from wattcast.config import Settings


def test_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["deploy"])


def test_train_command_prints_a_json_report(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    fill_database(settings, hourly_frame("2025-05-01", 24 * 150))
    assert main(["train"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["scores"]) == {
        "persistence_d1",
        "persistence_d7",
        "mean_d1_d7",
        "climatology",
        "gradient_boosting",
    }
    assert settings.model_file.exists()
