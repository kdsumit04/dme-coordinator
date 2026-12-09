from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from dme.cli.compose import ROOT
from dme.cli.main import app
from tests.integration.scenario_support import scenario_variant

RUNNER = CliRunner()
USAGE_ERROR_EXIT = 2
MOCK_LABELS = ("ORDER", "FULFILL", "PATIENT")


def demo(scenario: str, run_dir: Path, *extra: str) -> Any:
    args = ["demo", "--scenario", scenario, "--only", "sourcing", "--run-dir", str(run_dir)]
    return RUNNER.invoke(app, [*args, *extra])


def test_demo_exits_zero_and_prints_the_timeline_when_the_expectation_holds(
    tmp_path: Path,
) -> None:
    result = demo("happy_path", tmp_path)

    assert result.exit_code == 0
    assert "SupplierCommitted" in result.output
    assert "northside-careplus-equipment committed" in result.output
    assert "calls by outcome: CONNECTED_COMPLETE=4" in result.output
    assert "escalations: none" in result.output
    assert list((tmp_path / "events").glob("*.jsonl"))


def test_demo_exits_non_zero_when_an_expected_escalation_never_happens(tmp_path: Path) -> None:
    def expect_escalation(raw: dict[str, Any]) -> None:
        raw["expected"] = {
            "end_status": "ESCALATED",
            "escalation_reasons": ["NO_QUALIFIED_SUPPLIER"],
        }

    scenario = scenario_variant(tmp_path, "happy_path", expect_escalation)

    result = demo(str(scenario), tmp_path / "run")

    assert result.exit_code == 1
    assert "missing escalation: NO_QUALIFIED_SUPPLIER" in result.output


def test_demo_exits_non_zero_when_the_case_escalates_unexpectedly(tmp_path: Path) -> None:
    def expect_success(raw: dict[str, Any]) -> None:
        raw["expected"] = {"end_status": "COMPLETED", "escalation_reasons": []}

    scenario = scenario_variant(tmp_path, "no_supplier_available", expect_success)

    result = demo(str(scenario), tmp_path / "run")

    assert result.exit_code == 1
    assert "unexpected escalation: NO_QUALIFIED_SUPPLIER" in result.output
    assert "sourcing did not reach COMMITTED" in result.output


def test_replay_without_a_recording_path_is_a_usage_error(tmp_path: Path) -> None:
    result = demo("happy_path", tmp_path, "--llm", "replay")

    assert result.exit_code == USAGE_ERROR_EXIT


def test_live_record_refuses_to_overwrite_an_existing_recording(tmp_path: Path) -> None:
    recording = tmp_path / "keep.jsonl"
    recording.write_text("precious", encoding="utf-8")

    result = demo("happy_path", tmp_path / "run", "--llm", "live", "--record", str(recording))

    assert result.exit_code == USAGE_ERROR_EXIT
    assert f"refusing to overwrite existing recording {recording}" in result.output
    assert recording.read_text(encoding="utf-8") == "precious"


def test_live_without_an_api_key_fails_fast_with_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    result = demo("happy_path", tmp_path / "run", "--llm", "live")

    assert result.exit_code == USAGE_ERROR_EXIT
    assert "ANTHROPIC_API_KEY is not set (see .env.example)" in result.output


def test_replay_of_a_recording_without_a_header_prints_an_unknown_date(tmp_path: Path) -> None:
    source = ROOT / "demo" / "recordings" / "order_request_lost.jsonl"
    lines = source.read_text().splitlines()
    recording = tmp_path / "headerless.jsonl"
    recording.write_text("\n".join(line for line in lines if '"kind": "header"' not in line))
    args = ["demo", "--scenario", "order_request_lost", "--llm", "replay", str(recording)]

    result = RUNNER.invoke(app, args)

    assert "REPLAY of a live run recorded unknown date" in result.output


def test_every_downgrade_reason_has_a_narration_label() -> None:
    from dme.cli.timeline import DOWNGRADE_TEXT
    from dme.policy.evidence import DowngradeReason

    assert set(DOWNGRADE_TEXT) == {reason.value for reason in DowngradeReason}


def test_full_demo_labels_every_mock_step_and_totals_faxes_and_sms(tmp_path: Path) -> None:
    result = RUNNER.invoke(app, ["demo", "--scenario", "happy_path", "--run-dir", str(tmp_path)])

    rows = result.output.splitlines()
    mock_rows = [row for row in rows if any(f" {label} " in row for label in MOCK_LABELS)]
    assert result.exit_code == 0
    assert {label for label in MOCK_LABELS if any(f" {label} " in row for row in mock_rows)} == set(
        MOCK_LABELS
    )
    assert mock_rows[-1].endswith("[MOCK] delivery completed, case COMPLETED")
    assert all("[MOCK]" in row for row in mock_rows)
    assert "faxes sent: 2, SMS sent: 3" in result.output
    assert "[MOCK] delivery completed, case COMPLETED" in result.output
