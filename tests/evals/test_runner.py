import json
from datetime import UTC, datetime
from pathlib import Path

from typer.testing import CliRunner

from dme.cli.compose import LlmMode
from dme.cli.main import app
from evals.runner import EXIT_BUDGET_STOPPED, EvalRequest, Suite, exit_code, run_suite
from evals.scoring import Metric

RUNNER = CliRunner()
SMOKE_SCENARIOS = ["happy_path", "leading_question_trap", "negated_answer"]
STARTED_AT = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
BELOW_ANY_ESTIMATE_USD = 0.5


def test_scripted_smoke_passes_and_writes_both_reports(tmp_path: Path) -> None:
    args = ["eval", "run", "--suite", "smoke", "--llm", "scripted", "--reports-dir", str(tmp_path)]

    result = RUNNER.invoke(app, args)

    assert result.exit_code == 0
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["verdict"] == "PASSED"
    assert [s["name"] for s in report["scenarios"]] == SMOKE_SCENARIOS
    metrics = {m["metric"]: m for m in report["metrics"]}
    assert metrics["false_yes_rate"]["status"] == "PASS"
    assert metrics["phi_leak_rate"]["counts"].startswith("0/")
    markdown = next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
    assert "| false_yes_rate |" in markdown
    assert "Verdict: PASSED" in markdown


def test_replay_is_not_an_eval_mode(tmp_path: Path) -> None:
    args = ["eval", "run", "--llm", "replay", "--reports-dir", str(tmp_path)]

    result = RUNNER.invoke(app, args)

    assert result.exit_code == 2
    assert not list(tmp_path.iterdir())


def test_live_run_refuses_every_scenario_when_the_budget_is_below_the_estimate(
    tmp_path: Path,
) -> None:
    request = EvalRequest(
        Suite.SMOKE, LlmMode.LIVE, tmp_path, STARTED_AT, budget_usd=BELOW_ANY_ESTIMATE_USD
    )

    outcome = run_suite(request)

    assert outcome.scenarios == ()
    assert [entry.split(":")[0] for entry in outcome.skipped] == SMOKE_SCENARIOS
    assert outcome.spent_usd == 0.0
    assert exit_code(outcome) == EXIT_BUDGET_STOPPED
    assert outcome.scorecard.row(Metric.FALSE_YES_RATE).value is None


def test_all_suite_covers_every_scenario_file(tmp_path: Path, repo_root: Path) -> None:
    request = EvalRequest(Suite.ALL, LlmMode.SCRIPTED, tmp_path, STARTED_AT)

    outcome = run_suite(request)

    on_disk = sorted(path.stem for path in (repo_root / "scenarios").glob("*.yaml"))
    assert sorted(s.name for s in outcome.scenarios) == on_disk
