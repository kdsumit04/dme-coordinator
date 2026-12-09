from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from dme.adapters.sim.world import ExpectedOutcome
from dme.cli.compose import (
    ApiKeyMissing,
    LlmMode,
    Only,
    RecordingExists,
    Run,
    RunConfig,
    run_sync,
    scenario_path,
)
from dme.cli.timeline import render_timeline, render_totals, totals_of
from dme.config import Settings
from evals.report import render_markdown, write_reports
from evals.runner import (
    DEFAULT_REPORTS_DIR,
    DEFAULT_SCENARIO_ESTIMATE_USD,
    EvalRequest,
    Suite,
    exit_code,
    run_suite,
)
from evals.scoring import expectation_problems as score_expectation_problems

RUN_DIR_NAME = "runs"
RUN_STAMP_FORMAT = "%Y%m%d-%H%M%S"
REPLAY_HEADER = "REPLAY of a live run recorded {recorded_on}"
UNKNOWN_RECORDING_DATE = "unknown date"
RUN_HEADER = "scenario {scenario}, llm {mode}"
EXIT_EXPECTATION_FAILED = 1
EXIT_USAGE_ERROR = 2
RECORDING_EXISTS_MESSAGE = (
    "refusing to overwrite existing recording {path}; choose a new --record path"
)

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Live eval scorecard.")
app.add_typer(eval_app, name="eval")


@app.callback()
def main() -> None:
    """Autonomous DME case coordinator."""


@dataclass(frozen=True)
class DemoRequest:
    scenario: str
    only: Only | None
    mode: LlmMode
    recording: Path | None
    run_dir: Path | None


def expectation_problems(run: Run, expected: ExpectedOutcome) -> list[str]:
    return score_expectation_problems(run.events(), expected)


def _config_of(request: DemoRequest) -> RunConfig:
    stamp = datetime.now().strftime(RUN_STAMP_FORMAT)
    default_dir = Settings().data_dir / RUN_DIR_NAME / f"{request.scenario}-{stamp}"
    return RunConfig(
        scenario=scenario_path(request.scenario),
        mode=request.mode,
        store_dir=request.run_dir or default_dir,
        recording=request.recording,
        only=request.only,
    )


def _header(run: Run, request: DemoRequest) -> str:
    if request.mode is LlmMode.REPLAY:
        recorded_on = run.parts.recorded_on
        shown = UNKNOWN_RECORDING_DATE if recorded_on is None else recorded_on.isoformat()
        return REPLAY_HEADER.format(recorded_on=shown)
    return RUN_HEADER.format(scenario=run.parts.spec.name, mode=request.mode.value)


@app.command()
def demo(
    scenario: Annotated[str, typer.Option(help="Scenario name or path to a scenario YAML.")],
    only: Annotated[Only | None, typer.Option(help="Run a single workstream.")] = None,
    llm: Annotated[
        LlmMode, typer.Option(help="scripted, live, or replay PATH.")
    ] = LlmMode.SCRIPTED,
    recording: Annotated[Path | None, typer.Argument(help="Recording to replay.")] = None,
    record: Annotated[Path | None, typer.Option(help="Record a live run to this file.")] = None,
    run_dir: Annotated[Path | None, typer.Option(help="Event-store directory.")] = None,
) -> None:
    if llm is LlmMode.REPLAY and recording is None:
        raise typer.BadParameter("--llm replay needs a recording PATH")
    request = DemoRequest(scenario, only, llm, recording if recording else record, run_dir)
    try:
        run = run_sync(_config_of(request))
    except RecordingExists as exists:
        typer.echo(RECORDING_EXISTS_MESSAGE.format(path=exists.args[0]), err=True)
        raise typer.Exit(EXIT_USAGE_ERROR) from exists
    except ApiKeyMissing as missing:
        typer.echo(str(missing), err=True)
        raise typer.Exit(EXIT_USAGE_ERROR) from missing
    console = Console()
    console.print(_header(run, request))
    zone = run.parts.cfg.timezone
    render_timeline(console, run.events(), zone)
    llm_meter = run.parts.llm
    totals = totals_of(run.events(), llm_meter.production_cost(), llm_meter.simulator_cost())
    render_totals(console, totals)
    problems = expectation_problems(run, run.parts.spec.expected)
    for problem in problems:
        console.print(f"[bold red]EXPECTATION FAILED:[/] {problem}")
    if problems:
        raise typer.Exit(EXIT_EXPECTATION_FAILED)


@eval_app.command("run")
def eval_run(
    suite: Annotated[Suite, typer.Option(help="smoke or all.")] = Suite.SMOKE,
    llm: Annotated[LlmMode, typer.Option(help="live or scripted.")] = LlmMode.LIVE,
    budget_usd: Annotated[float | None, typer.Option(help="Cap below the run budget.")] = None,
    scenario_estimate_usd: Annotated[
        float, typer.Option(help="Spend a scenario is assumed to need before it may start.")
    ] = DEFAULT_SCENARIO_ESTIMATE_USD,
    reports_dir: Annotated[Path, typer.Option(help="Where reports are written.")] = (
        DEFAULT_REPORTS_DIR
    ),
) -> None:
    if llm is LlmMode.REPLAY:
        raise typer.BadParameter("evals run live or scripted; replay is not an eval mode")
    request = EvalRequest(
        suite, llm, reports_dir, datetime.now(UTC), budget_usd, scenario_estimate_usd
    )
    outcome = run_suite(request)
    json_path, markdown_path = write_reports(outcome)
    console = Console()
    console.print(render_markdown(outcome), markup=False, highlight=False)
    console.print(
        f"reports: {json_path} {markdown_path}", markup=False, highlight=False, soft_wrap=True
    )
    raise typer.Exit(exit_code(outcome))
