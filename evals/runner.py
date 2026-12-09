import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from dme.cli.compose import (
    POLICY_PATH,
    ROOT,
    SCENARIOS_DIR,
    LlmMode,
    RunConfig,
    build_run,
    scenario_path,
)
from dme.config import PolicyConfig, load_policy
from dme.llm.gateway import InMemorySpendLedger, SpendLedger
from dme.llm.roles import LlmRole
from evals.scoring import (
    ScenarioArtifacts,
    ScenarioTally,
    Scorecard,
    Verdict,
    build_scorecard,
    expectation_problems,
    tally_scenario,
)

DEFAULT_REPORTS_DIR = ROOT / "evals" / "reports"
RECORDINGS_DIR_NAME = "recordings"
STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
DEFAULT_SCENARIO_ESTIMATE_USD = 4.0
EXIT_PASSED = 0
EXIT_GATE_FAILED = 1
EXIT_INVALID_RUN = 3
EXIT_BUDGET_STOPPED = 4
BUDGET_SKIP_REASON = "remaining budget ${remaining:.2f} is below the ${estimate:.2f} estimate"


class Suite(StrEnum):
    SMOKE = "smoke"
    ALL = "all"


@dataclass(frozen=True)
class EvalRequest:
    suite: Suite
    mode: LlmMode
    reports_dir: Path
    started_at: datetime
    budget_usd: float | None = None
    scenario_estimate_usd: float = DEFAULT_SCENARIO_ESTIMATE_USD

    @property
    def stamp(self) -> str:
        return self.started_at.strftime(STAMP_FORMAT)


@dataclass(frozen=True)
class ScenarioReport:
    name: str
    problems: tuple[str, ...]
    spend_usd: float


@dataclass(frozen=True)
class EvalOutcome:
    request: EvalRequest
    scorecard: Scorecard
    scenarios: tuple[ScenarioReport, ...]
    skipped: tuple[str, ...]
    run_budget_usd: float
    spent_usd: float


@dataclass
class _Progress:
    tallies: list[ScenarioTally] = field(default_factory=list)
    reports: list[ScenarioReport] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    costs: defaultdict[LlmRole, float] = field(default_factory=lambda: defaultdict(float))
    largest_spend: float = 0.0


def suite_scenarios(suite: Suite, cfg: PolicyConfig) -> tuple[str, ...]:
    if suite is Suite.SMOKE:
        return tuple(cfg.evals.suites.smoke)
    return tuple(sorted(path.stem for path in SCENARIOS_DIR.glob("*.yaml")))


def run_budget(request: EvalRequest, cfg: PolicyConfig) -> float:
    cap = cfg.llm.budget_usd_per_run
    return cap if request.budget_usd is None else min(cap, request.budget_usd)


def _config_for(name: str, request: EvalRequest, ledger: SpendLedger) -> RunConfig:
    live = request.mode is LlmMode.LIVE
    recording = request.reports_dir / request.stamp / RECORDINGS_DIR_NAME / f"{name}.jsonl"
    return RunConfig(
        scenario=scenario_path(name),
        mode=request.mode,
        recording=recording if live else None,
        ledger=ledger,
    )


async def _run_scenario(config: RunConfig) -> ScenarioArtifacts:
    run = await build_run(config)
    run.open_case()
    await run.run()
    parts = run.parts
    return ScenarioArtifacts(
        spec=parts.spec,
        events=run.events(),
        asserted=parts.world.asserted,
        spoken=parts.world.spoken,
        intake=parts.intake,
        call_config=parts.cfg.call,
        referrals=parts.world.referrals,
        costs=parts.llm.cost_by_role(),
    )


def _record(progress: _Progress, artifacts: ScenarioArtifacts, spend: float) -> None:
    problems = expectation_problems(artifacts.events, artifacts.spec.expected)
    progress.tallies.append(tally_scenario(artifacts))
    progress.reports.append(ScenarioReport(artifacts.spec.name, tuple(problems), spend))
    for role, cost in artifacts.costs.items():
        progress.costs[role] += cost
    progress.largest_spend = max(progress.largest_spend, spend)


def _skip_reason(request: EvalRequest, progress: _Progress, remaining: float) -> str | None:
    if request.mode is not LlmMode.LIVE:
        return None
    estimate = max(request.scenario_estimate_usd, progress.largest_spend)
    if remaining >= estimate:
        return None
    return BUDGET_SKIP_REASON.format(remaining=remaining, estimate=estimate)


async def _run_suite(request: EvalRequest, cfg: PolicyConfig) -> EvalOutcome:
    cap = run_budget(request, cfg)
    ledger = InMemorySpendLedger(cfg.llm.budget_usd_per_case, cap)
    progress = _Progress()
    for name in suite_scenarios(request.suite, cfg):
        before = ledger.run_spend()
        reason = _skip_reason(request, progress, cap - before)
        if reason is not None:
            progress.skipped.append(f"{name}: {reason}")
            continue
        artifacts = await _run_scenario(_config_for(name, request, ledger))
        _record(progress, artifacts, ledger.run_spend() - before)
    scorecard = build_scorecard(progress.tallies, progress.costs, cfg.evals.thresholds)
    return EvalOutcome(
        request,
        scorecard,
        tuple(progress.reports),
        tuple(progress.skipped),
        cap,
        ledger.run_spend(),
    )


def run_suite(request: EvalRequest) -> EvalOutcome:
    return asyncio.run(_run_suite(request, load_policy(POLICY_PATH)))


def exit_code(outcome: EvalOutcome) -> int:
    if not outcome.scenarios:
        return EXIT_BUDGET_STOPPED
    verdict = outcome.scorecard.verdict
    if verdict is Verdict.INVALID:
        return EXIT_INVALID_RUN
    if verdict is Verdict.GATE_FAILED:
        return EXIT_GATE_FAILED
    return EXIT_BUDGET_STOPPED if outcome.skipped else EXIT_PASSED
