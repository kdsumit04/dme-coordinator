import asyncio
import json
import logging
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from dme.adapters.files.directory_csv import CsvDirectory
from dme.adapters.files.geocoder_fixture import GeocoderFixture
from dme.adapters.sim.brain import ScenarioBrain
from dme.adapters.sim.fax_sim import SimFax
from dme.adapters.sim.messaging_sim import SimMessaging
from dme.adapters.sim.telephony_sim import SimTelephony
from dme.adapters.sim.world import ScenarioSpec, SimWorld, load_scenario
from dme.agents.call_plans import CaseRead
from dme.agents.caller import PlaceCallDeps, PlaceCallExecutor
from dme.agents.extraction import AnalysisDeps, ExtractCallExecutor
from dme.agents.verifier import VerifySupplierExecutor
from dme.cli.mock_steps import ReceiveOrderExecutor, SendFaxExecutor, SendSmsExecutor
from dme.config import PolicyConfig, Settings, load_policy
from dme.domain import events as ev
from dme.domain.ids import CaseId, case_ref, parse_case_id
from dme.domain.models import ActivityKind, Intake
from dme.domain.state import CaseState, fold
from dme.engine.activities import ActivityExecutor, ActivityRunner
from dme.engine.case_engine import CaseEngine, EngineDeps, new_event
from dme.engine.clock import SimulatedClock
from dme.engine.scheduler import Scheduler, SchedulerReport
from dme.llm.client import (
    ChatMessage,
    ConverseResult,
    LlmCallRecord,
    LlmClient,
    LlmContext,
    ParseResult,
    RequestDescriber,
    ToolSpec,
)
from dme.llm.gateway import (
    GatewayDeps,
    InMemorySpendLedger,
    LlmGateway,
    SpendLedger,
    build_sdk_client,
)
from dme.llm.recording import RecordingLlm, ReplayLlm
from dme.llm.recording import recorded_on as recording_date
from dme.llm.registry import PromptRegistry
from dme.llm.roles import PRODUCTION_ROLES, LlmRole
from dme.obs.logging import RedactionPolicy, configure_logging
from dme.policy.geo import SupplierCandidate, rank_in_radius
from dme.policy.reconciler import Reconciler, WorkstreamReconciler, build_reconciler
from dme.policy.sourcing import SourcingWorkstream
from dme.policy.wake import Wake
from dme.store.event_store import EventStore
from dme.store.jsonl import JsonlEventStore
from dme.store.memory import InMemoryEventStore

ROOT = Path(__file__).resolve().parents[3]
# evals/ sits beside src/ and is not part of the installed package
sys.path.append(str(ROOT))
POLICY_PATH = ROOT / "config" / "policy.yaml"
INTAKE_PATH = ROOT / "data" / "intake" / "eleanor.json"
DIRECTORY_PATH = ROOT / "data" / "supplier_directory.csv"
GEOCODES_PATH = ROOT / "data" / "geocodes.json"
SCENARIOS_DIR = ROOT / "scenarios"
PROMPTS_DIR = ROOT / "src" / "dme" / "llm" / "prompts"
CASE_ID_PREFIX = "demo-"
SIM_HORIZON = timedelta(days=30)
STOP_BEYOND_HORIZON = SIM_HORIZON * 2
STOP_WAKE = "stop_after_sourcing"
CONSOLE_LOG_LEVEL = logging.WARNING
API_KEY_MISSING_MESSAGE = "ANTHROPIC_API_KEY is not set (see .env.example)"


class Only(StrEnum):
    SOURCING = "sourcing"


class LlmMode(StrEnum):
    SCRIPTED = "scripted"
    LIVE = "live"
    REPLAY = "replay"


class RecordingRequired(ValueError):
    pass


class RecordingExists(FileExistsError):
    pass


class ApiKeyMissing(RuntimeError):
    pass


@dataclass(frozen=True)
class RunConfig:
    scenario: Path
    mode: LlmMode = LlmMode.SCRIPTED
    store_dir: Path | None = None
    recording: Path | None = None
    ledger: SpendLedger | None = None
    only: Only | None = None


class MeteredLlm:
    def __init__(self, inner: LlmClient) -> None:
        self._inner = inner
        self.records: list[tuple[LlmRole, LlmCallRecord]] = []

    async def parse[T: BaseModel](
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[T]
    ) -> ParseResult[T]:
        result = await self._inner.parse(ctx, messages, output_model)
        self.records.append((ctx.role, result.record))
        return result

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult:
        result = await self._inner.converse(ctx, messages, tools)
        self.records.append((ctx.role, result.record))
        return result

    def cost_by_role(self) -> dict[LlmRole, float]:
        totals: dict[LlmRole, float] = {}
        for role, record in self.records:
            totals[role] = totals.get(role, 0.0) + record.cost_usd
        return totals

    def production_cost(self) -> float:
        return sum(cost for role, cost in self.cost_by_role().items() if role in PRODUCTION_ROLES)

    def simulator_cost(self) -> float:
        return sum(
            cost for role, cost in self.cost_by_role().items() if role not in PRODUCTION_ROLES
        )


def scenario_path(name_or_path: str) -> Path:
    direct = Path(name_or_path)
    return direct if direct.suffix == ".yaml" else SCENARIOS_DIR / f"{name_or_path}.yaml"


def _build_llm(config: RunConfig, spec: ScenarioSpec, cfg: PolicyConfig) -> LlmClient:
    if config.mode is LlmMode.SCRIPTED:
        return ScenarioBrain(spec)
    describer = RequestDescriber(cfg.llm, PromptRegistry(PROMPTS_DIR))
    if config.mode is LlmMode.REPLAY:
        if config.recording is None:
            raise RecordingRequired("replay needs a recording path")
        return ReplayLlm(config.recording, describer)
    if config.recording is not None and config.recording.exists():
        raise RecordingExists(config.recording)
    settings = Settings()
    if settings.anthropic_api_key is None:
        raise ApiKeyMissing(API_KEY_MISSING_MESSAGE)
    gateway = LlmGateway(
        GatewayDeps(
            build_sdk_client(settings),
            cfg.llm,
            PromptRegistry(PROMPTS_DIR),
            config.ledger or InMemorySpendLedger.for_config(cfg.llm),
        )
    )
    if config.recording is None:
        return gateway
    return RecordingLlm(gateway, config.recording, describer)


async def _ranked_candidates(intake: Intake, cfg: PolicyConfig) -> tuple[SupplierCandidate, ...]:
    geocoder = GeocoderFixture(GEOCODES_PATH)
    home = await geocoder.locate(intake.patient.address)
    listings = await CsvDirectory(DIRECTORY_PATH).list_suppliers()
    located = [(listing, await geocoder.locate(listing.address)) for listing in listings]
    return rank_in_radius(located, home, cfg.sourcing.max_radius_miles)


def _store_for(config: RunConfig, clock: SimulatedClock) -> EventStore:
    if config.store_dir is None:
        return InMemoryEventStore(clock)
    return JsonlEventStore(config.store_dir, clock)


@dataclass(frozen=True)
class RunParts:
    spec: ScenarioSpec
    intake: Intake
    cfg: PolicyConfig
    case_id: CaseId
    world: SimWorld
    clock: SimulatedClock
    store: EventStore
    candidates: tuple[SupplierCandidate, ...]
    llm: MeteredLlm
    recorded_on: date | None
    only: Only | None = None


def default_executors(parts: RunParts) -> dict[ActivityKind, ActivityExecutor]:
    telephony = SimTelephony(parts.world, parts.llm)
    place_call = PlaceCallDeps(telephony, parts.llm, parts.cfg, parts.clock, parts.store)
    analysis = AnalysisDeps(parts.llm, parts.cfg, parts.store)
    fax = SimFax(parts.world, parts.clock)
    return {
        ActivityKind.SEND_FAX: SendFaxExecutor(fax),
        ActivityKind.SEND_SMS: SendSmsExecutor(SimMessaging(parts.world, parts.clock)),
        ActivityKind.EXTRACT_ORDER: ReceiveOrderExecutor(fax, parts.clock),
        ActivityKind.PLACE_CALL: PlaceCallExecutor(place_call),
        ActivityKind.EXTRACT_CALL: ExtractCallExecutor(analysis),
        ActivityKind.VERIFY_SUPPLIER: VerifySupplierExecutor(analysis),
    }


class StopAfterSourcing:
    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        return []

    def pending_wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]:
        committed = state.sourcing.committed_supplier_id
        committed_at = None if committed is None else state.suppliers[committed].committed_at
        return [] if committed_at is None else [Wake(committed_at + STOP_BEYOND_HORIZON, STOP_WAKE)]


def build_run_reconciler(parts: RunParts) -> Reconciler:
    if parts.only is Only.SOURCING:
        return WorkstreamReconciler((SourcingWorkstream(parts.candidates), StopAfterSourcing()))
    return build_reconciler(parts.candidates)


class Run:
    def __init__(
        self, parts: RunParts, executors: Mapping[ActivityKind, ActivityExecutor] | None = None
    ) -> None:
        self.parts = parts
        self.executors = dict(executors) if executors is not None else default_executors(parts)
        self.engine_deps = EngineDeps(
            parts.store,
            parts.clock,
            parts.cfg,
            build_run_reconciler(parts),
            ActivityRunner(self.executors),
        )
        self.engine = CaseEngine(self.engine_deps)
        self.scheduler = Scheduler(self.engine, parts.store, parts.clock)

    @property
    def case_id(self) -> CaseId:
        return self.parts.case_id

    def open_case(self) -> None:
        parts = self.parts
        opened = ev.CaseOpened(intake=parts.intake, case_ref=case_ref(parts.case_id))
        event = new_event(opened, parts.clock.now())
        parts.store.append(parts.case_id, [event], expected_version=0)

    async def run(self) -> SchedulerReport:
        return await self.scheduler.run_until(self.parts.clock.now() + SIM_HORIZON)

    def events(self) -> list[ev.Event]:
        return self.parts.store.read(self.parts.case_id)

    def state(self) -> CaseState:
        return fold(self.events())

    def read(self) -> CaseRead:
        return CaseRead.load(self.parts.store, self.parts.case_id)

    def restart(self) -> "Run":
        return Run(self.parts)


async def build_run(config: RunConfig) -> Run:
    cfg = load_policy(POLICY_PATH)
    spec = load_scenario(config.scenario)
    intake = Intake.model_validate(json.loads(INTAKE_PATH.read_text(encoding="utf-8")))
    configure_logging(RedactionPolicy.from_intake(intake), CONSOLE_LOG_LEVEL)
    clock = SimulatedClock(spec.start)
    replayed_from = _recorded_on(config)
    parts = RunParts(
        spec=spec,
        intake=intake,
        cfg=cfg,
        case_id=parse_case_id(f"{CASE_ID_PREFIX}{spec.name}"),
        world=SimWorld(spec),
        clock=clock,
        store=_store_for(config, clock),
        candidates=await _ranked_candidates(intake, cfg),
        llm=MeteredLlm(_build_llm(config, spec, cfg)),
        recorded_on=replayed_from,
        only=config.only,
    )
    return Run(parts)


def _recorded_on(config: RunConfig) -> date | None:
    if config.mode is not LlmMode.REPLAY or config.recording is None:
        return None
    return recording_date(config.recording)


def run_sync(config: RunConfig) -> Run:
    async def _go() -> Run:
        run = await build_run(config)
        run.open_case()
        await run.run()
        return run

    return asyncio.run(_go())
