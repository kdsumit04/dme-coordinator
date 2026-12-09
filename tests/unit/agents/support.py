from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import JsonValue

from dme.agents.call_plans import CallPlan, PlanInputs, build_plan
from dme.agents.caller import CallerDeps
from dme.config import Call as CallConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId, case_ref
from dme.domain.models import (
    ActivityKind,
    CallOutcome,
    CallPurpose,
    Intake,
    Speaker,
    SupplierField,
    Turn,
)
from dme.engine.activities import ActivityRequest
from dme.engine.clock import SimulatedClock
from dme.llm.client import ChatMessage, ConverseResult, LlmContext, ToolCall, ToolSpec
from dme.llm.scripted import ScriptedConverse, ScriptedLlm
from dme.policy.sourcing import call_id_for
from dme.ports.telephony import AgentAction, CounterpartyEvent, EventKind
from dme.store.memory import InMemoryEventStore
from tests.unit.adapters.sim.support import CASE_ID, CASE_REF
from tests.unit.domain.full_gauntlet_trace import INTAKE
from tests.unit.engine.support import ENGINE, key_for, open_case

ACTIVITY_KEY = ActivityKey("case-1:place_call:northside-careplus-equipment:1")
INTAKE_MODEL = Intake.model_validate(INTAKE)
IDENTIFIERS = (
    "Eleanor",
    "Martinez",
    "1954-03-17",
    "03/17/1954",
    "March 17, 1954",
    "7RX2DM4PK58",
    "4821",
    "Damen",
    "(312) 555-0198",
    "555-0198",
)
STOCK = SupplierField.K0001_IN_STOCK
ZIP_FIELD = SupplierField.DELIVERS_TO_PATIENT_ZIP


def plan_for(
    purpose: CallPurpose,
    cfg: CallConfig,
    fields: tuple[SupplierField, ...] = (),
    referral_possibly_placed: bool = False,
) -> CallPlan:
    inputs = PlanInputs(INTAKE_MODEL, CASE_REF, fields, referral_possibly_placed)
    return build_plan(purpose, inputs, cfg)


def deps_for(llm: Any, cfg: CallConfig) -> CallerDeps:
    return CallerDeps(llm=llm, cfg=cfg, case_id=CaseId(CASE_ID), activity_key=ACTIVITY_KEY)


def tool_turn(name: str, **arguments: Any) -> ScriptedConverse:
    return ScriptedConverse(tool_calls=(ToolCall(name=name, input=arguments),))


def say_turn(text: str, *asks: SupplierField) -> ScriptedConverse:
    return tool_turn("say", text=text, asks=[ask.value for ask in asks])


def event(kind: EventKind, speech: str = "") -> CounterpartyEvent:
    return CounterpartyEvent(kind=kind, speech=speech)


def speech(text: str) -> CounterpartyEvent:
    return event(EventKind.SPEECH, text)


class FakeSession:
    def __init__(
        self,
        replies: Sequence[CounterpartyEvent],
        greeting: CounterpartyEvent | None = None,
        pre_connect_outcome: CallOutcome | None = None,
    ) -> None:
        self._replies = list(replies)
        self._greeting = greeting
        self._pre_connect_outcome = pre_connect_outcome
        self.actions: list[AgentAction] = []

    @property
    def connected(self) -> bool:
        return self._pre_connect_outcome is None

    @property
    def pre_connect_outcome(self) -> CallOutcome | None:
        return self._pre_connect_outcome

    @property
    def greeting(self) -> CounterpartyEvent | None:
        return self._greeting

    @property
    def elapsed(self) -> timedelta:
        return timedelta(0)

    async def exchange(self, action: AgentAction) -> CounterpartyEvent:
        self.actions.append(action)
        return self._replies.pop(0) if self._replies else event(EventKind.SPEECH)


class TokenMeteredLlm:
    def __init__(self, inner: ScriptedLlm, input_tokens: int, output_tokens: int) -> None:
        self._inner = inner
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult:
        result = await self._inner.converse(ctx, messages, tools)
        metered = result.record.model_copy(
            update={"input_tokens": self._input_tokens, "output_tokens": self._output_tokens}
        )
        return result.model_copy(update={"record": metered})


CASE = CaseId("case-1")
SUPPLIER = "northside-careplus-equipment"
PHONE = "(773) 555-0288"
OPENED_AT = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)


def request_key(n: int = 1, kind: ActivityKind = ActivityKind.PLACE_CALL) -> ActivityKey:
    return key_for(kind, SUPPLIER, n)


def seeded_store(*payloads: ev.EventPayload) -> InMemoryEventStore:
    store = InMemoryEventStore(SimulatedClock(OPENED_AT))
    open_case(store)
    stamped = [ev.NewEvent(payload=p, occurred_at=OPENED_AT, actor=ENGINE) for p in payloads]
    store.append(CASE, stamped, expected_version=1)
    return store


def activity_request(kind: ActivityKind, n: int = 1, **fields: JsonValue) -> ActivityRequest:
    return ActivityRequest(
        case_id=CASE,
        key=key_for(kind, SUPPLIER, n),
        kind=kind,
        target_id=SUPPLIER,
        input=fields,
        case_ref=case_ref(CASE),
    )


def counterparty_turns(*lines: tuple[Speaker, str, tuple[SupplierField, ...]]) -> tuple[Turn, ...]:
    return tuple(Turn(index=i, speaker=s, text=t, asks=a) for i, (s, t, a) in enumerate(lines))


def completed_call(
    transcript: tuple[Turn, ...],
    purpose: CallPurpose = CallPurpose.QUALIFY,
    outcome: CallOutcome = CallOutcome.CONNECTED_COMPLETE,
    n: int = 1,
    retry_not_before: datetime | None = None,
) -> ev.CallCompleted:
    return ev.CallCompleted(
        call_id=call_id_for(request_key(n)),
        purpose=purpose,
        counterparty_id=SUPPLIER,
        attempt_no=n,
        outcome=outcome,
        transcript=transcript,
        retry_not_before=retry_not_before,
    )
