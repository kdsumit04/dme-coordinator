import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from dme.agents.call_plans import CallPlan, CaseRead, PlanInputs, build_plan
from dme.agents.extraction import single_line
from dme.config import Call as CallConfig
from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId, SupplierId
from dme.domain.models import (
    QUALIFY_PURPOSES,
    CallOutcome,
    CallPurpose,
    EscalationReason,
    LlmProvenance,
    Speaker,
    SupplierField,
    Turn,
    Workstream,
)
from dme.domain.state import commit_call_may_have_connected
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.engine.clock import Clock
from dme.errors import ProviderError
from dme.llm.client import (
    ChatMessage,
    ConverseResult,
    LlmCallRecord,
    LlmClient,
    LlmContext,
    ToolSpec,
)
from dme.llm.roles import LlmRole
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.phi import call_policy, scan
from dme.policy.retry import (
    QUALIFY_RETRY_RULES,
    RetryContext,
    next_attempt,
    next_commit_attempt,
)
from dme.policy.sourcing import call_id_for
from dme.ports.telephony import (
    CallSession,
    CounterpartyEvent,
    DialRequest,
    EndCall,
    EventKind,
    PressDigits,
    Say,
    TelephonyPort,
    WaitOnHold,
)
from dme.store.event_store import EventStore

DIGITS_PATTERN = r"^[0-9*#]{1,8}$"
FIRST_LLM_TURN = 0
HANG_UP_CAP = "CAP_REACHED"
HANG_UP_VOICEMAIL = "VOICEMAIL"
HANG_UP_ESCALATED = "ESCALATED"
HANG_UP_PROVIDER_ERROR = "PROVIDER_ERROR"
MARKER_IVR_MENU = "[IVR MENU]"
MARKER_ON_HOLD = "[ON HOLD]"
MARKER_IVR_DEAD_END = "[IVR DEAD END]"
MARKER_HUNG_UP = "[COUNTERPARTY HUNG UP]"
MARKER_REJECTED = "[ACTION REJECTED]"
NOTHING_LEFT = "none"


class EndReason(StrEnum):
    COMPLETE = "COMPLETE"
    VOICEMAIL_DETECTED = "VOICEMAIL_DETECTED"
    WRONG_NUMBER = "WRONG_NUMBER"
    COUNTERPARTY_ENDED = "COUNTERPARTY_ENDED"
    CALLBACK_REQUESTED = "CALLBACK_REQUESTED"


class CounterpartyRequest(StrEnum):
    SSN_REQUESTED = "SSN_REQUESTED"
    PAYMENT_REQUESTED = "PAYMENT_REQUESTED"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    ASKED_FOR_HUMAN = "ASKED_FOR_HUMAN"


class EndedBy(StrEnum):
    END_CALL = "end_call"
    ESCALATE_TO_HUMAN = "escalate_to_human"
    COUNTERPARTY_HUNG_UP = "COUNTERPARTY_HUNG_UP"
    IVR_DEAD_END = "IVR_DEAD_END"
    CAP_REACHED = "CAP_REACHED"
    VOICEMAIL_SCRIPT = "VOICEMAIL_SCRIPT"
    PRE_CONNECT = "PRE_CONNECT"


class _ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SayInput(_ToolInput):
    text: str = Field(min_length=1)
    asks: list[SupplierField]


class PressDigitsInput(_ToolInput):
    digits: str = Field(pattern=DIGITS_PATTERN)


class WaitOnHoldInput(_ToolInput):
    pass


class EndCallInput(_ToolInput):
    reason: EndReason


class EscalateInput(_ToolInput):
    reason: CounterpartyRequest


CALLER_TOOLS = (
    ToolSpec("say", "Speak one short utterance to the other party.", SayInput),
    ToolSpec("press_digits", "Press phone keypad digits to answer an IVR menu.", PressDigitsInput),
    ToolSpec("wait_on_hold", "Stay on the line while on hold.", WaitOnHoldInput),
    ToolSpec("end_call", "Hang up the call.", EndCallInput),
    ToolSpec("escalate_to_human", "Hand the call to a person.", EscalateInput),
)
TOOL_INPUT_MODELS = {tool.name: tool.input_model for tool in CALLER_TOOLS}


@dataclass(frozen=True)
class CallerDeps:
    llm: LlmClient
    cfg: CallConfig
    case_id: CaseId
    activity_key: ActivityKey


@dataclass(frozen=True)
class CallResult:
    transcript: tuple[Turn, ...]
    outcome: CallOutcome
    ended_by: EndedBy
    end_reason: EndReason | None
    escalation_reason: CounterpartyRequest | None
    llm_records: tuple[LlmCallRecord, ...]
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class _Ending:
    outcome: CallOutcome
    ended_by: EndedBy
    hang_up: str | None = None
    end_reason: EndReason | None = None
    escalation_reason: CounterpartyRequest | None = None


class _Rejected(Exception):
    pass


def render_turn_message(plan: CallPlan, log: Sequence[str], asked: set[SupplierField]) -> str:
    remaining = [f.value for f in plan.required_fields if f not in asked]
    lines = [
        f"PURPOSE: {plan.purpose.value}",
        f"GOAL: {plan.goal}",
        f"FIELDS STILL TO ASK: {', '.join(remaining) or NOTHING_LEFT}",
        "FACTS YOU MAY STATE:",
        *[f"- {name}: {value}" for name, value in plan.facts.items()],
        f"FORBIDDEN TOPICS: {'; '.join(plan.forbidden_topics)}",
    ]
    if plan.case_ref is not None:
        lines.append(f"REFERRAL REFERENCE: {plan.case_ref}")
    return "\n".join([*lines, "CONVERSATION SO FAR:", *map(single_line, log)])


class _CallRun:
    def __init__(self, plan: CallPlan, session: CallSession, deps: CallerDeps) -> None:
        self._plan = plan
        self._session = session
        self._deps = deps
        self._turns: list[Turn] = []
        self._log: list[str] = []
        self._records: list[LlmCallRecord] = []
        self._last_event: CounterpartyEvent | None = None
        self._llm_turns = FIRST_LLM_TURN
        self._failed_in_a_row = 0
        self._disclosed = False

    async def execute(self) -> CallResult:
        ending = await self._open()
        while ending is None:
            await self._disclose_once_on_the_line()
            ending = self._terminal_event_ending() or await self._take_turn()
        if ending.hang_up is not None:
            await self._session.exchange(EndCall(reason=ending.hang_up))
        return self._result(ending)

    async def _open(self) -> _Ending | None:
        if not self._session.connected:
            return await self._pre_connect_ending()
        if self._session.greeting is not None:
            self._absorb(self._session.greeting)
        return None

    async def _disclose_once_on_the_line(self) -> None:
        event = self._last_event
        on_the_line = event is None or event.kind is EventKind.SPEECH
        if on_the_line and not self._disclosed:
            self._disclosed = True
            await self._speak(self._plan.disclosure)

    async def _pre_connect_ending(self) -> _Ending:
        outcome = self._session.pre_connect_outcome or CallOutcome.DISCONNECTED
        if outcome is CallOutcome.VOICEMAIL:
            return await self._voicemail_ending(EndedBy.VOICEMAIL_SCRIPT)
        return _Ending(outcome, EndedBy.PRE_CONNECT)

    async def _voicemail_ending(
        self, ended_by: EndedBy, end_reason: EndReason | None = None
    ) -> _Ending:
        await self._speak(self._plan.voicemail_script)
        return _Ending(
            CallOutcome.VOICEMAIL, ended_by, hang_up=HANG_UP_VOICEMAIL, end_reason=end_reason
        )

    def _terminal_event_ending(self) -> _Ending | None:
        kind = self._last_event.kind if self._last_event is not None else None
        if kind is EventKind.HUNG_UP:
            return _Ending(self._conversation_outcome(), EndedBy.COUNTERPARTY_HUNG_UP)
        if kind is EventKind.IVR_DEAD_END:
            return _Ending(CallOutcome.IVR_DEAD_END, EndedBy.IVR_DEAD_END)
        if self._cap_reached():
            return _Ending(CallOutcome.CAP_REACHED, EndedBy.CAP_REACHED, hang_up=HANG_UP_CAP)
        return None

    def _cap_reached(self) -> bool:
        tokens = sum(r.input_tokens + r.output_tokens for r in self._records)
        return (
            self._llm_turns >= self._deps.cfg.max_turns
            or tokens >= self._deps.cfg.max_llm_tokens
            or self._failed_in_a_row >= self._deps.cfg.max_consecutive_failed_turns
        )

    async def _take_turn(self) -> _Ending | None:
        ctx = LlmContext(
            self._deps.case_id, LlmRole.CALLER, self._deps.activity_key, self._llm_turns
        )
        message = ChatMessage("user", render_turn_message(self._plan, self._log, self._asked()))
        result = await self._deps.llm.converse(ctx, (message,), CALLER_TOOLS)
        self._records.append(result.record)
        self._llm_turns += 1
        try:
            ending = await self._act_on(result)
        except _Rejected:
            self._failed_in_a_row += 1
            self._log.append(MARKER_REJECTED)
            return None
        self._failed_in_a_row = 0
        return ending

    async def _act_on(self, result: ConverseResult) -> _Ending | None:
        if len(result.tool_calls) != 1:
            raise _Rejected
        call = result.tool_calls[0]
        model = TOOL_INPUT_MODELS.get(call.name)
        if model is None:
            raise _Rejected
        try:
            arguments = model.model_validate(call.input)
        except ValidationError as invalid:
            raise _Rejected from invalid
        return await self._dispatch(arguments)

    async def _dispatch(self, arguments: BaseModel) -> _Ending | None:
        match arguments:
            case SayInput():
                await self._on_say(arguments)
                return None
            case PressDigitsInput():
                await self._on_press_digits(arguments)
                return None
            case WaitOnHoldInput():
                await self._on_wait_on_hold()
                return None
            case EndCallInput():
                return await self._on_end_call(arguments)
            case EscalateInput():
                return await self._on_escalate(arguments)
        raise _Rejected

    async def _on_say(self, arguments: SayInput) -> None:
        if not set(arguments.asks) <= set(self._plan.required_fields):
            raise _Rejected
        await self._speak(arguments.text, tuple(arguments.asks))

    async def _on_press_digits(self, arguments: PressDigitsInput) -> None:
        self._absorb(await self._session.exchange(PressDigits(digits=arguments.digits)))

    async def _on_wait_on_hold(self) -> None:
        self._absorb(await self._session.exchange(WaitOnHold()))

    async def _on_end_call(self, arguments: EndCallInput) -> _Ending:
        reason = arguments.reason
        if reason is EndReason.VOICEMAIL_DETECTED:
            return await self._voicemail_ending(EndedBy.END_CALL, reason)
        outcomes = {
            EndReason.COMPLETE: self._conversation_outcome(),
            EndReason.COUNTERPARTY_ENDED: self._conversation_outcome(),
            EndReason.CALLBACK_REQUESTED: CallOutcome.CONNECTED_PARTIAL,
            EndReason.WRONG_NUMBER: CallOutcome.DISCONNECTED,
        }
        return _Ending(outcomes[reason], EndedBy.END_CALL, hang_up=reason.value, end_reason=reason)

    async def _on_escalate(self, arguments: EscalateInput) -> _Ending:
        return _Ending(
            CallOutcome.COUNTERPARTY_REQUESTED_HUMAN,
            EndedBy.ESCALATE_TO_HUMAN,
            hang_up=HANG_UP_ESCALATED,
            escalation_reason=arguments.reason,
        )

    async def _speak(self, text: str, asks: tuple[SupplierField, ...] = ()) -> None:
        self._add_turn(Speaker.AGENT, text, asks)
        self._absorb(await self._session.exchange(Say(text=text, asks=asks)))

    def _absorb(self, event: CounterpartyEvent) -> None:
        self._last_event = event
        if event.kind is EventKind.SPEECH and event.speech:
            self._add_turn(Speaker.COUNTERPARTY, event.speech)
            return
        marker = self._marker(event)
        if marker:
            self._log.append(marker)

    @staticmethod
    def _marker(event: CounterpartyEvent) -> str:
        markers = {
            EventKind.IVR_MENU: f"{MARKER_IVR_MENU} {event.speech}",
            EventKind.IVR_DEAD_END: f"{MARKER_IVR_DEAD_END} {event.speech}",
            EventKind.HOLD: MARKER_ON_HOLD,
            EventKind.HUNG_UP: MARKER_HUNG_UP,
        }
        return markers.get(event.kind, "")

    def _add_turn(self, speaker: Speaker, text: str, asks: tuple[SupplierField, ...] = ()) -> None:
        self._turns.append(Turn(index=len(self._turns), speaker=speaker, text=text, asks=asks))
        self._log.append(f"{speaker.value}: {text}")

    def _asked(self) -> set[SupplierField]:
        return {ask for turn in self._turns if turn.speaker is Speaker.AGENT for ask in turn.asks}

    def _conversation_outcome(self) -> CallOutcome:
        if set(self._plan.required_fields) <= self._asked():
            return CallOutcome.CONNECTED_COMPLETE
        return CallOutcome.CONNECTED_PARTIAL

    def _result(self, ending: _Ending) -> CallResult:
        return CallResult(
            transcript=tuple(self._turns),
            outcome=ending.outcome,
            ended_by=ending.ended_by,
            end_reason=ending.end_reason,
            escalation_reason=ending.escalation_reason,
            llm_records=tuple(self._records),
            input_tokens=sum(r.input_tokens for r in self._records),
            output_tokens=sum(r.output_tokens for r in self._records),
        )


async def run_call(plan: CallPlan, session: CallSession, deps: CallerDeps) -> CallResult:
    try:
        return await _CallRun(plan, session, deps).execute()
    except ProviderError:
        with contextlib.suppress(ProviderError):
            await session.exchange(EndCall(reason=HANG_UP_PROVIDER_ERROR))
        raise


CALLER_PROVENANCE_ROLE = LlmRole.CALLER.value
QUALIFY_EXTRACTED_OUTCOMES = frozenset({CallOutcome.CONNECTED_PARTIAL})
EXHAUSTIBLE_OUTCOMES = frozenset(QUALIFY_RETRY_RULES) | {CallOutcome.DISCONNECTED}
COMMIT_UNREACHABLE_REASON = "commit call ended {outcome} with attempts exhausted"


class CallOrder(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    purpose: CallPurpose
    attempt_no: PositiveInt
    fields: tuple[SupplierField, ...] = ()
    phone: str


@dataclass(frozen=True)
class PlaceCallDeps:
    telephony: TelephonyPort
    llm: LlmClient
    cfg: PolicyConfig
    clock: Clock
    store: EventStore


def summed_provenance(records: Sequence[LlmCallRecord]) -> LlmProvenance | None:
    if not records:
        return None
    last = records[-1]
    return LlmProvenance(
        role=CALLER_PROVENANCE_ROLE,
        model=last.model,
        prompt_version=last.prompt_version,
        input_tokens=sum(r.input_tokens for r in records),
        output_tokens=sum(r.output_tokens for r in records),
        cost_usd=sum(r.cost_usd for r in records),
    )


class PlaceCallExecutor:
    def __init__(self, deps: PlaceCallDeps) -> None:
        self._deps = deps
        self._calendar = BusinessCalendar.from_policy(deps.cfg)

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        deps = self._deps
        order = CallOrder.model_validate(dict(request.input))
        read = CaseRead.load(deps.store, request.case_id)
        plan = build_plan(order.purpose, self._plan_inputs(request, order, read), deps.cfg.call)
        session = await deps.telephony.dial(self._dial_request(request, order))
        caller_deps = CallerDeps(deps.llm, deps.cfg.call, request.case_id, request.key)
        result = await run_call(plan, session, caller_deps)
        payloads = self._payloads(request, order, read, result)
        return ActivityOutput(payloads, summed_provenance(result.llm_records))

    @staticmethod
    def _plan_inputs(request: ActivityRequest, order: CallOrder, read: CaseRead) -> PlanInputs:
        contact = read.contact(request.target_id)
        return PlanInputs(
            read.state.intake, request.case_ref, order.fields, contact.referral_possibly_placed
        )

    @staticmethod
    def _dial_request(request: ActivityRequest, order: CallOrder) -> DialRequest:
        return DialRequest(
            case_id=request.case_id,
            call_id=call_id_for(request.key),
            activity_key=request.key,
            case_ref=request.case_ref,
            counterparty_id=request.target_id,
            phone=order.phone,
            purpose=order.purpose,
            attempt_no=order.attempt_no,
        )

    def _payloads(
        self, request: ActivityRequest, order: CallOrder, read: CaseRead, result: CallResult
    ) -> tuple[ev.EventPayload, ...]:
        now = self._deps.clock.now()
        retry_at = self._retry_not_before(request, order, read, result, now)
        completed = ev.CallCompleted(
            call_id=call_id_for(request.key),
            purpose=order.purpose,
            counterparty_id=request.target_id,
            attempt_no=order.attempt_no,
            outcome=result.outcome,
            transcript=result.transcript,
            retry_not_before=retry_at,
        )
        escalation = EscalationContext(read.state, now, self._deps.cfg)
        return (
            completed,
            *self._guardrail(request, order, result, escalation),
            *self._human_request(result, escalation),
            *self._exhaustion(request, order, result, retry_at),
        )

    def _retry_not_before(
        self,
        request: ActivityRequest,
        order: CallOrder,
        read: CaseRead,
        result: CallResult,
        now: datetime,
    ) -> datetime | None:
        commit = order.purpose is CallPurpose.COMMIT
        purposes = frozenset({CallPurpose.COMMIT}) if commit else QUALIFY_PURPOSES
        outcome = None if commit else result.outcome
        prior = read.prior_call_count(request.target_id, purposes, outcome)
        context = RetryContext(
            now=now,
            outcome_count=prior + 1,
            kind=CounterpartyKind.SUPPLIER,
            calendar=self._calendar,
            policy=self._deps.cfg.retry,
        )
        rule = next_commit_attempt if commit else next_attempt
        return rule(result.outcome, context)

    def _guardrail(
        self,
        request: ActivityRequest,
        order: CallOrder,
        result: CallResult,
        escalation: EscalationContext,
    ) -> tuple[ev.EventPayload, ...]:
        policy = call_policy(
            order.purpose,
            escalation.state.intake,
            (self._deps.cfg.call.contact_number, order.phone),
            [t.text for t in result.transcript if t.speaker is Speaker.COUNTERPARTY],
        )
        kinds = scan(result.transcript, policy)
        if not kinds:
            return ()
        raised = build_escalation(
            EscalationReason.GUARDRAIL_VIOLATION,
            replace(escalation, workstream_override=Workstream.SOURCING),
        )
        return (ev.PhiDisclosureViolation(call_id=call_id_for(request.key), kinds=kinds), raised)

    @staticmethod
    def _human_request(
        result: CallResult, escalation: EscalationContext
    ) -> tuple[ev.EventPayload, ...]:
        if result.escalation_reason is None:
            return ()
        return (build_escalation(EscalationReason.COUNTERPARTY_REQUESTED_HUMAN, escalation),)

    @staticmethod
    def _exhaustion(
        request: ActivityRequest, order: CallOrder, result: CallResult, retry_at: datetime | None
    ) -> tuple[ev.EventPayload, ...]:
        commit = order.purpose is CallPurpose.COMMIT
        if commit and commit_call_may_have_connected(result.outcome, result.transcript):
            return ()
        if (
            retry_at is not None
            or result.outcome not in EXHAUSTIBLE_OUTCOMES - QUALIFY_EXTRACTED_OUTCOMES
        ):
            return ()
        supplier_id = SupplierId(request.target_id)
        if commit:
            reason = COMMIT_UNREACHABLE_REASON.format(outcome=result.outcome.value)
            return (ev.SupplierCommitFailed(supplier_id=supplier_id, reason=reason),)
        return (ev.SupplierUnreachable(supplier_id=supplier_id),)
