from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum

from dme.adapters.sim.personas import CallBrief, Persona, PersonaSeat
from dme.adapters.sim.world import AttemptScript, IvrScript, SimOutcome, SimWorld
from dme.domain.models import CallOutcome, CallPurpose, Speaker, SupplierField, Turn
from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure, report_provider_failure
from dme.llm.client import LlmClient
from dme.ports.telephony import (
    AgentAction,
    CallSession,
    CounterpartyEvent,
    DialRequest,
    EndCall,
    EventKind,
    PressDigits,
    Say,
    WaitOnHold,
)

PROVIDER = "sim_telephony"
DTMF_TERMINATOR = "#"
SILENCE = CounterpartyEvent(kind=EventKind.SPEECH, speech="")
HOLD = CounterpartyEvent(kind=EventKind.HOLD, speech="")
HUNG_UP = CounterpartyEvent(kind=EventKind.HUNG_UP, speech="")
PRE_CONNECT_OUTCOMES = {
    SimOutcome.NO_ANSWER: CallOutcome.NO_ANSWER,
    SimOutcome.BUSY: CallOutcome.BUSY,
    SimOutcome.VOICEMAIL: CallOutcome.VOICEMAIL,
    SimOutcome.DISCONNECTED: CallOutcome.DISCONNECTED,
}


class Stage(StrEnum):
    HOLD = "HOLD"
    HUMAN = "HUMAN"
    VOICEMAIL = "VOICEMAIL"
    ENDED = "ENDED"


def _speech(text: str) -> CounterpartyEvent:
    return CounterpartyEvent(kind=EventKind.SPEECH, speech=text)


def _normalise_digits(digits: str) -> str:
    return digits.replace(DTMF_TERMINATOR, "")


def _accepted_digits(ivr: IvrScript) -> set[str]:
    paths = (ivr.correct_digits, ivr.alternate_digits)
    return {_normalise_digits(path) for path in paths if path is not None}


@dataclass(frozen=True)
class CallContext:
    world: SimWorld
    request: DialRequest


class SimCall:
    def __init__(self, context: CallContext, script: AttemptScript, persona: Persona) -> None:
        self._world = context.world
        self._request = context.request
        self._script = script
        self._persona = persona
        self._transcript: list[Turn] = []
        self._persona_turns = 0
        self._holds_left = script.hold_turns
        self._elapsed = timedelta(seconds=self._world.spec.sim_timing.ring_seconds)
        self._stage = Stage.ENDED
        self._ivr: IvrScript | None = None
        self.connected = script.outcome in (SimOutcome.CONNECTED, SimOutcome.VOICEMAIL_UNDETECTED)
        self.pre_connect_outcome = PRE_CONNECT_OUTCOMES.get(script.outcome)
        self.greeting: CounterpartyEvent | None = None
        self._handlers: dict[Stage, Callable[[AgentAction], Awaitable[CounterpartyEvent]]] = {
            Stage.HOLD: self._on_hold,
            Stage.HUMAN: self._on_human,
            Stage.VOICEMAIL: self._on_voicemail,
            Stage.ENDED: self._on_ended,
        }

    @property
    def elapsed(self) -> timedelta:
        return self._elapsed

    async def open_line(self) -> None:
        outcome = self._script.outcome
        if outcome is SimOutcome.VOICEMAIL:
            self._stage = Stage.VOICEMAIL
        elif outcome is SimOutcome.VOICEMAIL_UNDETECTED:
            self._stage = Stage.VOICEMAIL
            self.greeting = _speech(self._script.voicemail_greeting or "")
        elif outcome is SimOutcome.CONNECTED:
            self.greeting = await self._connect()

    async def exchange(self, action: AgentAction) -> CounterpartyEvent:
        self._elapsed += timedelta(seconds=self._world.spec.sim_timing.seconds_per_turn)
        if isinstance(action, Say):
            self._world.record_spoken(self._request.call_id, action.text)
        if isinstance(action, EndCall):
            self._stage = Stage.ENDED
            self._ivr = None
            return HUNG_UP
        if self._ivr is not None:
            return await self._on_ivr(self._ivr, action)
        return await self._handlers[self._stage](action)

    async def _connect(self) -> CounterpartyEvent:
        self._ivr = self._script.ivr
        if self._ivr is None:
            return await self._hold_or_human()
        return CounterpartyEvent(kind=EventKind.IVR_MENU, speech=self._ivr.menu_speech)

    async def _hold_or_human(self) -> CounterpartyEvent:
        if self._holds_left > 0:
            self._holds_left -= 1
            self._stage = Stage.HOLD
            return HOLD
        self._stage = Stage.HUMAN
        return await self._human_reply()

    async def _on_ivr(self, ivr: IvrScript, action: AgentAction) -> CounterpartyEvent:
        if not isinstance(action, PressDigits):
            return CounterpartyEvent(kind=EventKind.IVR_MENU, speech=ivr.menu_speech)
        self._ivr = None
        if _normalise_digits(action.digits) not in _accepted_digits(ivr):
            self._stage = Stage.ENDED
            return CounterpartyEvent(kind=EventKind.IVR_DEAD_END, speech=ivr.dead_end_speech)
        return await self._hold_or_human()

    async def _on_hold(self, action: AgentAction) -> CounterpartyEvent:
        if isinstance(action, WaitOnHold):
            return await self._hold_or_human()
        return HOLD

    async def _on_human(self, action: AgentAction) -> CounterpartyEvent:
        if not isinstance(action, Say):
            return SILENCE
        self._append(Speaker.AGENT, action.text, action.asks)
        return await self._human_reply()

    async def _on_voicemail(self, action: AgentAction) -> CounterpartyEvent:
        return SILENCE

    async def _on_ended(self, action: AgentAction) -> CounterpartyEvent:
        return HUNG_UP

    async def _human_reply(self) -> CounterpartyEvent:
        turn = self._persona_turns
        reply = await self._persona.respond(turn, tuple(self._transcript))
        self._persona_turns += 1
        self._world.record_asserted(self._request.call_id, turn, reply.asserted.as_mapping())
        self._record_placement(reply.referral_ref)
        self._append(Speaker.COUNTERPARTY, reply.speech)
        return _speech(reply.speech)

    def _record_placement(self, referral_ref: str | None) -> None:
        # Live personas re-quote referral_ref when re-confirming a held referral; not a placement.
        request = self._request
        if referral_ref is None or request.purpose is not CallPurpose.COMMIT:
            return
        if self._world.held_referral(request.counterparty_id, request.case_ref) is not None:
            return
        self._world.record_referral(request.counterparty_id, request.case_ref, referral_ref)

    def _append(self, speaker: Speaker, text: str, asks: tuple[SupplierField, ...] = ()) -> None:
        self._transcript.append(
            Turn(index=len(self._transcript), speaker=speaker, text=text, asks=asks)
        )


class SimTelephony:
    def __init__(self, world: SimWorld, persona_llm: LlmClient) -> None:
        self._world = world
        self._persona_llm = persona_llm

    async def dial(self, request: DialRequest) -> CallSession:
        card = self._world.party_card(request.counterparty_id)
        if card is None:
            raise self._failure(request, ProviderErrorKind.BAD_REQUEST)
        script = card.script_for(request.purpose, request.attempt_no)
        if script.outcome is SimOutcome.PROVIDER_ERROR:
            raise self._failure(request, ProviderErrorKind.UPSTREAM_5XX)
        seat = PersonaSeat(
            request.case_id, request.call_id, card.with_overrides(script), self._brief(request)
        )
        call = SimCall(CallContext(self._world, request), script, Persona(self._persona_llm, seat))
        await call.open_line()
        return call

    def _brief(self, request: DialRequest) -> CallBrief:
        held = (
            self._world.held_referral(request.counterparty_id, request.case_ref)
            if request.purpose is CallPurpose.COMMIT
            else None
        )
        return CallBrief(request.purpose, request.attempt_no, held)

    @staticmethod
    def _failure(request: DialRequest, kind: ProviderErrorKind) -> ProviderError:
        failure = ProviderFailure(PROVIDER, "dial", kind)
        return report_provider_failure(failure, {"case_id": request.case_id})
