from datetime import timedelta
from enum import StrEnum
from typing import Protocol

from pydantic import PositiveInt

from dme.domain.ids import ActivityKey, CallId, CaseId
from dme.domain.models import CallOutcome, CallPurpose, DomainModel, SupplierField


class DialRequest(DomainModel):
    case_id: CaseId
    call_id: CallId
    activity_key: ActivityKey
    case_ref: str
    counterparty_id: str
    phone: str
    purpose: CallPurpose
    attempt_no: PositiveInt


class Say(DomainModel):
    text: str
    asks: tuple[SupplierField, ...] = ()


class PressDigits(DomainModel):
    digits: str


class WaitOnHold(DomainModel):
    pass


class EndCall(DomainModel):
    reason: str


AgentAction = Say | PressDigits | WaitOnHold | EndCall


class EventKind(StrEnum):
    SPEECH = "SPEECH"
    IVR_MENU = "IVR_MENU"
    IVR_DEAD_END = "IVR_DEAD_END"
    HOLD = "HOLD"
    HUNG_UP = "HUNG_UP"


class CounterpartyEvent(DomainModel):
    kind: EventKind
    speech: str


class CallSession(Protocol):
    @property
    def connected(self) -> bool: ...

    @property
    def pre_connect_outcome(self) -> CallOutcome | None: ...

    @property
    def greeting(self) -> CounterpartyEvent | None: ...

    @property
    def elapsed(self) -> timedelta: ...

    async def exchange(self, action: AgentAction) -> CounterpartyEvent: ...


class TelephonyPort(Protocol):
    async def dial(self, request: DialRequest) -> CallSession: ...
