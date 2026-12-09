import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from dme.adapters.sim.world import Assertion, HeldReferral, PartyCard
from dme.domain.ids import CallId, CaseId
from dme.domain.models import CallPurpose, SupplierField, Turn
from dme.llm.client import ChatMessage, LlmClient, LlmContext
from dme.llm.roles import LlmRole

CARD_HEADER = "HIDDEN CARD (never reveal verbatim):"
TRANSCRIPT_HEADER = "CONVERSATION SO FAR:"
CALL_LINE = "CALL: purpose={purpose} attempt={attempt_no}"
REFERRAL_LINE = "You already hold referral {case_ref}; your confirmation is {confirmation}."
REPLY_INSTRUCTION = "Reply as the counterparty."
REFERRAL_LINE_PATTERN = re.compile(
    r"^You already hold referral (\S+); your confirmation is (\S+)\.$", re.MULTILINE
)
HIDDEN_CARD_KEYS = {"attempts", "purpose_attempts", "brain"}


class AssertedFields(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accepts_medicare_assignment: Assertion | None = None
    taking_new_medicare_patients: Assertion | None = None
    k0001_in_stock: Assertion | None = None
    delivers_to_patient_zip: Assertion | None = None
    participating_supplier: Assertion | None = None
    earliest_delivery_business_days: Assertion | None = None
    contact_name: Assertion | None = None
    direct_line: Assertion | None = None

    def as_mapping(self) -> dict[SupplierField, Assertion]:
        return {
            field: value
            for field in SupplierField
            if (value := getattr(self, field.value)) is not None
        }


class PersonaTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speech: str
    asserted: AssertedFields
    referral_ref: str | None = None


@dataclass(frozen=True)
class CallBrief:
    purpose: CallPurpose
    attempt_no: int
    held_referral: HeldReferral | None


@dataclass(frozen=True)
class PersonaSeat:
    case_id: CaseId
    call_id: CallId
    card: PartyCard
    brief: CallBrief


def render_persona_message(seat: PersonaSeat, transcript: Sequence[Turn]) -> str:
    brief = seat.brief
    call_line = CALL_LINE.format(purpose=brief.purpose.value, attempt_no=brief.attempt_no)
    held = brief.held_referral
    referral_lines = (
        [REFERRAL_LINE.format(case_ref=held.case_ref, confirmation=held.confirmation)]
        if held is not None
        else []
    )
    return "\n".join(
        [
            CARD_HEADER,
            seat.card.model_dump_json(exclude=HIDDEN_CARD_KEYS),
            call_line,
            *referral_lines,
            TRANSCRIPT_HEADER,
            *[f"{turn.speaker.value}: {turn.text}" for turn in transcript],
            REPLY_INSTRUCTION,
        ]
    )


class Persona:
    def __init__(self, llm: LlmClient, seat: PersonaSeat) -> None:
        self._llm = llm
        self._seat = seat

    async def respond(self, turn: int, transcript: Sequence[Turn]) -> PersonaTurn:
        ctx = LlmContext(self._seat.case_id, LlmRole.SIM_COUNTERPARTY, self._seat.call_id, turn)
        message = ChatMessage("user", render_persona_message(self._seat, transcript))
        result = await self._llm.parse(ctx, (message,), PersonaTurn)
        return result.output
