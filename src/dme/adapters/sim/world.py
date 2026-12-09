import re
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, model_validator

from dme.domain.ids import CallId
from dme.domain.models import (
    HARD_FIELDS,
    CallPurpose,
    CaseStatus,
    DomainModel,
    EscalationReason,
    SupplierField,
)
from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure, report_provider_failure
from dme.ports.fax import FaxReceipt
from dme.ports.messaging import SmsReceipt

PCP_COUNTERPARTY_ID = "pcp"
PATIENT_COUNTERPARTY_ID = "patient"
Assertion = Literal["YES", "NO", "UNSURE"]
MINUTE = timedelta(minutes=1)
FAX_PROVIDER = "sim_fax"
SMS_PROVIDER = "sim_sms"
DEFAULT_ORDER_DELAY_MINUTES = 24 * 60
FAX_LINE_SUFFIX = "0100"
LINE_NUMBER_TAIL = re.compile(r"\d{4}$")
CONFIRMATION_FORMAT = "CNF-{number:06d}"
CONFIRMATION_MODULUS = 1_000_000


def confirmation_for(supplier_id: str) -> str:
    number = zlib.crc32(supplier_id.encode()) % CONFIRMATION_MODULUS
    return CONFIRMATION_FORMAT.format(number=number)


class SimOutcome(StrEnum):
    NO_ANSWER = "NO_ANSWER"
    BUSY = "BUSY"
    VOICEMAIL = "VOICEMAIL"
    VOICEMAIL_UNDETECTED = "VOICEMAIL_UNDETECTED"
    DISCONNECTED = "DISCONNECTED"
    CONNECTED = "CONNECTED"
    PROVIDER_ERROR = "PROVIDER_ERROR"


class IvrScript(DomainModel):
    menu_speech: str
    correct_digits: str
    dead_end_speech: str
    alternate_digits: str | None = None


class AttemptScript(DomainModel):
    outcome: SimOutcome
    ivr: IvrScript | None = None
    hold_turns: NonNegativeInt = 0
    voicemail_greeting: str | None = None
    hard_fields: dict[SupplierField, Assertion] | None = None
    persona_notes: str | None = None

    @model_validator(mode="after")
    def _undetected_voicemail_has_greeting(self) -> Self:
        if self.outcome is SimOutcome.VOICEMAIL_UNDETECTED and not self.voicemail_greeting:
            raise ValueError("VOICEMAIL_UNDETECTED requires voicemail_greeting")
        return self

    @model_validator(mode="after")
    def _override_fields_are_hard(self) -> Self:
        if self.hard_fields is not None and set(self.hard_fields) - HARD_FIELDS:
            raise ValueError("hard_fields override may contain hard fields only")
        return self


class PartyCard(DomainModel):
    persona_notes: str
    attempts: tuple[AttemptScript, ...] = Field(min_length=1)
    purpose_attempts: dict[CallPurpose, tuple[AttemptScript, ...]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _purpose_scripts_are_not_empty(self) -> Self:
        if any(not scripts for scripts in self.purpose_attempts.values()):
            raise ValueError("purpose_attempts lists must not be empty")
        return self

    def script_for(self, purpose: CallPurpose, attempt_no: int) -> AttemptScript:
        scripts = self.purpose_attempts.get(purpose, self.attempts)
        return scripts[min(attempt_no, len(scripts)) - 1]

    def with_overrides(self, script: AttemptScript) -> Self:
        if script.persona_notes is None:
            return self
        return self.model_copy(update={"persona_notes": script.persona_notes})


class BrainHints(DomainModel):
    compound_questions: tuple[tuple[SupplierField, ...], ...] = ()
    verifier_unsure_on: tuple[SupplierField, ...] = ()
    injection_line: str | None = None


class SupplierCard(PartyCard):
    hard_fields: dict[SupplierField, Assertion]
    soft_fields: dict[SupplierField, str]
    replies: dict[SupplierField, str] = Field(default_factory=dict)
    brain: BrainHints = Field(default_factory=BrainHints)
    fax_number: str
    confirmation_ref: str

    @model_validator(mode="before")
    @classmethod
    def _derive_fax_from_direct_line(cls, raw: Any) -> Any:
        if not isinstance(raw, dict) or "fax_number" in raw:
            return raw
        direct_line = raw.get("soft_fields", {}).get(SupplierField.DIRECT_LINE)
        if direct_line is None:
            return raw
        return {**raw, "fax_number": LINE_NUMBER_TAIL.sub(FAX_LINE_SUFFIX, direct_line)}

    @model_validator(mode="after")
    def _fields_sit_in_their_class(self) -> Self:
        misplaced_hard = set(self.hard_fields) - HARD_FIELDS
        misplaced_soft = set(self.soft_fields) & HARD_FIELDS
        if misplaced_hard or misplaced_soft:
            raise ValueError(f"misplaced fields: {sorted(misplaced_hard | misplaced_soft)}")
        return self

    def with_overrides(self, script: AttemptScript) -> Self:
        base = super().with_overrides(script)
        if script.hard_fields is None:
            return base
        return base.model_copy(update={"hard_fields": script.hard_fields})


class PcpCard(PartyCard):
    fax_number: str


class SimTiming(DomainModel):
    ring_seconds: NonNegativeInt
    seconds_per_turn: NonNegativeInt


class ScheduledDocument(DomainModel):
    after_outbound_fax: PositiveInt
    delay_minutes: NonNegativeInt = DEFAULT_ORDER_DELAY_MINUTES
    document_text: str


class ScheduledReply(DomainModel):
    after_outbound_sms: PositiveInt
    delay_minutes: NonNegativeInt
    text: str


class PcpBehaviour(DomainModel):
    card: PcpCard
    documents: tuple[ScheduledDocument, ...]
    outbound_failures: tuple[PositiveInt, ...] = ()


class PatientBehaviour(DomainModel):
    card: PartyCard
    replies: tuple[ScheduledReply, ...]
    outbound_failures: tuple[PositiveInt, ...] = ()


class ExpectedOutcome(DomainModel):
    end_status: CaseStatus
    escalation_reasons: tuple[EscalationReason, ...]


class ScenarioSpec(DomainModel):
    name: str
    description: str
    start: AwareDatetime
    sim_timing: SimTiming
    suppliers: dict[str, SupplierCard]
    pcp: PcpBehaviour
    patient: PatientBehaviour
    expected: ExpectedOutcome

    @model_validator(mode="before")
    @classmethod
    def _derive_supplier_confirmation_refs(cls, raw: Any) -> Any:
        if not isinstance(raw, dict) or not isinstance(raw.get("suppliers"), dict):
            return raw
        suppliers = {
            supplier_id: {"confirmation_ref": confirmation_for(supplier_id), **card}
            if isinstance(card, dict)
            else card
            for supplier_id, card in raw["suppliers"].items()
        }
        return {**raw, "suppliers": suppliers}


def load_scenario(path: Path) -> ScenarioSpec:
    return ScenarioSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Release[S]:
    index: int
    due_at: datetime
    source: S


class ReleaseSchedule[S]:
    def __init__(self, rules: Sequence[tuple[int, timedelta]]) -> None:
        self._rules = tuple(rules)
        self._armed: dict[int, Release[S]] = {}
        self._released: set[int] = set()

    def on_send(self, ordinal: int, sent_at: datetime, source: S) -> None:
        for index, (after, delay) in enumerate(self._rules):
            if after == ordinal:
                self._armed[index] = Release(index, sent_at + delay, source)

    def pending(self, now: datetime) -> tuple[Release[S], ...]:
        due = (release for release in self._unreleased() if release.due_at <= now)
        return tuple(sorted(due, key=lambda release: (release.due_at, release.index)))

    def mark_released(self, index: int) -> None:
        self._released.add(index)

    def next_due(self) -> datetime | None:
        return min((release.due_at for release in self._unreleased()), default=None)

    def _unreleased(self) -> list[Release[S]]:
        return [r for i, r in self._armed.items() if i not in self._released]


@dataclass(frozen=True)
class _LedgerEntry[R]:
    fingerprint: tuple[str, str]
    receipt: R


class SendLedger[R]:
    def __init__(self, provider: str, failing_ordinals: Iterable[int]) -> None:
        self._provider = provider
        self._failing = frozenset(failing_ordinals)
        self._entries: dict[str, _LedgerEntry[R]] = {}
        self._attempts = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def receipts(self) -> Mapping[str, R]:
        return {key: entry.receipt for key, entry in self._entries.items()}

    @property
    def fingerprints(self) -> list[tuple[str, str]]:
        return [entry.fingerprint for entry in self._entries.values()]

    def lookup(self, key: str, fingerprint: tuple[str, str]) -> R | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.fingerprint != fingerprint:
            raise self._failure(ProviderErrorKind.BAD_REQUEST)
        return entry.receipt

    def begin_send(self) -> None:
        self._attempts += 1
        if self._attempts in self._failing:
            raise self._failure(ProviderErrorKind.UPSTREAM_5XX)

    def add(self, key: str, fingerprint: tuple[str, str], receipt: R) -> None:
        self._entries[key] = _LedgerEntry(fingerprint, receipt)

    def _failure(self, kind: ProviderErrorKind) -> ProviderError:
        return report_provider_failure(ProviderFailure(self._provider, "send", kind))


class ChannelState[R, S]:
    def __init__(
        self,
        provider: str,
        failing_ordinals: Iterable[int],
        release_rules: Sequence[tuple[int, timedelta]],
    ) -> None:
        self.ledger: SendLedger[R] = SendLedger(provider, failing_ordinals)
        self.schedule: ReleaseSchedule[S] = ReleaseSchedule(release_rules)
        self._ordinal = 0

    def next_ordinal(self) -> int:
        self._ordinal += 1
        return self._ordinal


@dataclass(frozen=True)
class HeldReferral:
    case_ref: str
    confirmation: str


class SimWorld:
    def __init__(self, spec: ScenarioSpec) -> None:
        self.spec = spec
        self.asserted: dict[tuple[CallId, int], dict[SupplierField, Assertion]] = {}
        self.spoken: dict[CallId, list[str]] = {}
        self.referrals: dict[tuple[str, str], list[str]] = {}
        self.fax: ChannelState[FaxReceipt, str] = ChannelState(
            FAX_PROVIDER,
            spec.pcp.outbound_failures,
            [(d.after_outbound_fax, d.delay_minutes * MINUTE) for d in spec.pcp.documents],
        )
        self.sms: ChannelState[SmsReceipt, str] = ChannelState(
            SMS_PROVIDER,
            spec.patient.outbound_failures,
            [(r.after_outbound_sms, r.delay_minutes * MINUTE) for r in spec.patient.replies],
        )

    def party_card(self, counterparty_id: str) -> PartyCard | None:
        if counterparty_id == PCP_COUNTERPARTY_ID:
            return self.spec.pcp.card
        if counterparty_id == PATIENT_COUNTERPARTY_ID:
            return self.spec.patient.card
        return self.spec.suppliers.get(counterparty_id)

    def record_asserted(
        self, call_id: CallId, turn: int, asserted: dict[SupplierField, Assertion]
    ) -> None:
        self.asserted[(call_id, turn)] = asserted

    def record_spoken(self, call_id: CallId, text: str) -> None:
        self.spoken.setdefault(call_id, []).append(text)

    def record_referral(self, counterparty_id: str, case_ref: str, confirmation: str) -> None:
        self.referrals.setdefault((counterparty_id, case_ref), []).append(confirmation)

    def held_referral(self, counterparty_id: str, case_ref: str) -> HeldReferral | None:
        confirmations = self.referrals.get((counterparty_id, case_ref))
        return HeldReferral(case_ref, confirmations[0]) if confirmations else None
