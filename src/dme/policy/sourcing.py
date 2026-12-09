from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from pydantic import JsonValue

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CallId, SupplierId
from dme.domain.models import (
    TERMINAL_ACTIVITY_STATUSES,
    ActivityKind,
    ActivityStatus,
    ActivitySubject,
    Answer,
    AnswerValue,
    CallPurpose,
    EscalationReason,
    EscalationStatus,
    SkipReason,
    SupplierContactStatus,
    SupplierField,
    Workstream,
)
from dme.domain.state import CaseState, SupplierContactState, next_activity_key
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.evidence import HARD_FIELD_ORDER, value_of
from dme.policy.geo import SupplierCandidate
from dme.policy.selection import NEXT_STANDBY_EXPLANATION, RankedSupplier, rank
from dme.policy.wake import Wake

_S = SupplierContactStatus

PENDING = frozenset(
    {_S.UNTRIED, _S.CALLING, _S.RETRY_SCHEDULED, _S.NEEDS_CLARIFICATION, _S.QUALIFIED, _S.DISPUTED}
)
SELECTION_MADE = frozenset(
    {_S.SELECTED, _S.COMMIT_CALLING, _S.COMMIT_RETRY, _S.COMMITTED, _S.COMMIT_FAILED, _S.DEFAULTED}
)
LEFTOVER = frozenset({_S.UNTRIED, _S.RETRY_SCHEDULED, _S.NEEDS_CLARIFICATION, _S.DISPUTED})
STANDBY_VIABLE = frozenset(
    {_S.VERIFIED, _S.CALLING, _S.RETRY_SCHEDULED, _S.QUALIFIED, _S.NEEDS_CLARIFICATION, _S.DISPUTED}
)
CALL_WINDOW_SUBJECT = "place_call:window"
REFUSAL_REASON = "{field} answered NO"
_USED = frozenset({ActivityStatus.REQUESTED, ActivityStatus.COMPLETED})
_COMPLETED = frozenset({ActivityStatus.COMPLETED})


def call_id_for(key: ActivityKey) -> CallId:
    _, _, target, sequence = key.rsplit(":", 3)
    return CallId(f"call-{target}-{sequence}")


type Classification = ev.SupplierQualified | ev.SupplierDisqualified | ev.SupplierNeedsClarification


# D13 step 1
def classify(supplier_id: SupplierId, answers: Mapping[SupplierField, Answer]) -> Classification:
    refused = next((f for f in HARD_FIELD_ORDER if value_of(answers, f) is AnswerValue.NO), None)
    if refused is not None:
        answer = answers[refused]
        return ev.SupplierDisqualified(
            supplier_id=supplier_id,
            reason=answer.detail or REFUSAL_REASON.format(field=refused.value),
            quote=answer.evidence_quote or "",
        )
    unknown = tuple(f for f in HARD_FIELD_ORDER if value_of(answers, f) is not AnswerValue.YES)
    if unknown:
        return ev.SupplierNeedsClarification(supplier_id=supplier_id, fields=unknown)
    return ev.SupplierQualified(supplier_id=supplier_id)


@dataclass(frozen=True)
class View:
    state: CaseState
    now: datetime
    cfg: PolicyConfig
    candidates: tuple[SupplierCandidate, ...]

    def contact(self, supplier_id: SupplierId) -> SupplierContactState:
        return self.state.suppliers.get(supplier_id, SupplierContactState())

    def status(self, supplier_id: SupplierId) -> SupplierContactStatus:
        return self.contact(supplier_id).status

    def having(self, *statuses: SupplierContactStatus) -> list[SupplierCandidate]:
        return [c for c in self.candidates if self.status(c.supplier_id) in statuses]

    def selection_made(self) -> bool:
        return bool(self.having(*SELECTION_MADE))

    def calls_in_flight(self) -> int:
        targets = {c.supplier_id for c in self.candidates}
        return sum(
            1
            for record in self.state.activities.values()
            if record.kind is ActivityKind.PLACE_CALL
            and record.status is ActivityStatus.REQUESTED
            and record.target_id in targets
        )

    def free_call_slots(self) -> int:
        return max(self.cfg.sourcing.max_concurrent_calls - self.calls_in_flight(), 0)

    def calls_allowed(self) -> bool:
        return BusinessCalendar.from_policy(self.cfg).is_open(self.now, CounterpartyKind.SUPPLIER)

    def call_room(self) -> int:
        return self.free_call_slots() if self.calls_allowed() else 0

    def verification_possible(self) -> bool:
        used = sum(1 for _ in _activities(self.state, ActivityKind.VERIFY_SUPPLIER, None, _USED))
        return used < self.cfg.selection.max_verifications_per_case


def _activities(
    state: CaseState,
    kind: ActivityKind,
    target_id: str | None,
    statuses: frozenset[ActivityStatus],
) -> Iterable[tuple[ActivityKey, Mapping[str, JsonValue]]]:
    return (
        (key, record.input)
        for key, record in state.activities.items()
        if record.kind is kind
        and record.status in statuses
        and (target_id is None or record.target_id == target_id)
    )


def _place_call_in_flight(state: CaseState, supplier_id: SupplierId) -> bool:
    requested = frozenset({ActivityStatus.REQUESTED})
    return any(_activities(state, ActivityKind.PLACE_CALL, supplier_id, requested))


def _last_completed_call_id(state: CaseState, supplier_id: SupplierId) -> CallId | None:
    completed = list(_activities(state, ActivityKind.PLACE_CALL, supplier_id, _COMPLETED))
    return call_id_for(completed[-1][0]) if completed else None


def _last_call_input(state: CaseState, supplier_id: SupplierId) -> Mapping[str, JsonValue]:
    terminal = TERMINAL_ACTIVITY_STATUSES | {ActivityStatus.REQUESTED}
    calls = list(_activities(state, ActivityKind.PLACE_CALL, supplier_id, frozenset(terminal)))
    return calls[-1][1] if calls else {}


def _start(
    state: CaseState, kind: ActivityKind, target: SupplierId, activity_input: dict[str, JsonValue]
) -> ev.StartActivity:
    subject = ActivitySubject(kind=kind, target_id=target)
    return ev.StartActivity(
        workstream=Workstream.SOURCING,
        key=next_activity_key(state, subject),
        kind=kind,
        target_id=target,
        input=activity_input,
    )


@dataclass(frozen=True)
class CallSpec:
    supplier_id: SupplierId
    phone: str
    purpose: CallPurpose
    fields: Sequence[SupplierField] = ()


def _place_call(state: CaseState, spec: CallSpec) -> ev.StartActivity:
    contact = state.suppliers.get(spec.supplier_id, SupplierContactState())
    commit = spec.purpose is CallPurpose.COMMIT
    business_attempts = contact.commit_attempts if commit else contact.qualify_attempts
    return _start(
        state,
        ActivityKind.PLACE_CALL,
        spec.supplier_id,
        {
            "purpose": spec.purpose.value,
            "attempt_no": business_attempts + 1,
            "fields": [field.value for field in spec.fields],
            "phone": spec.phone,
        },
    )


def _decision(*payloads: ev.EventPayload) -> ev.RecordDecision:
    return ev.RecordDecision(workstream=Workstream.SOURCING, payloads=payloads)


def _skip(supplier_id: SupplierId, reason: SkipReason) -> ev.RecordDecision:
    return _decision(ev.SupplierSkipped(supplier_id=supplier_id, reason=reason))


def _is_place_call(command: ev.Command) -> bool:
    return isinstance(command, ev.StartActivity) and command.kind is ActivityKind.PLACE_CALL


def _unknown_fields(contact: SupplierContactState) -> tuple[SupplierField, ...]:
    return tuple(
        f for f in HARD_FIELD_ORDER if value_of(contact.last_answers, f) is not AnswerValue.YES
    )


def _follow_up_call(view: View, candidate: SupplierCandidate) -> list[ev.Command]:
    state, supplier_id = view.state, candidate.supplier_id
    contact = view.contact(supplier_id)
    if contact.retry_not_before is not None and contact.retry_not_before > view.now:
        return []
    last = _last_call_input(state, supplier_id)
    purpose = (
        CallPurpose.COMMIT
        if contact.status is _S.COMMIT_RETRY
        else CallPurpose(str(last.get("purpose", CallPurpose.QUALIFY.value)))
    )
    raw_fields = last.get("fields")
    fields = (
        tuple(SupplierField(str(f)) for f in raw_fields) if isinstance(raw_fields, list) else ()
    )
    return [_place_call(state, CallSpec(supplier_id, candidate.phone, purpose, fields))]


def _extract(view: View, candidate: SupplierCandidate) -> list[ev.Command]:
    supplier_id = candidate.supplier_id
    call_id = _last_completed_call_id(view.state, supplier_id)
    if _place_call_in_flight(view.state, supplier_id) or call_id is None:
        return []
    return [_start(view.state, ActivityKind.EXTRACT_CALL, supplier_id, {"call_id": call_id})]


def _verify(view: View, candidate: SupplierCandidate) -> list[ev.Command]:
    supplier_id = candidate.supplier_id
    call_id = _last_completed_call_id(view.state, supplier_id)
    if not view.verification_possible() or call_id is None:
        return []
    return [_start(view.state, ActivityKind.VERIFY_SUPPLIER, supplier_id, {"call_id": call_id})]


def _clarify_unknown(view: View, candidate: SupplierCandidate) -> list[ev.Command]:
    supplier_id = candidate.supplier_id
    contact = view.contact(supplier_id)
    if contact.clarification_calls >= view.cfg.sourcing.max_clarification_calls:
        return [_skip(supplier_id, SkipReason.CLARIFICATIONS_EXHAUSTED)]
    if contact.retry_not_before is not None and contact.retry_not_before > view.now:
        return []
    spec = CallSpec(supplier_id, candidate.phone, CallPurpose.CLARIFY, _unknown_fields(contact))
    return [_place_call(view.state, spec)]


def _completed_verifications(view: View, supplier_id: SupplierId) -> int:
    done = _activities(view.state, ActivityKind.VERIFY_SUPPLIER, supplier_id, _COMPLETED)
    return sum(1 for _ in done)


def _resolve_dispute(view: View, candidate: SupplierCandidate) -> list[ev.Command]:
    supplier_id = candidate.supplier_id
    rounds = _completed_verifications(view, supplier_id)
    if rounds > view.cfg.sourcing.max_clarification_calls:
        return [_skip(supplier_id, SkipReason.DISPUTED)]
    disputed = view.contact(supplier_id).disputed_fields
    spec = CallSpec(supplier_id, candidate.phone, CallPurpose.CLARIFY, disputed)
    return [_place_call(view.state, spec)]


def _commit(view: View, candidate: SupplierCandidate) -> list[ev.Command]:
    spec = CallSpec(candidate.supplier_id, candidate.phone, CallPurpose.COMMIT)
    return [_place_call(view.state, spec)]


HANDLERS: dict[SupplierContactStatus, Callable[[View, SupplierCandidate], list[ev.Command]]] = {
    _S.CALLING: _extract,
    _S.COMMIT_CALLING: _extract,
    _S.RETRY_SCHEDULED: _follow_up_call,
    _S.COMMIT_RETRY: _follow_up_call,
    _S.NEEDS_CLARIFICATION: _clarify_unknown,
    _S.QUALIFIED: _verify,
    _S.DISPUTED: _resolve_dispute,
    _S.SELECTED: _commit,
}


def _outreach_closed(view: View, supplier_id: SupplierId) -> bool:
    sourcing = view.state.sourcing
    kept = {sourcing.selected_supplier_id, *sourcing.standby_ids}
    return view.selection_made() and supplier_id not in kept


def _close_outreach(supplier_id: SupplierId, status: SupplierContactStatus) -> list[ev.Command]:
    if status in LEFTOVER:
        return [_skip(supplier_id, SkipReason.SOURCING_COMPLETE)]
    return []


def _contact_commands(view: View) -> list[ev.Command]:
    commands: list[ev.Command] = []
    for candidate in view.candidates:
        supplier_id = candidate.supplier_id
        status = view.status(supplier_id)
        if _outreach_closed(view, supplier_id) and status is not _S.CALLING:
            commands.extend(_close_outreach(supplier_id, status))
            continue
        handler = HANDLERS.get(status)
        commands.extend(handler(view, candidate) if handler else [])
    return commands


def _within_capacity(view: View, commands: list[ev.Command]) -> list[ev.Command]:
    room = view.call_room()
    kept: list[ev.Command] = []
    for command in commands:
        if _is_place_call(command):
            if room == 0:
                continue
            room -= 1
        kept.append(command)
    return kept


def _wave(view: View, engaged: list[ev.Command]) -> list[ev.Command]:
    blocked = view.having(_S.CALLING) or any(_is_place_call(c) for c in engaged)
    counted = (_S.QUALIFIED, _S.VERIFIED) if view.verification_possible() else (_S.VERIFIED,)
    reached = len(view.having(*counted)) >= view.cfg.sourcing.target_qualified
    if blocked or reached:
        return []
    size = min(view.cfg.sourcing.wave_size, view.call_room())
    return [
        _place_call(view.state, CallSpec(c.supplier_id, c.phone, CallPurpose.QUALIFY))
        for c in view.having(_S.UNTRIED)[:size]
    ]


def _pending(view: View) -> bool:
    waiting = view.having(*PENDING - {_S.QUALIFIED})
    unverified = view.having(_S.QUALIFIED)
    return bool(waiting) or (bool(unverified) and view.verification_possible())


def _selection(view: View) -> list[ev.Command]:
    verified = view.having(_S.VERIFIED)
    target = view.cfg.sourcing.target_qualified
    waiting = len(verified) < target and _pending(view) and view.verification_possible()
    if not verified or waiting:
        return []
    chosen = rank(
        [
            RankedSupplier(
                c.supplier_id, view.contact(c.supplier_id).last_answers, c.distance_miles
            )
            for c in verified
        ]
    )
    skips = [
        ev.SupplierSkipped(supplier_id=c.supplier_id, reason=SkipReason.SOURCING_COMPLETE)
        for c in view.having(*LEFTOVER)
    ]
    return [_decision(chosen, *skips)]


def _escalation_open(state: CaseState, reason: EscalationReason) -> bool:
    return any(
        e.reason is reason and e.status is EscalationStatus.OPEN for e in state.escalations.values()
    )


def _escalate_once(view: View, reason: EscalationReason) -> list[ev.Command]:
    if _escalation_open(view.state, reason):
        return []
    context = EscalationContext(view.state, view.now, view.cfg)
    return [_decision(build_escalation(reason, context))]


def _no_supplier_escalation(view: View) -> list[ev.Command]:
    return _escalate_once(view, EscalationReason.NO_QUALIFIED_SUPPLIER)


def _exhausted(view: View) -> list[ev.Command]:
    if view.having(_S.VERIFIED) or _pending(view):
        return []
    return _no_supplier_escalation(view)


def _next_viable_standby(state: CaseState) -> SupplierId | None:
    return next(
        (
            sid
            for sid in state.sourcing.standby_ids
            if state.suppliers.get(sid, SupplierContactState()).status in STANDBY_VIABLE
        ),
        None,
    )


def _is_stale(contact: SupplierContactState, now: datetime, cfg: PolicyConfig) -> bool:
    limit = timedelta(hours=cfg.sourcing.requalify_if_older_than_hours)
    return contact.verified_at is None or now - contact.verified_at > limit


def _recorded_phone(state: CaseState, supplier_id: SupplierId) -> str:
    return str(_last_call_input(state, supplier_id).get("phone", ""))


# D13 step 5
def commit_next_standby(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    standby = _next_viable_standby(state)
    if standby is None or state.suppliers[standby].status is not _S.VERIFIED:
        return []
    if _is_stale(state.suppliers[standby], now, cfg):
        if not BusinessCalendar.from_policy(cfg).is_open(now, CounterpartyKind.SUPPLIER):
            return []
        spec = CallSpec(standby, _recorded_phone(state, standby), CallPurpose.REQUALIFY)
        return [_place_call(state, spec)]
    later = state.sourcing.standby_ids[state.sourcing.standby_ids.index(standby) + 1 :]
    return [
        _decision(
            ev.SupplierSelected(
                supplier_id=standby, rank_explanation=NEXT_STANDBY_EXPLANATION, standby_ids=later
            )
        )
    ]


# D13: an unconfirmed referral may exist, so a second one must not be placed without a human
def _replacement(view: View) -> list[ev.Command]:
    failed = view.state.sourcing.selected_supplier_id
    if failed is None or view.status(failed) is not _S.COMMIT_FAILED:
        return []
    if view.contact(failed).referral_possibly_placed:
        return _escalate_once(view, EscalationReason.SUPPLIER_DEFAULTED_REPEATEDLY)
    if _next_viable_standby(view.state) is None:
        return _no_supplier_escalation(view)
    return commit_next_standby(view.state, view.now, view.cfg)


def reconcile_sourcing(view: View) -> list[ev.Command]:
    if view.selection_made():
        engaged = _within_capacity(view, _contact_commands(view))
        return [*engaged, *_replacement(view)]
    selection = _selection(view)
    if selection:
        return selection
    engaged = _within_capacity(view, _contact_commands(view))
    return [*engaged, *_wave(view, engaged), *_exhausted(view)]


class SourcingWorkstream:
    def __init__(self, candidates: Sequence[SupplierCandidate]) -> None:
        self._candidates = tuple(candidates)

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        return reconcile_sourcing(View(state, now, cfg, self._candidates))

    def pending_wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]:
        retrying = (_S.RETRY_SCHEDULED, _S.COMMIT_RETRY, _S.NEEDS_CLARIFICATION)
        return [
            Wake(contact.retry_not_before, f"{ActivityKind.PLACE_CALL.value}:{supplier_id}")
            for supplier_id, contact in state.suppliers.items()
            if contact.status in retrying and contact.retry_not_before is not None
        ]

    def pending_wakes_after(self, state: CaseState, cfg: PolicyConfig, now: datetime) -> list[Wake]:
        calendar = BusinessCalendar.from_policy(cfg)
        if calendar.is_open(now, CounterpartyKind.SUPPLIER):
            return []
        opens_at = calendar.next_open(now, CounterpartyKind.SUPPLIER)
        at_opening = reconcile_sourcing(View(state, opens_at, cfg, self._candidates))
        dials = any(_is_place_call(command) for command in at_opening)
        return [Wake(opens_at, CALL_WINDOW_SUBJECT)] if dials else []
