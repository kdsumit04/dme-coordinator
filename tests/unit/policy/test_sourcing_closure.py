from datetime import datetime, timedelta

import pytest

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import (
    ActivityKind,
    AnswerValue,
    CallOutcome,
    CallPurpose,
    EscalationReason,
    SkipReason,
    SupplierContactStatus,
    SupplierField,
)
from dme.domain.state import CaseState
from dme.policy import reconciler
from dme.policy.sourcing import SourcingWorkstream
from tests.unit.policy.sourcing_support import (
    CANDIDATES,
    EARLIER,
    NOW,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    Floor,
    answers,
    reconcile,
    targets,
    tune_selection,
)

REST = (S2, S3, S4, S5, S6)
ZIP_FIELD = SupplierField.DELIVERS_TO_PATIENT_ZIP


def _select(floor: Floor, *verified_days: tuple[SupplierId, int]) -> None:
    for supplier, days in verified_days:
        floor.verified(supplier, days=days)
    standbys = tuple(s for s, _ in verified_days[1:])
    floor.add(
        ev.SupplierSelected(
            supplier_id=verified_days[0][0], rank_explanation="r", standby_ids=standbys
        ),
        EARLIER + timedelta(minutes=30),
    )


def _skips(commands: list[ev.Command]) -> list[ev.SupplierSkipped]:
    return [
        payload
        for command in commands
        if isinstance(command, ev.RecordDecision)
        for payload in command.payloads
        if isinstance(payload, ev.SupplierSkipped)
    ]


def test_after_selection_only_the_selected_and_standby_contacts_see_further_activity(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    _select(floor, (S1, 2), (S2, 3))
    floor.retrying(S3, EARLIER)
    floor.called(S4)
    floor.qualified(S5)
    floor.disqualified(S6)

    commands = reconcile(floor.state(), cfg)

    assert targets(commands, ActivityKind.PLACE_CALL) == [S1]
    assert targets(commands, ActivityKind.VERIFY_SUPPLIER) == []
    assert targets(commands, ActivityKind.EXTRACT_CALL) == [S4]
    assert _skips(commands) == [
        ev.SupplierSkipped(supplier_id=S3, reason=SkipReason.SOURCING_COMPLETE)
    ]


def test_a_contact_still_needing_clarification_after_selection_is_skipped_not_called(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    _select(floor, (S1, 2), (S2, 3))
    floor.needs_clarification(S3)

    commands = reconcile(floor.state(), cfg)

    assert S3 not in targets(commands, ActivityKind.PLACE_CALL)
    assert ev.SupplierSkipped(supplier_id=S3, reason=SkipReason.SOURCING_COMPLETE) in _skips(
        commands
    )


def _spend_the_only_verification_on_a_dispute(floor: Floor, supplier: SupplierId) -> None:
    floor.qualified(supplier)
    key = floor.request(ActivityKind.VERIFY_SUPPLIER, supplier, EARLIER + timedelta(minutes=3))
    floor.add(
        ev.SupplierVerificationDisputed(supplier_id=supplier, fields=(ZIP_FIELD,)),
        EARLIER + timedelta(minutes=4),
    )
    floor.complete(key, EARLIER + timedelta(minutes=4))
    floor.add(
        ev.SupplierSkipped(supplier_id=supplier, reason=SkipReason.DISPUTED),
        EARLIER + timedelta(minutes=5),
    )


def test_a_spent_verification_budget_selects_among_the_verified_without_waiting(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    floor.verified(S1)
    floor.qualified(S2)
    capped = tune_selection(cfg, max_verifications_per_case=1)

    (decision,) = reconcile(floor.state(), capped)

    assert isinstance(decision, ev.RecordDecision)
    assert decision.payloads[0] == ev.SupplierSelected(
        supplier_id=S1, rank_explanation="only verified supplier", standby_ids=()
    )


def test_a_spent_verification_budget_with_no_verified_supplier_keeps_calling_untried_ones(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    _spend_the_only_verification_on_a_dispute(floor, S1)
    floor.qualified(S2)
    floor.qualified(S3)
    capped = tune_selection(cfg, max_verifications_per_case=1)

    commands = reconcile(floor.state(), capped)

    assert targets(commands, ActivityKind.PLACE_CALL) == [S4, S5, S6]


def test_a_spent_verification_budget_with_nobody_left_to_try_escalates(cfg: PolicyConfig) -> None:
    floor = Floor()
    _spend_the_only_verification_on_a_dispute(floor, S1)
    floor.qualified(S2)
    for supplier in (S3, S4, S5, S6):
        floor.disqualified(supplier)
    capped = tune_selection(cfg, max_verifications_per_case=1)

    (decision,) = reconcile(floor.state(), capped)

    assert isinstance(decision, ev.RecordDecision)
    (raised,) = decision.payloads
    assert isinstance(raised, ev.EscalationRaised)
    assert raised.reason is EscalationReason.NO_QUALIFIED_SUPPLIER


def _hang_up_partial(floor: Floor, command: ev.StartActivity, at_offset: int) -> None:
    purpose = CallPurpose(str(command.input["purpose"]))
    attempt_no = int(str(command.input["attempt_no"]))
    at = NOW + timedelta(minutes=at_offset)
    key = floor.dial(S1, at, purpose, attempt_no)
    floor.hang_up(
        key,
        S1,
        at + timedelta(minutes=1),
        purpose,
        attempt_no,
        CallOutcome.CONNECTED_PARTIAL,
        retry_at=EARLIER,
    )


def _apply(floor: Floor, commands: list[ev.Command], offset: int) -> None:
    for command in commands:
        if isinstance(command, ev.RecordDecision):
            for payload in command.payloads:
                floor.add(payload, NOW + timedelta(minutes=offset))
        elif isinstance(command, ev.StartActivity) and command.kind is ActivityKind.PLACE_CALL:
            _hang_up_partial(floor, command, offset)
        elif isinstance(command, ev.StartActivity) and command.kind is ActivityKind.EXTRACT_CALL:
            floor.extract(
                S1,
                NOW + timedelta(minutes=offset),
                floor.extracted(S1, answers(delivers_to_patient_zip=AnswerValue.UNKNOWN)),
                ev.SupplierNeedsClarification(supplier_id=S1, fields=(ZIP_FIELD,)),
            )


def test_a_supplier_whose_calls_always_end_partial_is_called_a_bounded_number_of_times(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    for supplier in REST:
        floor.disqualified(supplier)
    dials: list[CallPurpose] = []
    for offset in range(1, 40, 4):
        commands = SourcingWorkstream(CANDIDATES[:1]).reconcile(
            floor.state(), NOW + timedelta(minutes=offset), cfg
        )
        dials += [
            CallPurpose(str(c.input["purpose"]))
            for c in commands
            if isinstance(c, ev.StartActivity) and c.kind is ActivityKind.PLACE_CALL
        ]
        _apply(floor, commands, offset)

    state: CaseState = floor.state()
    assert (
        dials
        == [CallPurpose.QUALIFY] + [CallPurpose.CLARIFY] * cfg.sourcing.max_clarification_calls
    )
    assert state.suppliers[S1].status is SupplierContactStatus.SKIPPED


def test_the_reconciler_requires_explicit_workstreams() -> None:
    assert not hasattr(reconciler, "DEFAULT_WORKSTREAMS")
    with pytest.raises(TypeError):
        reconciler.WorkstreamReconciler()  # type: ignore[call-arg]


CALLBACK_AT = NOW + timedelta(hours=3)
NEXT_BUSINESS_OPEN = NOW + timedelta(days=1)


def _partial_then_extracted(floor: Floor, follow_up_at: datetime) -> None:
    key = floor.dial(S1, EARLIER)
    floor.hang_up(
        key,
        S1,
        EARLIER + timedelta(minutes=1),
        outcome=CallOutcome.CONNECTED_PARTIAL,
        retry_at=follow_up_at,
    )
    floor.extract(
        S1,
        EARLIER + timedelta(minutes=2),
        floor.extracted(S1, answers(delivers_to_patient_zip=AnswerValue.UNKNOWN)),
        ev.SupplierNeedsClarification(supplier_id=S1, fields=(ZIP_FIELD,)),
    )


@pytest.mark.parametrize("follow_up_at", [CALLBACK_AT, NEXT_BUSINESS_OPEN])
def test_the_follow_up_after_a_partial_call_waits_for_its_d15_time_and_wakes_then(
    cfg: PolicyConfig, follow_up_at: datetime
) -> None:
    floor = Floor()
    for supplier in REST:
        floor.disqualified(supplier)
    _partial_then_extracted(floor, follow_up_at)
    workstream = SourcingWorkstream(CANDIDATES)

    before = workstream.reconcile(floor.state(), follow_up_at - timedelta(minutes=1), cfg)
    at_time = workstream.reconcile(floor.state(), follow_up_at, cfg)

    assert targets(before, ActivityKind.PLACE_CALL) == []
    assert targets(at_time, ActivityKind.PLACE_CALL) == [S1]
    assert [w.at for w in workstream.pending_wakes(floor.state(), cfg)] == [follow_up_at]
