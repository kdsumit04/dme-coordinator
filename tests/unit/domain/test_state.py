from datetime import datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CallId, EscalationId, SupplierId
from dme.domain.models import (
    ActivityKind,
    ActivitySubject,
    CallOutcome,
    CallPurpose,
    CaseStatus,
    DomainModel,
    EscalationReason,
    FulfillmentStatus,
    Intent,
    LlmProvenance,
    Milestone,
    OrderStatus,
    PatientStatus,
    ResolutionAction,
    Severity,
    SupplierContactStatus,
    SupplierField,
    Workstream,
)
from dme.domain.state import (
    InconsistentEvent,
    _on,
    apply,
    derive_case_status,
    fold,
    in_flight,
    next_activity_key,
)
from dme.domain.transitions import IllegalTransition
from tests.unit.domain import full_gauntlet_trace as trace
from tests.unit.domain.event_samples import LATER, sample_payloads

NOW = trace.ct(12, 14, 12)
BEFORE = NOW - timedelta(hours=1)
AFTER = NOW + timedelta(hours=1)
FULL_TRACE = trace.full_gauntlet_events()
CALL_SUBJECT = ActivitySubject(kind=ActivityKind.PLACE_CALL, target_id=trace.NORTHSIDE)


def _opened() -> trace.Trace:
    story = trace.Trace()
    story.decide(trace.ct(12, 14, 9), trace.opened_payload())
    return story


def _raise_order_stalled(story: trace.Trace, escalation_id: str = "esc-1") -> None:
    story.decide(
        trace.ct(12, 14, 10),
        ev.OrderRequested(follow_up_due=()),
        ev.EscalationRaised(
            escalation_id=EscalationId(escalation_id),
            reason=EscalationReason.ORDER_STALLED,
            severity=Severity.HIGH,
            blocked_workstreams=(Workstream.ORDER,),
            summary="stalled",
            cited_event_ids=(),
            allowed_actions=(ResolutionAction.RESUME_FOLLOW_UP,),
            due_by=AFTER,
        ),
    )


def _resolve(story: trace.Trace, action: ResolutionAction) -> None:
    story.decide(
        trace.ct(12, 14, 11),
        ev.EscalationResolved(
            escalation_id=EscalationId("esc-1"),
            action=action,
            data={},
            note="",
            actor=trace.ENGINE,
        ),
    )


def test_every_event_type_has_a_state_handler() -> None:
    handled = {cls.__name__ for cls in _on.registry if cls is not object}

    assert handled == {member.__name__ for member in ev.payload_types()}
    assert len(sample_payloads()) == len(handled)


@given(prefix_length=st.integers(min_value=1, max_value=len(FULL_TRACE)))
def test_fold_is_deterministic_and_extends_incrementally(prefix_length: int) -> None:
    prefix = FULL_TRACE[:prefix_length]
    snapshot = repr(prefix)

    first = fold(prefix)
    second = fold(prefix)

    assert first == second
    assert repr(prefix) == snapshot
    if prefix_length > 1:
        assert fold(prefix[:-1]) is not first
        assert apply(fold(prefix[:-1]), prefix[-1]) == first


def test_apply_does_not_mutate_the_previous_state() -> None:
    before = fold(FULL_TRACE[:20])
    snapshot = repr(before)

    fold(FULL_TRACE)
    apply(before, FULL_TRACE[20])

    assert repr(before) == snapshot


def test_fold_requires_case_opened_first() -> None:
    with pytest.raises(InconsistentEvent, match="CaseOpened"):
        fold(FULL_TRACE[1:])
    with pytest.raises(InconsistentEvent, match="empty"):
        fold([])


def test_apply_rejects_a_gap_in_seq() -> None:
    state = fold(FULL_TRACE[:3])

    with pytest.raises(InconsistentEvent, match="does not follow"):
        apply(state, FULL_TRACE[4])


def test_first_reference_creates_an_untried_contact_before_moving_it() -> None:
    story = _opened()
    story.request(ActivityKind.PLACE_CALL, "new-supplier", NOW, purpose="QUALIFY")

    state = fold(story.events)

    assert state.suppliers[SupplierId("new-supplier")].status is SupplierContactStatus.CALLING


def test_next_activity_key_is_stable_while_in_flight_and_increments_when_terminal() -> None:
    story = _opened()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="QUALIFY")
    assert next_activity_key(fold(story.events), CALL_SUBJECT) == key
    assert in_flight(fold(story.events)) == (key,)

    story.complete(
        key, NOW, [trace.retry_call("c1", CallOutcome.NO_ANSWER, trace.NORTHSIDE, AFTER)]
    )
    after_completed = next_activity_key(fold(story.events), CALL_SUBJECT)

    assert after_completed == f"{trace.CASE_ID}:place_call:{trace.NORTHSIDE}:1"
    assert in_flight(fold(story.events)) == ()


@pytest.mark.parametrize("terminal", ["failed", "abandoned"])
def test_failed_and_abandoned_activities_also_advance_n(terminal: str) -> None:
    story = _opened()
    key = story.request(ActivityKind.SEND_SMS, "patient", NOW)
    payload: ev.EventPayload = (
        ev.ActivityFailed(activity_key=key, error_kind="PROVIDER", retryable=True)
        if terminal == "failed"
        else ev.ActivityAbandoned(activity_key=key, reason="process_restart")
    )
    story.decide(NOW, payload)

    state = fold(story.events)

    assert next_activity_key(
        state, ActivitySubject(kind=ActivityKind.SEND_SMS, target_id="patient")
    ).endswith(":send_sms:patient:1")


def test_abandoned_qualify_call_schedules_retry_without_counting_an_attempt() -> None:
    story = _opened()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="QUALIFY")
    story.decide(NOW, ev.ActivityAbandoned(activity_key=key, reason="process_restart"))

    contact = fold(story.events).suppliers[trace.NORTHSIDE]

    assert contact.status is SupplierContactStatus.RETRY_SCHEDULED
    assert contact.qualify_attempts == 0


def test_abandoned_commit_call_moves_to_commit_retry() -> None:
    story = _selected_northside()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="COMMIT")
    story.decide(NOW, ev.ActivityAbandoned(activity_key=key, reason="process_restart"))

    contact = fold(story.events).suppliers[trace.NORTHSIDE]

    assert contact.status is SupplierContactStatus.COMMIT_RETRY
    assert contact.commit_attempts == 0


def _selected_northside() -> trace.Trace:
    story = _opened()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="QUALIFY")
    story.complete(
        key,
        NOW,
        [
            trace.call("c1", CallPurpose.QUALIFY, trace.NORTHSIDE, 1),
            ev.SupplierQualified(supplier_id=trace.NORTHSIDE),
            ev.SupplierVerified(supplier_id=trace.NORTHSIDE),
            ev.SupplierSelected(supplier_id=trace.NORTHSIDE, rank_explanation="r", standby_ids=()),
        ],
    )
    return story


def test_selection_keeps_standbys_verified() -> None:
    selected = _first_seq(ev.SupplierSelected)

    state = fold(FULL_TRACE[:selected])

    assert state.sourcing.selected_supplier_id == trace.NORTHSIDE
    assert state.sourcing.standby_ids == (trace.BELMONT,)
    assert state.suppliers[trace.NORTHSIDE].status is SupplierContactStatus.SELECTED
    assert state.suppliers[trace.BELMONT].status is SupplierContactStatus.VERIFIED


def _first_seq(payload_type: type[DomainModel]) -> int:
    return next(e.seq for e in FULL_TRACE if isinstance(e.payload, payload_type))


def test_second_resolution_of_the_same_escalation_is_illegal() -> None:
    story = _opened()
    _raise_order_stalled(story)
    _resolve(story, ResolutionAction.RESUME_FOLLOW_UP)
    story.decide(AFTER, _resolution_again())

    with pytest.raises(IllegalTransition, match="EscalationStatus transition RESOLVED -> RESOLVED"):
        fold(story.events)


def _resolution_again() -> ev.EscalationResolved:
    return ev.EscalationResolved(
        escalation_id=EscalationId("esc-1"),
        action=ResolutionAction.CLOSE_CASE,
        data={},
        note="",
        actor=trace.ENGINE,
    )


def test_stalled_order_resumes_to_awaiting_on_resume_follow_up() -> None:
    story = _opened()
    _raise_order_stalled(story)
    assert fold(story.events).order.status is OrderStatus.STALLED

    _resolve(story, ResolutionAction.RESUME_FOLLOW_UP)

    assert fold(story.events).order.status is OrderStatus.AWAITING
    resolved = fold(story.events).escalations[EscalationId("esc-1")]
    assert resolved.resolution_action is ResolutionAction.RESUME_FOLLOW_UP


def test_resolving_an_unknown_escalation_is_inconsistent() -> None:
    story = _opened()
    _resolve(story, ResolutionAction.CLOSE_CASE)

    with pytest.raises(InconsistentEvent, match="unknown escalation"):
        fold(story.events)


def test_activity_cannot_be_requested_twice() -> None:
    story = _opened()
    key = story.request(ActivityKind.SEND_SMS, "patient", NOW)
    story.emit(
        ev.ActivityRequested(
            activity_key=key, kind=ActivityKind.SEND_SMS, target_id="patient", input={}
        ),
        NOW,
    )

    with pytest.raises(InconsistentEvent, match="already requested"):
        fold(story.events)


def test_reschedule_reply_returns_fulfillment_to_handoff_confirmed() -> None:
    story = trace.Trace()
    story.events = FULL_TRACE[: _first_seq(ev.DeliveryWindowProposed)]
    story.emit(
        ev.PatientMessageSent(
            milestone=Milestone.WINDOW_PROPOSED,
            slots_hash="h",
            text="t",
            template_fallback=False,
        ),
        LATER,
    )
    story.emit(
        ev.PatientReplyClassified(
            intents=(Intent.RESCHEDULE,), confidence=0.75, keyword_override=False
        ),
        LATER,
    )

    rescheduled = fold(story.events)

    assert rescheduled.fulfillment.status is FulfillmentStatus.HANDOFF_CONFIRMED
    assert rescheduled.fulfillment.proposed_window is None
    assert rescheduled.patient.status is PatientStatus.IDLE


def test_production_spend_excludes_sim_counterparty_role() -> None:
    story = _opened()
    story.emit(ev.CaseSuspended(), NOW, llm=trace.CALLER)
    story.emit(ev.PatientReplyReceived(text="x"), NOW, llm=trace.SIMULATED)
    story.emit(ev.PatientReplyReceived(text="y"), NOW, llm=trace.EXTRACTOR)

    assert fold(story.events).production_llm_cost_usd == 0.75


@pytest.mark.parametrize(
    ("completed", "closed", "escalated", "in_flight_activity", "wake", "expected"),
    [
        (True, True, True, True, BEFORE, CaseStatus.COMPLETED),
        (False, True, True, True, BEFORE, CaseStatus.CLOSED),
        (False, False, True, True, BEFORE, CaseStatus.ESCALATED),
        (False, False, False, True, None, CaseStatus.ACTIVE),
        (False, False, False, False, BEFORE, CaseStatus.ACTIVE),
        (False, False, False, False, NOW, CaseStatus.ACTIVE),
        (False, False, False, False, AFTER, CaseStatus.WAITING),
        (False, False, False, False, None, CaseStatus.WAITING),
    ],
)
def test_case_status_precedence(
    completed: bool,
    closed: bool,
    escalated: bool,
    in_flight_activity: bool,
    wake: datetime | None,
    expected: CaseStatus,
) -> None:
    story = trace.Trace()
    story.events = list(FULL_TRACE) if completed else [_opened().events[0]]
    if escalated:
        story.decide(NOW, _guardrail_escalation())
    if in_flight_activity:
        story.request(ActivityKind.SEND_SMS, "late-sms-target", NOW)
    if closed:
        story.decide(NOW, ev.CaseClosed(action=ResolutionAction.CLOSE_CASE))

    assert derive_case_status(fold(story.events), NOW, wake) is expected


def _guardrail_escalation() -> ev.EscalationRaised:
    return ev.EscalationRaised(
        escalation_id=EscalationId("esc-guardrail"),
        reason=EscalationReason.GUARDRAIL_VIOLATION,
        severity=Severity.URGENT,
        blocked_workstreams=(Workstream.PATIENT,),
        summary="phi",
        cited_event_ids=(),
        allowed_actions=(ResolutionAction.ACKNOWLEDGE_AND_RESUME,),
        due_by=AFTER,
    )


@pytest.mark.parametrize(
    ("purpose", "expected_status"),
    [
        ("QUALIFY", SupplierContactStatus.RETRY_SCHEDULED),
        ("COMMIT", SupplierContactStatus.COMMIT_RETRY),
    ],
)
def test_failed_place_call_maps_like_abandoned_without_counting_an_attempt(
    purpose: str, expected_status: SupplierContactStatus
) -> None:
    story = _selected_northside() if purpose == "COMMIT" else _opened()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose=purpose)
    story.decide(NOW, ev.ActivityFailed(activity_key=key, error_kind="PROVIDER", retryable=True))

    contact = fold(story.events).suppliers[trace.NORTHSIDE]

    assert contact.status is expected_status
    assert contact.commit_attempts == 0
    assert contact.qualify_attempts == (1 if purpose == "COMMIT" else 0)


def test_default_while_fulfillment_is_blocked_leaves_fulfillment_unchanged() -> None:
    story = _selected_northside()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="COMMIT")
    story.complete(
        key,
        NOW,
        [
            ev.SupplierCommitted(
                supplier_id=trace.NORTHSIDE,
                confirmation_ref="R",
                promise=trace.SupplierPromise(text="t", within_business_days=1),
                required_docs=(),
                fax_number="f",
            )
        ],
    )
    story.decide(NOW, ev.SupplierDefaulted(supplier_id=trace.NORTHSIDE, reason="r"))
    state = fold(story.events)

    assert state.suppliers[trace.NORTHSIDE].status is SupplierContactStatus.DEFAULTED
    assert state.sourcing.defaults_count == 1
    assert state.fulfillment.status is FulfillmentStatus.BLOCKED


def _raise_escalation(story: trace.Trace, escalation_id: str, reason: EscalationReason) -> None:
    story.decide(
        NOW,
        ev.EscalationRaised(
            escalation_id=EscalationId(escalation_id),
            reason=reason,
            severity=Severity.HIGH,
            blocked_workstreams=(Workstream.ORDER,),
            summary="s",
            cited_event_ids=(),
            allowed_actions=(ResolutionAction.CLOSE_CASE,),
            due_by=AFTER,
        ),
    )


def test_second_order_stalling_escalation_leaves_order_stalled() -> None:
    story = _opened()
    _raise_order_stalled(story)
    _raise_escalation(story, "esc-2", EscalationReason.MEDICAL_NECESSITY_UNDOCUMENTED)

    state = fold(story.events)

    assert state.order.status is OrderStatus.STALLED
    assert len(state.escalations) == 2


def test_second_patient_escalation_leaves_patient_needs_human() -> None:
    story = _opened()
    story.decide(
        NOW,
        ev.PatientMessageSent(
            milestone=Milestone.WINDOW_PROPOSED, slots_hash="h", text="t", template_fallback=False
        ),
    )
    _raise_escalation(story, "esc-1", EscalationReason.PATIENT_NEEDS_HUMAN)
    _raise_escalation(story, "esc-2", EscalationReason.CLINICAL_CONCERN)

    assert fold(story.events).patient.status is PatientStatus.NEEDS_HUMAN


def test_resolution_action_must_be_allowed_for_that_escalation() -> None:
    story = _opened()
    _raise_order_stalled(story)
    _resolve(story, ResolutionAction.WIDEN_RADIUS)

    with pytest.raises(InconsistentEvent, match="WIDEN_RADIUS is not allowed"):
        fold(story.events)


def test_human_spoke_with_patient_while_patient_is_idle_changes_nothing() -> None:
    story = _opened()
    story.decide(
        NOW,
        ev.EscalationRaised(
            escalation_id=EscalationId("esc-1"),
            reason=EscalationReason.GUARDRAIL_VIOLATION,
            severity=Severity.URGENT,
            blocked_workstreams=(Workstream.PATIENT,),
            summary="s",
            cited_event_ids=(),
            allowed_actions=(ResolutionAction.HUMAN_SPOKE_WITH_PATIENT,),
            due_by=AFTER,
        ),
    )
    _resolve(story, ResolutionAction.HUMAN_SPOKE_WITH_PATIENT)

    assert fold(story.events).patient.status is PatientStatus.IDLE


def test_bad_call_purpose_is_an_inconsistent_event_not_a_value_error() -> None:
    story = _opened()
    story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="NOT_A_PURPOSE")

    with pytest.raises(InconsistentEvent, match="NOT_A_PURPOSE"):
        fold(story.events)


def test_activity_key_must_carry_the_case_kind_and_target_prefix() -> None:
    story = _opened()
    story.emit(
        ev.ActivityRequested(
            activity_key=ActivityKey("other-case:send_sms:patient:0"),
            kind=ActivityKind.SEND_SMS,
            target_id="patient",
            input={},
        ),
        NOW,
    )

    with pytest.raises(InconsistentEvent, match="must start"):
        fold(story.events)


def test_envelope_activity_key_must_equal_the_payload_key() -> None:
    story = _opened()
    key = story.request(ActivityKind.SEND_SMS, "patient", NOW)
    story.emit(
        ev.ActivityCompleted(activity_key=key),
        NOW,
        ActivityKey(f"{trace.CASE_ID}:send_sms:patient:9"),
    )

    with pytest.raises(InconsistentEvent, match="envelope key"):
        fold(story.events)


def test_case_opened_with_a_wrong_case_ref_is_rejected() -> None:
    wrong = ev.CaseOpened(intake=trace.opened_payload().intake, case_ref="MM-AAAAAA")
    story = trace.Trace()
    story.decide(NOW, wrong)

    with pytest.raises(InconsistentEvent, match="case_ref"):
        fold(story.events)


def test_new_activity_after_case_closed_is_rejected_but_terminal_events_are_accepted() -> None:
    story = _opened()
    key = story.request(ActivityKind.SEND_SMS, "patient", NOW)
    story.decide(NOW, ev.CaseClosed(action=ResolutionAction.CLOSE_CASE))
    story.decide(NOW, ev.ActivityCompleted(activity_key=key))
    assert fold(story.events).activities[key].status.value == "COMPLETED"

    story.request(ActivityKind.SEND_SMS, "late", NOW)
    with pytest.raises(InconsistentEvent, match="after CaseClosed"):
        fold(story.events)


def test_terminal_activity_records_finish_time_and_retryability() -> None:
    story = _opened()
    failed = story.request(ActivityKind.SEND_SMS, "patient", NOW)
    story.decide(
        NOW + timedelta(minutes=1),
        ev.ActivityFailed(activity_key=failed, error_kind="PROVIDER", retryable=True),
    )
    done = story.request(ActivityKind.SEND_FAX, "pcp", NOW)
    story.decide(NOW + timedelta(minutes=2), ev.ActivityCompleted(activity_key=done))

    activities = fold(story.events).activities

    assert (activities[failed].finished_at, activities[failed].retryable) == (
        NOW + timedelta(minutes=1),
        True,
    )
    assert (activities[done].finished_at, activities[done].retryable) == (
        NOW + timedelta(minutes=2),
        None,
    )


def test_state_does_not_alias_event_payload_mappings() -> None:
    story = _opened()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="QUALIFY")
    story.decide(NOW, trace.extracted(trace.NORTHSIDE, "c1"))
    requested = story.events[1].payload
    extracted = story.events[2].payload
    assert isinstance(requested, ev.ActivityRequested)
    assert isinstance(extracted, ev.SupplierAnswersExtracted)

    state = fold(story.events)
    requested.input["purpose"] = "TAMPERED"
    extracted.answers.clear()

    assert state.activities[key].input == {"purpose": "QUALIFY"}
    assert len(state.suppliers[trace.NORTHSIDE].last_answers) == 4
    with pytest.raises(TypeError):
        state.activities[key].input["purpose"] = "x"  # type: ignore[index]


def test_commit_clears_a_possible_referral_flag_and_default_clears_selection() -> None:
    story = _selected_northside()
    story.decide(NOW, ev.ReferralPossiblyPlaced(supplier_id=trace.NORTHSIDE))
    assert fold(story.events).suppliers[trace.NORTHSIDE].referral_possibly_placed
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="COMMIT")
    story.complete(key, NOW, [_committed(trace.NORTHSIDE)])
    committed = fold(story.events)
    assert not committed.suppliers[trace.NORTHSIDE].referral_possibly_placed
    assert committed.sourcing.selected_supplier_id == trace.NORTHSIDE

    story.decide(NOW, ev.SupplierDefaulted(supplier_id=trace.NORTHSIDE, reason="r"))

    sourcing = fold(story.events).sourcing
    assert (sourcing.selected_supplier_id, sourcing.committed_supplier_id) == (None, None)


def _committed(supplier: SupplierId) -> ev.SupplierCommitted:
    return ev.SupplierCommitted(
        supplier_id=supplier,
        confirmation_ref="R",
        promise=trace.SupplierPromise(text="t", within_business_days=1),
        required_docs=(),
        fax_number="f",
    )


def test_dispute_records_the_disputed_fields() -> None:
    story = _opened()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="QUALIFY")
    story.complete(
        key,
        NOW,
        [
            trace.call("c1", CallPurpose.QUALIFY, trace.NORTHSIDE, 1),
            ev.SupplierQualified(supplier_id=trace.NORTHSIDE),
            ev.SupplierVerificationDisputed(
                supplier_id=trace.NORTHSIDE, fields=(SupplierField.K0001_IN_STOCK,)
            ),
        ],
    )

    contact = fold(story.events).suppliers[trace.NORTHSIDE]

    assert contact.status is SupplierContactStatus.DISPUTED
    assert contact.disputed_fields == (SupplierField.K0001_IN_STOCK,)


def test_llm_provenance_rejects_negative_and_non_finite_values() -> None:
    with pytest.raises(ValidationError):
        LlmProvenance(
            role="CALLER",
            model="m",
            prompt_version="v",
            input_tokens=-1,
            output_tokens=0,
            cost_usd=0,
        )
    with pytest.raises(ValidationError):
        LlmProvenance(
            role="CALLER",
            model="m",
            prompt_version="v",
            input_tokens=0,
            output_tokens=0,
            cost_usd=float("nan"),
        )
    with pytest.raises(ValidationError):
        ev.PatientReplyClassified(intents=(), confidence=float("inf"), keyword_override=False)


COMMIT_RETRY_AT = NOW + timedelta(hours=2)
CONNECTED_COMMIT_OUTCOMES = [
    CallOutcome.CONNECTED_COMPLETE,
    CallOutcome.CONNECTED_PARTIAL,
    CallOutcome.CAP_REACHED,
]


def _commit_call_completed(outcome: CallOutcome) -> ev.CallCompleted:
    return ev.CallCompleted(
        call_id=CallId("call-1"),
        purpose=CallPurpose.COMMIT,
        counterparty_id=trace.NORTHSIDE,
        attempt_no=1,
        outcome=outcome,
        transcript=(),
        retry_not_before=COMMIT_RETRY_AT,
    )


def _after_commit_call(outcome: CallOutcome) -> trace.Trace:
    story = _selected_northside()
    key = story.request(ActivityKind.PLACE_CALL, trace.NORTHSIDE, NOW, purpose="COMMIT")
    story.complete(key, NOW, [_commit_call_completed(outcome)])
    return story


@pytest.mark.parametrize("outcome", CONNECTED_COMMIT_OUTCOMES)
def test_a_connected_commit_call_waits_for_extraction_with_the_retry_time_stored(
    outcome: CallOutcome,
) -> None:
    contact = fold(_after_commit_call(outcome).events).suppliers[trace.NORTHSIDE]

    assert contact.status is SupplierContactStatus.COMMIT_CALLING
    assert contact.retry_not_before == COMMIT_RETRY_AT
    assert contact.commit_attempts == 1


def test_an_unconnected_commit_call_moves_straight_to_commit_retry() -> None:
    contact = fold(_after_commit_call(CallOutcome.NO_ANSWER).events).suppliers[trace.NORTHSIDE]

    assert contact.status is SupplierContactStatus.COMMIT_RETRY
    assert contact.retry_not_before == COMMIT_RETRY_AT


def test_a_possibly_placed_referral_after_a_connected_commit_call_schedules_the_retry() -> None:
    story = _after_commit_call(CallOutcome.CONNECTED_COMPLETE)
    story.decide(NOW, ev.ReferralPossiblyPlaced(supplier_id=trace.NORTHSIDE))

    contact = fold(story.events).suppliers[trace.NORTHSIDE]

    assert contact.status is SupplierContactStatus.COMMIT_RETRY
    assert contact.retry_not_before == COMMIT_RETRY_AT
    assert contact.referral_possibly_placed


def test_a_possibly_placed_referral_outside_a_commit_call_only_sets_the_flag() -> None:
    story = _selected_northside()
    story.decide(NOW, ev.ReferralPossiblyPlaced(supplier_id=trace.NORTHSIDE))

    contact = fold(story.events).suppliers[trace.NORTHSIDE]

    assert contact.status is SupplierContactStatus.SELECTED
    assert contact.referral_possibly_placed
