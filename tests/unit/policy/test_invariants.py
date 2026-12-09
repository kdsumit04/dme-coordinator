from dataclasses import replace
from datetime import datetime, timedelta

from dme.domain import events as ev
from dme.domain.ids import EscalationId
from dme.domain.models import (
    ActivityKind,
    EscalationReason,
    FulfillmentStatus,
    ResolutionAction,
    Severity,
    Workstream,
)
from dme.domain.state import CaseState
from dme.policy.invariants import (
    ProgressContext,
    ProgressStatus,
    ProgressVerdict,
    check_progress,
)
from tests.unit.engine.support import OPENED_AT, StateBuilder, ct

NOW = ct(12, 14, 12, 0)
FUTURE = NOW + timedelta(hours=1)
COMMAND = ev.RecordDecision(workstream=Workstream.SOURCING, payloads=(ev.CaseSuspended(),))


def _idle_state() -> CaseState:
    return StateBuilder().state()


def _verdict(
    state: CaseState,
    commands: list[ev.Command] | None = None,
    wake: datetime | None = None,
) -> ProgressVerdict:
    context = ProgressContext(commands or [], wake, NOW)
    return check_progress(state, context)


def _with_open_escalation() -> CaseState:
    builder = StateBuilder()
    builder.add(
        ev.EscalationRaised(
            escalation_id=EscalationId("e-1"),
            reason=EscalationReason.NO_QUALIFIED_SUPPLIER,
            severity=Severity.HIGH,
            blocked_workstreams=(Workstream.SOURCING,),
            summary="s",
            cited_event_ids=(),
            allowed_actions=(ResolutionAction.CLOSE_CASE,),
            due_by=FUTURE,
        ),
        OPENED_AT,
    )
    return builder.state()


def test_t2_11_idle_state_without_work_wake_or_escalation_is_stuck() -> None:
    verdict = _verdict(_idle_state())

    assert verdict.status is ProgressStatus.STUCK
    assert verdict.state_digest is not None


def test_a_command_is_progress() -> None:
    assert _verdict(_idle_state(), [COMMAND]).status is ProgressStatus.OK


def test_an_in_flight_activity_is_progress() -> None:
    builder = StateBuilder()
    builder.request(ActivityKind.SEND_SMS, "patient", OPENED_AT)

    assert _verdict(builder.state()).status is ProgressStatus.OK


def test_a_future_wake_is_progress() -> None:
    assert _verdict(_idle_state(), wake=FUTURE).status is ProgressStatus.OK


def test_a_wake_that_is_already_due_without_commands_is_stuck() -> None:
    assert _verdict(_idle_state(), wake=NOW).status is ProgressStatus.STUCK
    assert _verdict(_idle_state(), wake=NOW - timedelta(minutes=1)).status is ProgressStatus.STUCK


def test_an_open_escalation_is_progress() -> None:
    assert _verdict(_with_open_escalation()).status is ProgressStatus.OK


def test_a_closed_case_is_terminal() -> None:
    builder = StateBuilder()
    builder.add(ev.CaseClosed(action=ResolutionAction.CLOSE_CASE), OPENED_AT)

    assert _verdict(builder.state()).status is ProgressStatus.OK


def test_a_delivered_case_is_terminal() -> None:
    state = _idle_state()
    delivered = replace(state.fulfillment, status=FulfillmentStatus.DELIVERED)

    assert _verdict(replace(state, fulfillment=delivered)).status is ProgressStatus.OK


def test_state_digest_is_stable_and_reflects_status() -> None:
    first = _verdict(_idle_state()).state_digest
    again = _verdict(_idle_state()).state_digest
    builder = StateBuilder()
    builder.add(ev.CaseSuspended(), OPENED_AT)

    assert first == again
    assert _verdict(builder.state()).state_digest != first
