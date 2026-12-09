from datetime import timedelta

import pytest

from dme.config import PolicyConfig
from dme.domain.models import (
    EscalationReason,
    ResolutionAction,
    Severity,
    Workstream,
)
from dme.policy.escalation import (
    ESCALATION_RULES,
    EscalationContext,
    WorkstreamScopeMissing,
    build_escalation,
)
from tests.unit.engine.support import OPENED_AT, StateBuilder, ct

ALL = tuple(Workstream)
EXPECTED_BLOCKS = {
    EscalationReason.NO_QUALIFIED_SUPPLIER: (Workstream.SOURCING, Workstream.FULFILLMENT),
    EscalationReason.ORDER_STALLED: (Workstream.ORDER, Workstream.FULFILLMENT),
    EscalationReason.ORDER_INVALID_UNRESOLVED: (Workstream.ORDER, Workstream.FULFILLMENT),
    EscalationReason.MEDICAL_NECESSITY_UNDOCUMENTED: (Workstream.ORDER, Workstream.FULFILLMENT),
    EscalationReason.ORDER_NEEDS_CLINICAL_REVIEW: (Workstream.ORDER, Workstream.FULFILLMENT),
    EscalationReason.PRACTITIONER_NOT_ELIGIBLE: (Workstream.ORDER, Workstream.FULFILLMENT),
    EscalationReason.PATIENT_UNREACHABLE: (Workstream.PATIENT,),
    EscalationReason.PATIENT_NEEDS_HUMAN: (Workstream.PATIENT,),
    EscalationReason.CLINICAL_CONCERN: (Workstream.PATIENT,),
    EscalationReason.SUPPLIER_DEFAULTED_REPEATEDLY: (Workstream.FULFILLMENT,),
    EscalationReason.COUNTERPARTY_REQUESTED_HUMAN: (Workstream.SOURCING,),
    EscalationReason.DELIVERY_CONFLICT: (Workstream.FULFILLMENT,),
    EscalationReason.BUDGET_EXCEEDED: ALL,
    EscalationReason.ENGINE_STUCK: ALL,
}
WORKSTREAM_SCOPED = {EscalationReason.GUARDRAIL_VIOLATION, EscalationReason.LLM_UNAVAILABLE}


def _context(cfg: PolicyConfig, override: Workstream | None = None) -> EscalationContext:
    return EscalationContext(
        StateBuilder().state(), OPENED_AT, cfg, ("case-1:3", "case-1:4"), override
    )


def test_every_reason_has_a_rule() -> None:
    assert set(ESCALATION_RULES) == set(EscalationReason)


@pytest.mark.parametrize(("reason", "blocked"), EXPECTED_BLOCKS.items())
def test_blocked_workstreams_follow_the_d20_table(
    cfg: PolicyConfig, reason: EscalationReason, blocked: tuple[Workstream, ...]
) -> None:
    assert build_escalation(reason, _context(cfg)).blocked_workstreams == blocked


@pytest.mark.parametrize("reason", sorted(WORKSTREAM_SCOPED))
def test_workstream_scoped_reasons_block_the_failed_activitys_workstream(
    cfg: PolicyConfig, reason: EscalationReason
) -> None:
    raised = build_escalation(reason, _context(cfg, Workstream.PATIENT))

    assert raised.blocked_workstreams == (Workstream.PATIENT,)


@pytest.mark.parametrize("reason", sorted(WORKSTREAM_SCOPED))
def test_workstream_scoped_reasons_require_a_workstream(
    cfg: PolicyConfig, reason: EscalationReason
) -> None:
    with pytest.raises(WorkstreamScopeMissing):
        build_escalation(reason, _context(cfg))


def test_severity_and_allowed_actions_follow_the_table(cfg: PolicyConfig) -> None:
    raised = build_escalation(EscalationReason.CLINICAL_CONCERN, _context(cfg))

    assert raised.severity is Severity.URGENT
    assert raised.allowed_actions == (
        ResolutionAction.HUMAN_SPOKE_WITH_PATIENT,
        ResolutionAction.SUSPEND_CASE,
        ResolutionAction.CLOSE_CASE,
    )


@pytest.mark.parametrize("severity", list(Severity))
def test_due_by_adds_the_configured_sla_hours(cfg: PolicyConfig, severity: Severity) -> None:
    reason = next(r for r, rule in ESCALATION_RULES.items() if rule.severity is severity)
    hours = getattr(cfg.escalation_sla_hours, severity.value)

    raised = build_escalation(reason, _context(cfg, Workstream.ORDER))

    assert raised.due_by == OPENED_AT + timedelta(hours=hours)


def test_escalation_id_counts_prior_escalations_of_the_same_reason(cfg: PolicyConfig) -> None:
    builder = StateBuilder()
    first = build_escalation(EscalationReason.NO_QUALIFIED_SUPPLIER, _context(cfg))
    builder.add(first, ct(12, 14, 10, 0))
    state = builder.state()
    next_context = EscalationContext(state, OPENED_AT, cfg)

    second = build_escalation(EscalationReason.NO_QUALIFIED_SUPPLIER, next_context)
    other = build_escalation(EscalationReason.ORDER_STALLED, next_context)

    assert first.escalation_id == "case-1:NO_QUALIFIED_SUPPLIER:0"
    assert second.escalation_id == "case-1:NO_QUALIFIED_SUPPLIER:1"
    assert other.escalation_id == "case-1:ORDER_STALLED:0"


def test_summary_is_a_deterministic_template_citing_event_ids(cfg: PolicyConfig) -> None:
    raised = build_escalation(EscalationReason.ORDER_STALLED, _context(cfg))

    assert raised.summary == "ORDER_STALLED: see events case-1:3, case-1:4"
    assert raised.cited_event_ids == ("case-1:3", "case-1:4")
