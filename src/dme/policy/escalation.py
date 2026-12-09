from dataclasses import dataclass
from datetime import datetime, timedelta

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import EscalationId
from dme.domain.models import EscalationReason, ResolutionAction, Severity, Workstream
from dme.domain.state import CaseState

_R = EscalationReason
_A = ResolutionAction
_W = Workstream

ALL_WORKSTREAMS = tuple(Workstream)
SCOPED_TO_ACTIVITY: tuple[Workstream, ...] = ()


class WorkstreamScopeMissing(Exception):
    pass


@dataclass(frozen=True)
class EscalationRule:
    severity: Severity
    blocked_workstreams: tuple[Workstream, ...]
    allowed_actions: tuple[ResolutionAction, ...]


@dataclass(frozen=True)
class EscalationContext:
    state: CaseState
    now: datetime
    cfg: PolicyConfig
    cited_event_ids: tuple[str, ...] = ()
    workstream_override: Workstream | None = None


_ORDER_BLOCK = (_W.ORDER, _W.FULFILLMENT)
_ORDER_RECEIVED_ACTIONS = (_A.MARK_ORDER_RECEIVED, _A.RESUME_FOLLOW_UP, _A.CLOSE_CASE)

# D20
ESCALATION_RULES: dict[EscalationReason, EscalationRule] = {
    _R.NO_QUALIFIED_SUPPLIER: EscalationRule(
        Severity.HIGH,
        (_W.SOURCING, _W.FULFILLMENT),
        (_A.ADD_SUPPLIER_CONTACT, _A.WIDEN_RADIUS, _A.CLOSE_CASE),
    ),
    _R.ORDER_STALLED: EscalationRule(Severity.HIGH, _ORDER_BLOCK, _ORDER_RECEIVED_ACTIONS),
    _R.ORDER_INVALID_UNRESOLVED: EscalationRule(
        Severity.HIGH, _ORDER_BLOCK, _ORDER_RECEIVED_ACTIONS
    ),
    _R.MEDICAL_NECESSITY_UNDOCUMENTED: EscalationRule(
        Severity.HIGH, _ORDER_BLOCK, _ORDER_RECEIVED_ACTIONS
    ),
    _R.ORDER_NEEDS_CLINICAL_REVIEW: EscalationRule(
        Severity.HIGH,
        _ORDER_BLOCK,
        (_A.ACCEPT_ORDERED_CODE_AND_RESOURCE, _A.RESUME_FOLLOW_UP, _A.CLOSE_CASE),
    ),
    _R.PRACTITIONER_NOT_ELIGIBLE: EscalationRule(
        Severity.HIGH, _ORDER_BLOCK, (_A.MARK_ORDER_RECEIVED, _A.CLOSE_CASE)
    ),
    _R.PATIENT_UNREACHABLE: EscalationRule(
        Severity.NORMAL,
        (_W.PATIENT,),
        (_A.PROVIDE_ALTERNATE_CONTACT, _A.RESUME_CONTACT, _A.CLOSE_CASE),
    ),
    _R.PATIENT_NEEDS_HUMAN: EscalationRule(
        Severity.HIGH, (_W.PATIENT,), (_A.HUMAN_SPOKE_WITH_PATIENT, _A.CLOSE_CASE)
    ),
    _R.CLINICAL_CONCERN: EscalationRule(
        Severity.URGENT,
        (_W.PATIENT,),
        (_A.HUMAN_SPOKE_WITH_PATIENT, _A.SUSPEND_CASE, _A.CLOSE_CASE),
    ),
    _R.SUPPLIER_DEFAULTED_REPEATEDLY: EscalationRule(
        Severity.HIGH,
        (_W.FULFILLMENT,),
        (_A.APPROVE_NEXT_STANDBY, _A.ADD_SUPPLIER_CONTACT, _A.CLOSE_CASE),
    ),
    _R.COUNTERPARTY_REQUESTED_HUMAN: EscalationRule(
        Severity.NORMAL, (_W.SOURCING,), (_A.RESUME, _A.SKIP_CONTACT)
    ),
    _R.GUARDRAIL_VIOLATION: EscalationRule(
        Severity.URGENT, SCOPED_TO_ACTIVITY, (_A.ACKNOWLEDGE_AND_RESUME, _A.CLOSE_CASE)
    ),
    _R.DELIVERY_CONFLICT: EscalationRule(
        Severity.HIGH, (_W.FULFILLMENT,), (_A.CONFIRM_DELIVERED, _A.CONFIRM_NOT_DELIVERED)
    ),
    _R.LLM_UNAVAILABLE: EscalationRule(Severity.HIGH, SCOPED_TO_ACTIVITY, (_A.RETRY_NOW,)),
    _R.BUDGET_EXCEEDED: EscalationRule(
        Severity.HIGH, ALL_WORKSTREAMS, (_A.RAISE_BUDGET_ONCE, _A.CLOSE_CASE)
    ),
    _R.ENGINE_STUCK: EscalationRule(
        Severity.URGENT, ALL_WORKSTREAMS, (_A.RETRY_NOW, _A.CLOSE_CASE)
    ),
}


def _blocked_workstreams(
    rule: EscalationRule, override: Workstream | None
) -> tuple[Workstream, ...]:
    if override is not None:
        return (override,)
    if not rule.blocked_workstreams:
        raise WorkstreamScopeMissing("this escalation reason needs workstream_override")
    return rule.blocked_workstreams


def _escalation_id(reason: EscalationReason, state: CaseState) -> EscalationId:
    prior = sum(1 for record in state.escalations.values() if record.reason is reason)
    return EscalationId(f"{state.case_id}:{reason}:{prior}")


def _summary(reason: EscalationReason, cited_event_ids: tuple[str, ...]) -> str:
    return f"{reason}: see events {', '.join(cited_event_ids) or 'none'}"


def build_escalation(reason: EscalationReason, ctx: EscalationContext) -> ev.EscalationRaised:
    rule = ESCALATION_RULES[reason]
    sla_hours = getattr(ctx.cfg.escalation_sla_hours, rule.severity.value)
    return ev.EscalationRaised(
        escalation_id=_escalation_id(reason, ctx.state),
        reason=reason,
        severity=rule.severity,
        blocked_workstreams=_blocked_workstreams(rule, ctx.workstream_override),
        summary=_summary(reason, ctx.cited_event_ids),
        cited_event_ids=ctx.cited_event_ids,
        allowed_actions=rule.allowed_actions,
        due_by=ctx.now + timedelta(hours=sla_hours),
    )
