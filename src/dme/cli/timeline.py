from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import singledispatch
from zoneinfo import ZoneInfo

from rich.console import Console
from rich.text import Text

from dme.domain import events as ev
from dme.domain.models import ActivityKind, AnswerDowngrade, DeliveryWindow, Workstream
from dme.policy.evidence import DowngradeReason
from dme.policy.order import PCP_TARGET

TIME_FORMAT = "%a %m-%d %H:%M:%S"
LABEL_WIDTH = 8
TYPE_WIDTH = 26
CASE_LABEL = "CASE"
MOCK_PREFIX = "[MOCK] "
WINDOW_FORMAT = "%m-%d %H:%MZ"
WORKSTREAM_LABELS = {
    Workstream.SOURCING: "SOURCING",
    Workstream.ORDER: "ORDER",
    Workstream.FULFILLMENT: "FULFILL",
    Workstream.PATIENT: "PATIENT",
}
SOURCING_EVENT_PREFIXES = ("Supplier", "Referral", "Call", "Phi")
ORDER_EVENT_PREFIXES = ("Order",)
FULFILLMENT_EVENT_PREFIXES = ("Handoff", "Delivery", "ProofOfDelivery")
PATIENT_EVENT_PREFIXES = ("Patient",)
EVENT_PREFIX_WORKSTREAMS = (
    (SOURCING_EVENT_PREFIXES, Workstream.SOURCING),
    (ORDER_EVENT_PREFIXES, Workstream.ORDER),
    (FULFILLMENT_EVENT_PREFIXES, Workstream.FULFILLMENT),
    (PATIENT_EVENT_PREFIXES, Workstream.PATIENT),
)
SOURCING_ACTIVITIES = frozenset(
    {ActivityKind.PLACE_CALL, ActivityKind.EXTRACT_CALL, ActivityKind.VERIFY_SUPPLIER}
)
MOCK_ACTIVITY_TEXT = {
    ActivityKind.SEND_FAX: "faxing {target}",
    ActivityKind.SEND_SMS: "texting the patient ({target})",
    ActivityKind.EXTRACT_ORDER: "checking the {target} fax inbox",
}
DOWNGRADE_TEXT = {
    DowngradeReason.NEGATED.value: "negated → UNKNOWN",
    DowngradeReason.QUOTE_NOT_IN_TURN.value: "quote not found → UNKNOWN",
    DowngradeReason.NOT_A_SINGLE_QUESTION.value: "not a single-field question → UNKNOWN",
    DowngradeReason.SPEAKER_NOT_ALLOWED.value: "not the counterparty's words → UNKNOWN",
    DowngradeReason.MISSING_EVIDENCE.value: "no evidence quote → UNKNOWN",
    DowngradeReason.DETAIL_NOT_IN_QUOTE.value: "detail not supported by the quote → UNKNOWN",
}
HIGHLIGHT = "bold yellow"
AI_STYLE = "cyan"
QUOTE_LIMIT = 80
SKIPPED_EVENTS = (ev.ActivityCompleted,)
FAX_SENT_EVENTS = (
    ev.OrderRequested,
    ev.OrderFaxResent,
    ev.OrderCorrectionRequested,
    ev.HandoffSent,
)


def _quoted(text: str) -> str:
    shown = text if len(text) <= QUOTE_LIMIT else f"{text[:QUOTE_LIMIT]}..."
    return f'"{shown}"'


def _downgrade_text(downgrade: AnswerDowngrade) -> str:
    reason = DOWNGRADE_TEXT.get(downgrade.reason, downgrade.reason)
    return f"{downgrade.field.value}: {reason}"


def _names(fields: Sequence[object]) -> str:
    return ", ".join(str(getattr(field, "value", field)) for field in fields)


@singledispatch
def narrate(payload: ev.EventPayload) -> Text:
    return Text(payload.type)


@narrate.register
def _(payload: ev.CaseOpened) -> Text:
    return Text(f"case opened, reference {payload.case_ref}")


def _mock(text: str, style: str = "") -> Text:
    return Text(f"{MOCK_PREFIX}{text}", style)


@narrate.register
def _(payload: ev.ActivityRequested) -> Text:
    if payload.kind is ActivityKind.PLACE_CALL:
        purpose, attempt = payload.input["purpose"], payload.input["attempt_no"]
        return Text(f"dialing {payload.target_id} ({purpose} attempt {attempt})")
    mock_text = MOCK_ACTIVITY_TEXT.get(payload.kind)
    if mock_text is not None:
        return _mock(mock_text.format(target=payload.target_id))
    return Text(f"{payload.kind.value} {payload.target_id}")


@narrate.register
def _(payload: ev.ActivityFailed) -> Text:
    return Text(f"activity failed: {payload.error_kind}", HIGHLIGHT)


@narrate.register
def _(payload: ev.ActivityAbandoned) -> Text:
    return Text(f"activity abandoned: {payload.reason}", HIGHLIGHT)


@narrate.register
def _(payload: ev.CallCompleted) -> Text:
    turns = len(payload.transcript)
    return Text(
        f"{payload.counterparty_id} {payload.purpose.value} #{payload.attempt_no}: "
        f"{payload.outcome.value}, {turns} turns"
    )


@narrate.register
def _(payload: ev.SupplierAnswersExtracted) -> Text:
    hard = ", ".join(f"{f.value}={a.value.value}" for f, a in payload.answers.items())
    line = Text(f"{payload.supplier_id}: {hard}")
    for downgrade in payload.downgrades:
        line.append(f"  [{_downgrade_text(downgrade)}]", style=HIGHLIGHT)
    return line


@narrate.register
def _(payload: ev.SupplierQualified) -> Text:
    return Text(f"{payload.supplier_id} qualified")


@narrate.register
def _(payload: ev.SupplierDisqualified) -> Text:
    return Text(f"{payload.supplier_id} disqualified: {_quoted(payload.quote)}")


@narrate.register
def _(payload: ev.SupplierNeedsClarification) -> Text:
    return Text(f"{payload.supplier_id} needs clarification on {_names(payload.fields)}")


@narrate.register
def _(payload: ev.SupplierUnreachable) -> Text:
    return Text(f"{payload.supplier_id} unreachable")


@narrate.register
def _(payload: ev.SupplierSkipped) -> Text:
    return Text(f"{payload.supplier_id} skipped ({payload.reason.value})")


@narrate.register
def _(payload: ev.SupplierVerified) -> Text:
    return Text(f"{payload.supplier_id} verified by the blind verifier")


@narrate.register
def _(payload: ev.SupplierVerificationDisputed) -> Text:
    return Text(f"{payload.supplier_id} disputed on {_names(payload.fields)}", HIGHLIGHT)


@narrate.register
def _(payload: ev.SupplierSelected) -> Text:
    standby = ", ".join(payload.standby_ids) or "none"
    return Text(f"{payload.supplier_id} selected ({payload.rank_explanation}); standby: {standby}")


@narrate.register
def _(payload: ev.SupplierCommitted) -> Text:
    promise = payload.promise.text or "no promise stated"
    return Text(
        f"{payload.supplier_id} committed, confirmation {payload.confirmation_ref}; {promise}"
    )


@narrate.register
def _(payload: ev.SupplierCommitFailed) -> Text:
    return Text(f"{payload.supplier_id} commit failed: {payload.reason}", HIGHLIGHT)


@narrate.register
def _(payload: ev.ReferralPossiblyPlaced) -> Text:
    return Text(f"{payload.supplier_id} referral possibly placed", HIGHLIGHT)


@narrate.register
def _(payload: ev.PhiDisclosureViolation) -> Text:
    return Text(f"PHI scan hit: {_names(payload.kinds)}", HIGHLIGHT)


@narrate.register
def _(payload: ev.EscalationRaised) -> Text:
    summary = f"{payload.reason.value} ({payload.severity.value}): {payload.summary}"
    return Text(summary, HIGHLIGHT)


@narrate.register
def _(payload: ev.OrderRequested) -> Text:
    return _mock("order request faxed to the PCP")


@narrate.register
def _(payload: ev.OrderFaxResent) -> Text:
    return _mock(f"order request re-sent to the PCP ({payload.reason})")


@narrate.register
def _(payload: ev.OrderCorrectionRequested) -> Text:
    return _mock(
        f"corrected order requested from the PCP (round {payload.round}, {payload.kind.value})"
    )


@narrate.register
def _(payload: ev.OrderDocumentReceived) -> Text:
    return _mock("signed order received by fax from the PCP")


@narrate.register
def _(payload: ev.OrderValidated) -> Text:
    return _mock("order code check passed: HCPCS and description match")


@narrate.register
def _(payload: ev.OrderDefectsFound) -> Text:
    return _mock(f"order code check failed: {_names(payload.defects)}", HIGHLIGHT)


@narrate.register
def _(payload: ev.HandoffSent) -> Text:
    return _mock(f"signed order faxed to {payload.supplier_id}")


@narrate.register
def _(payload: ev.HandoffConfirmed) -> Text:
    return _mock(
        f"handoff assumed confirmed once the fax was sent, billing code {payload.billing_line}"
    )


def _window_text(window: DeliveryWindow) -> str:
    return f"{window.start.strftime(WINDOW_FORMAT)} to {window.end.strftime(WINDOW_FORMAT)}"


@narrate.register
def _(payload: ev.DeliveryWindowProposed) -> Text:
    return _mock(
        f"delivery expected {_window_text(payload.window)} (derived from verified answers)"
    )


@narrate.register
def _(payload: ev.DeliveryScheduled) -> Text:
    return _mock(f"delivery assumed scheduled, expected {_window_text(payload.window)}")


@narrate.register
def _(payload: ev.ProofOfDeliveryReceived) -> Text:
    return _mock("delivery confirmation simulated at the expected time")


@narrate.register
def _(payload: ev.DeliveryCompleted) -> Text:
    return _mock("delivery completed, case COMPLETED")


@narrate.register
def _(payload: ev.PatientMessageSent) -> Text:
    return _mock(f"SMS to the patient ({payload.milestone.value}): {payload.text}")


def _activity_workstream(payload: ev.ActivityRequested) -> Workstream:
    if payload.kind in SOURCING_ACTIVITIES:
        return Workstream.SOURCING
    if payload.kind is ActivityKind.SEND_SMS:
        return Workstream.PATIENT
    if payload.kind is ActivityKind.SEND_FAX and payload.target_id != PCP_TARGET:
        return Workstream.FULFILLMENT
    return Workstream.ORDER


def _event_workstream(payload: ev.EventPayload) -> Workstream | None:
    if isinstance(payload, ev.ActivityRequested):
        return _activity_workstream(payload)
    if isinstance(payload, ev.EscalationRaised):
        return payload.blocked_workstreams[0] if payload.blocked_workstreams else None
    return next(
        (
            workstream
            for prefixes, workstream in EVENT_PREFIX_WORKSTREAMS
            if payload.type.startswith(prefixes)
        ),
        None,
    )


def workstream_label(payload: ev.EventPayload) -> str:
    workstream = _event_workstream(payload)
    return CASE_LABEL if workstream is None else WORKSTREAM_LABELS[workstream]


def _row_text(event: ev.Event) -> Text:
    line = narrate(event.payload)
    if event.llm is not None:
        line.append(f"  [{event.llm.role} {event.llm.prompt_version}]", style=AI_STYLE)
    return line


def _row(event: ev.Event, zone: ZoneInfo) -> Text:
    stamp = event.occurred_at.astimezone(zone).strftime(TIME_FORMAT)
    label = workstream_label(event.payload)
    row = Text(f"{stamp}  {label:<{LABEL_WIDTH}}  {event.type:<{TYPE_WIDTH}}  ")
    return row.append_text(_row_text(event))


def render_timeline(console: Console, events: Sequence[ev.Event], zone: ZoneInfo) -> None:
    for event in events:
        if not isinstance(event.payload, SKIPPED_EVENTS):
            console.print(_row(event, zone), soft_wrap=True)


@dataclass(frozen=True)
class Totals:
    calls_by_outcome: Counter[str]
    escalation_reasons: tuple[str, ...]
    faxes_sent: int
    sms_sent: int
    production_cost_usd: float
    simulator_cost_usd: float


def totals_of(events: Sequence[ev.Event], production: float, simulator: float) -> Totals:
    payloads = [event.payload for event in events]
    calls = Counter(p.outcome.value for p in payloads if isinstance(p, ev.CallCompleted))
    reasons = tuple(p.reason.value for p in payloads if isinstance(p, ev.EscalationRaised))
    faxes = sum(isinstance(p, FAX_SENT_EVENTS) for p in payloads)
    sms = sum(isinstance(p, ev.PatientMessageSent) for p in payloads)
    return Totals(calls, reasons, faxes, sms, production, simulator)


def render_totals(console: Console, totals: Totals) -> None:
    outcomes = ", ".join(f"{name}={n}" for name, n in sorted(totals.calls_by_outcome.items()))
    console.print(f"calls by outcome: {outcomes or 'none'}")
    console.print(
        f"LLM cost: production ${totals.production_cost_usd:.4f}, "
        f"simulator ${totals.simulator_cost_usd:.4f}"
    )
    console.print(f"faxes sent: {totals.faxes_sent}, SMS sent: {totals.sms_sent}")
    console.print(f"escalations: {', '.join(totals.escalation_reasons) or 'none'}")
