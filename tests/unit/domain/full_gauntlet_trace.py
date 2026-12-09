from collections import Counter
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from dme.domain import events as ev
from dme.domain.events import Event
from dme.domain.ids import ActivityKey, CallId, CaseId, SupplierId, case_ref
from dme.domain.models import (
    HARD_FIELDS,
    SIM_COUNTERPARTY_ROLE,
    ActivityKind,
    Actor,
    ActorKind,
    Answer,
    AnswerValue,
    CallOutcome,
    CallPurpose,
    Checkpoint,
    CorrectionKind,
    DeliveryWindow,
    DocumentationDecision,
    Intake,
    Intent,
    LlmProvenance,
    Milestone,
    OrderDefect,
    SkipReason,
    Speaker,
    SupplierField,
    SupplierPromise,
    Turn,
)

CASE_ID = CaseId("case-eleanor-001")
CHICAGO = ZoneInfo("America/Chicago")
NORTHSIDE = SupplierId("northside-careplus")
PRAIRIE = SupplierId("prairie-state")
BELMONT = SupplierId("belmont-medical")
HALSTED = SupplierId("halsted-home-health")
LINCOLN = SupplierId("lincoln-park-dme")
LAKESHORE = SupplierId("lakeshore")
PCP = "pcp"
PATIENT = "patient"
ENGINE = Actor(kind=ActorKind.ENGINE)
CALLER_COST = 0.25
EXTRACTOR_COST = 0.5
SIM_COST = 1.0
INTAKE = {
    "patient": {
        "name": "Eleanor Martinez",
        "age": 72,
        "address": "4821 N Damen Ave, Apt 2B, Chicago, IL 60625",
    },
    "medicare": "Original Medicare (Part B) — no supplemental plan",
    "equipment": "Standard manual wheelchair",
    "pcp": {
        "name": "Dr. Sarah Chen",
        "practice": "Sunrise Family Medicine, Chicago IL",
        "phone": "(312) 555-0198",
    },
    "status": "PCP visit completed 3 days ago, verbal order noted in chart",
    "suppliers": "None contacted yet",
    "synthetic": {
        "label": "SYNTHETIC: fabricated for this prototype",
        "dob": "1954-03-17",
        "mbi": "7RX2DM4PK58",
        "pcp_npi": "1234567893",
    },
}


def ct(month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=CHICAGO)


def _llm(role: str, cost: float) -> LlmProvenance:
    return LlmProvenance(
        role=role,
        model="trace-model",
        prompt_version="v1",
        input_tokens=100,
        output_tokens=20,
        cost_usd=cost,
    )


CALLER = _llm("CALLER", CALLER_COST)
EXTRACTOR = _llm("EXTRACTOR", EXTRACTOR_COST)
VERIFIER = _llm("VERIFIER", EXTRACTOR_COST)
ORDER_EXTRACTOR = _llm("ORDER_EXTRACTOR", EXTRACTOR_COST)
CLASSIFIER = _llm("REPLY_CLASSIFIER", EXTRACTOR_COST)
SIMULATED = _llm(SIM_COUNTERPARTY_ROLE, SIM_COST)


class Trace:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self._finished: Counter[tuple[ActivityKind, str]] = Counter()
        self._requested: dict[ActivityKey, tuple[ActivityKind, str]] = {}

    def emit(
        self,
        payload: ev.EventPayload,
        at: datetime,
        key: ActivityKey | None = None,
        llm: LlmProvenance | None = None,
    ) -> None:
        seq = len(self.events) + 1
        self.events.append(
            Event(
                payload=payload,
                occurred_at=at,
                actor=ENGINE,
                activity_key=key,
                llm=llm,
                event_id=ev.event_id_for(CASE_ID, seq),
                case_id=CASE_ID,
                seq=seq,
                type=payload.type,
                recorded_at=at,
            )
        )

    def request(self, kind: ActivityKind, target: str, at: datetime, **fields: str) -> ActivityKey:
        key = ActivityKey(f"{CASE_ID}:{kind.value}:{target}:{self._finished[(kind, target)]}")
        self._requested[key] = (kind, target)
        self.emit(
            ev.ActivityRequested(activity_key=key, kind=kind, target_id=target, input=dict(fields)),
            at,
            key,
        )
        return key

    def complete(
        self,
        key: ActivityKey,
        at: datetime,
        payloads: list[ev.EventPayload],
        llm: LlmProvenance | None = None,
    ) -> None:
        for payload in payloads:
            self.emit(payload, at, key, llm)
        self.emit(ev.ActivityCompleted(activity_key=key), at, key)
        self._finished[self._requested[key]] += 1

    def run(
        self,
        kind: ActivityKind,
        target: str,
        window: tuple[datetime, datetime],
        payloads: list[ev.EventPayload],
        llm: LlmProvenance | None = None,
        **fields: str,
    ) -> None:
        self.complete(self.request(kind, target, window[0], **fields), window[1], payloads, llm)

    def decide(self, at: datetime, *payloads: ev.EventPayload) -> None:
        for payload in payloads:
            self.emit(payload, at)


def turns(*lines: tuple[Speaker, str]) -> tuple[Turn, ...]:
    return tuple(Turn(index=i, speaker=who, text=text) for i, (who, text) in enumerate(lines))


def asked(index: int, speaker: Speaker, text: str, *fields: SupplierField) -> Turn:
    return Turn(index=index, speaker=speaker, text=text, asks=fields)


def call(
    call_id: str,
    purpose: CallPurpose,
    counterparty: str,
    attempt_no: int,
    outcome: CallOutcome = CallOutcome.CONNECTED_COMPLETE,
    retry_not_before: datetime | None = None,
) -> ev.CallCompleted:
    return ev.CallCompleted(
        call_id=CallId(call_id),
        purpose=purpose,
        counterparty_id=counterparty,
        attempt_no=attempt_no,
        outcome=outcome,
        transcript=turns(
            (Speaker.AGENT, "This is an AI assistant calling about a wheelchair referral."),
            (Speaker.COUNTERPARTY, "Go ahead."),
        ),
        retry_not_before=retry_not_before,
    )


def retry_call(
    call_id: str, outcome: CallOutcome, supplier: SupplierId, retry_at: datetime
) -> ev.CallCompleted:
    return call(call_id, CallPurpose.QUALIFY, supplier, 1, outcome, retry_at)


def answers(**overrides: AnswerValue) -> dict[SupplierField, Answer]:
    values = {field: AnswerValue.YES for field in HARD_FIELDS}
    values.update({SupplierField(name): value for name, value in overrides.items()})
    return {
        field: Answer(value=value, evidence_quote=f"quote for {field.value}", evidence_turn=1)
        for field, value in values.items()
    }


def extracted(supplier: SupplierId, call_id: str, **overrides: AnswerValue) -> ev.EventPayload:
    return ev.SupplierAnswersExtracted(
        supplier_id=supplier,
        call_id=CallId(call_id),
        answers=answers(**overrides),
        downgrades=(),
    )


def window(day: int, start_hour: int, end_hour: int) -> DeliveryWindow:
    return DeliveryWindow(start=ct(12, day, start_hour), end=ct(12, day, end_hour))


def minutes(moment: datetime, count: int) -> tuple[datetime, datetime]:
    return moment, moment + timedelta(minutes=count)


def opened_payload() -> ev.CaseOpened:
    return ev.CaseOpened(intake=Intake.model_validate(INTAKE), case_ref=case_ref(CASE_ID))


def wave_one(t: Trace) -> None:
    start = ct(12, 14, 9)
    t.decide(start, opened_payload())
    northside = t.request(ActivityKind.PLACE_CALL, NORTHSIDE, start, purpose="QUALIFY")
    prairie = t.request(ActivityKind.PLACE_CALL, PRAIRIE, start, purpose="QUALIFY")
    belmont = t.request(ActivityKind.PLACE_CALL, BELMONT, start, purpose="QUALIFY")
    retry_at = ct(12, 14, 11)
    no_answer = retry_call("call-northside-1", CallOutcome.NO_ANSWER, NORTHSIDE, retry_at)
    t.complete(northside, ct(12, 14, 9, 2), [no_answer], CALLER)
    t.complete(
        prairie, ct(12, 14, 9, 5), [call("call-prairie-1", CallPurpose.QUALIFY, PRAIRIE, 1)], CALLER
    )
    t.complete(
        belmont, ct(12, 14, 9, 9), [call("call-belmont-1", CallPurpose.QUALIFY, BELMONT, 1)], CALLER
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        PRAIRIE,
        minutes(ct(12, 14, 9, 6), 1),
        [
            extracted(PRAIRIE, "call-prairie-1", k0001_in_stock=AnswerValue.NO),
            ev.SupplierDisqualified(
                supplier_id=PRAIRIE, reason="K0001 out of stock", quote="restock in three weeks"
            ),
        ],
        EXTRACTOR,
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        BELMONT,
        minutes(ct(12, 14, 9, 10), 1),
        [extracted(BELMONT, "call-belmont-1"), ev.SupplierQualified(supplier_id=BELMONT)],
        EXTRACTOR,
    )
    t.run(
        ActivityKind.VERIFY_SUPPLIER,
        BELMONT,
        minutes(ct(12, 14, 9, 12), 1),
        [ev.SupplierVerified(supplier_id=BELMONT)],
        VERIFIER,
    )


def wave_two(t: Trace) -> None:
    start = ct(12, 14, 9, 16)
    halsted = t.request(ActivityKind.PLACE_CALL, HALSTED, start, purpose="QUALIFY")
    lincoln = t.request(ActivityKind.PLACE_CALL, LINCOLN, start, purpose="QUALIFY")
    lakeshore = t.request(ActivityKind.PLACE_CALL, LAKESHORE, start, purpose="QUALIFY")
    voicemail = retry_call("call-halsted-1", CallOutcome.VOICEMAIL, HALSTED, ct(12, 15, 9))
    t.complete(halsted, ct(12, 14, 9, 17), [voicemail], CALLER)
    t.complete(
        lincoln,
        ct(12, 14, 9, 20),
        [call("call-lincoln-1", CallPurpose.QUALIFY, LINCOLN, 1)],
        CALLER,
    )
    t.complete(
        lakeshore,
        ct(12, 14, 9, 24),
        [call("call-lakeshore-1", CallPurpose.QUALIFY, LAKESHORE, 1)],
        CALLER,
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        LINCOLN,
        minutes(ct(12, 14, 9, 21), 1),
        [
            extracted(LINCOLN, "call-lincoln-1", taking_new_medicare_patients=AnswerValue.NO),
            ev.SupplierDisqualified(
                supplier_id=LINCOLN,
                reason="not taking new Medicare patients",
                quote="We're not taking new Medicare patients right now.",
            ),
        ],
        EXTRACTOR,
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        LAKESHORE,
        minutes(ct(12, 14, 9, 25), 1),
        [
            extracted(LAKESHORE, "call-lakeshore-1", delivers_to_patient_zip=AnswerValue.UNKNOWN),
            ev.SupplierNeedsClarification(
                supplier_id=LAKESHORE, fields=(SupplierField.DELIVERS_TO_PATIENT_ZIP,)
            ),
        ],
        EXTRACTOR,
    )


def lakeshore_clarification(t: Trace) -> None:
    t.run(
        ActivityKind.PLACE_CALL,
        LAKESHORE,
        minutes(ct(12, 14, 9, 30), 3),
        [call("call-lakeshore-2", CallPurpose.CLARIFY, LAKESHORE, 2)],
        CALLER,
        purpose="CLARIFY",
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        LAKESHORE,
        minutes(ct(12, 14, 9, 34), 1),
        [
            extracted(LAKESHORE, "call-lakeshore-2", delivers_to_patient_zip=AnswerValue.NO),
            ev.SupplierDisqualified(
                supplier_id=LAKESHORE,
                reason="outside delivery area",
                quote="we don't go north of Diversey",
            ),
        ],
        EXTRACTOR,
    )


def northside_retry_and_commit(t: Trace) -> None:
    t.run(
        ActivityKind.PLACE_CALL,
        NORTHSIDE,
        minutes(ct(12, 14, 11), 4),
        [call("call-northside-2", CallPurpose.QUALIFY, NORTHSIDE, 2)],
        CALLER,
        purpose="QUALIFY",
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        NORTHSIDE,
        minutes(ct(12, 14, 11, 5), 1),
        [extracted(NORTHSIDE, "call-northside-2"), ev.SupplierQualified(supplier_id=NORTHSIDE)],
        EXTRACTOR,
    )
    t.run(
        ActivityKind.VERIFY_SUPPLIER,
        NORTHSIDE,
        minutes(ct(12, 14, 11, 7), 1),
        [ev.SupplierVerified(supplier_id=NORTHSIDE)],
        VERIFIER,
    )
    t.decide(
        ct(12, 14, 11, 10),
        ev.SupplierSelected(
            supplier_id=NORTHSIDE,
            rank_explanation="earliest delivery: 2 business days",
            standby_ids=(BELMONT,),
        ),
        ev.SupplierSkipped(supplier_id=HALSTED, reason=SkipReason.SOURCING_COMPLETE),
    )
    commit(t, NORTHSIDE, ct(12, 14, 11, 15), 1)


def commit(t: Trace, supplier: SupplierId, start: datetime, attempt_no: int) -> None:
    call_id = f"call-{supplier}-commit"
    t.run(
        ActivityKind.PLACE_CALL,
        supplier,
        minutes(start, 5),
        [call(call_id, CallPurpose.COMMIT, supplier, attempt_no)],
        CALLER,
        purpose="COMMIT",
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        supplier,
        minutes(start + timedelta(minutes=6), 1),
        [
            ev.SupplierCommitted(
                supplier_id=supplier,
                confirmation_ref=f"REF-{supplier}",
                promise=SupplierPromise(
                    text="will call the patient to schedule within 1 business day of the order",
                    within_business_days=1,
                ),
                required_docs=("SWO", "chart notes"),
                fax_number="312-555-0111",
            )
        ],
        EXTRACTOR,
    )


def order_requested(t: Trace) -> None:
    t.run(
        ActivityKind.PLACE_CALL,
        PCP,
        minutes(ct(12, 14, 9, 13), 1),
        [call("call-pcp-order", CallPurpose.PCP_ORDER, PCP, 1)],
        CALLER,
        purpose="PCP_ORDER",
    )
    t.run(
        ActivityKind.SEND_FAX,
        PCP,
        minutes(ct(12, 14, 9, 14), 1),
        [ev.OrderRequested(follow_up_due=(ct(12, 16, 9), ct(12, 18, 9), ct(12, 23, 9)))],
        fax="swo",
    )


def order_receipt_confirmed(t: Trace) -> None:
    t.run(
        ActivityKind.PLACE_CALL,
        PCP,
        minutes(ct(12, 15, 10), 3),
        [call("call-pcp-confirm-1", CallPurpose.PCP_CONFIRM, PCP, 1)],
        CALLER,
        purpose="PCP_CONFIRM",
    )
    t.run(
        ActivityKind.SEND_FAX,
        PCP,
        minutes(ct(12, 15, 10, 5), 1),
        [ev.OrderFaxResent(reason="office never received the first fax")],
        fax="swo",
    )
    t.run(
        ActivityKind.PLACE_CALL,
        PCP,
        minutes(ct(12, 15, 10, 30), 3),
        [call("call-pcp-confirm-2", CallPurpose.PCP_CONFIRM, PCP, 2)],
        CALLER,
        purpose="PCP_CONFIRM",
    )
    t.decide(ct(12, 15, 10, 34), ev.OrderReceiptConfirmed(confirmed_by="Maria at the front desk"))


def order_defective_then_valid(t: Trace) -> None:
    t.decide(
        ct(12, 16, 9, 30),
        ev.OrderDocumentReceived(provider_event_id="fax-in-1", document_text="SWO HCPCS K0003"),
    )
    t.run(
        ActivityKind.EXTRACT_ORDER,
        PCP,
        minutes(ct(12, 16, 9, 31), 1),
        [
            ev.OrderExtracted(fields={"hcpcs": "K0003"}, criteria_evidence={}, downgrades=()),
            ev.OrderDefectsFound(defects=(OrderDefect.HCPCS_MISMATCH,), missing_criteria=("B",)),
        ],
        ORDER_EXTRACTOR,
    )
    t.run(
        ActivityKind.PLACE_CALL,
        PCP,
        minutes(ct(12, 16, 10), 4),
        [call("call-pcp-clarify", CallPurpose.PCP_CLARIFY, PCP, 1)],
        CALLER,
        purpose="PCP_CLARIFY",
    )
    t.decide(
        ct(12, 16, 10, 5), ev.OrderCorrectionRequested(round=1, kind=CorrectionKind.CLARIFICATION)
    )
    t.decide(
        ct(12, 18, 9),
        ev.OrderDocumentReceived(provider_event_id="fax-in-2", document_text="SWO HCPCS K0001"),
    )
    t.run(
        ActivityKind.EXTRACT_ORDER,
        PCP,
        minutes(ct(12, 18, 9, 1), 1),
        [
            ev.OrderExtracted(fields={"hcpcs": "K0001"}, criteria_evidence={}, downgrades=()),
            ev.OrderValidated(
                documentation=DocumentationDecision(verified_criteria=tuple("ABCDEF"))
            ),
        ],
        ORDER_EXTRACTOR,
    )


def handoff(t: Trace, supplier: SupplierId, start: datetime) -> None:
    t.run(
        ActivityKind.SEND_FAX,
        supplier,
        minutes(start, 1),
        [ev.HandoffSent(supplier_id=supplier)],
        fax="handoff",
    )
    t.run(
        ActivityKind.PLACE_CALL,
        supplier,
        minutes(start + timedelta(minutes=5), 3),
        [call(f"call-{supplier}-handoff", CallPurpose.HANDOFF_CONFIRM, supplier, 1)],
        CALLER,
        purpose="HANDOFF_CONFIRM",
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        supplier,
        minutes(start + timedelta(minutes=9), 1),
        [ev.HandoffConfirmed(billing_line="K0001 RR KH")],
        EXTRACTOR,
    )


def northside_defaults(t: Trace) -> None:
    handoff(t, NORTHSIDE, ct(12, 18, 10))
    t.decide(
        ct(12, 22, 9),
        ev.SupplierCheckpointMissed(
            supplier_id=NORTHSIDE, checkpoint=Checkpoint.WINDOW_PROPOSED_BY
        ),
    )
    t.run(
        ActivityKind.PLACE_CALL,
        NORTHSIDE,
        minutes(ct(12, 22, 9, 5), 3),
        [call("call-northside-checkin", CallPurpose.CHECK_IN, NORTHSIDE, 1)],
        CALLER,
        purpose="CHECK_IN",
    )
    t.decide(
        ct(12, 23, 9),
        ev.SupplierCheckpointMissed(
            supplier_id=NORTHSIDE, checkpoint=Checkpoint.WINDOW_PROPOSED_BY
        ),
        ev.SupplierDefaulted(supplier_id=NORTHSIDE, reason="missed 2 checkpoints"),
    )


def belmont_fallback(t: Trace) -> None:
    t.run(
        ActivityKind.PLACE_CALL,
        BELMONT,
        minutes(ct(12, 23, 9, 10), 4),
        [call("call-belmont-requalify", CallPurpose.REQUALIFY, BELMONT, 2)],
        CALLER,
        purpose="REQUALIFY",
    )
    t.run(
        ActivityKind.EXTRACT_CALL,
        BELMONT,
        minutes(ct(12, 23, 9, 15), 1),
        [extracted(BELMONT, "call-belmont-requalify"), ev.SupplierQualified(supplier_id=BELMONT)],
        EXTRACTOR,
    )
    t.run(
        ActivityKind.VERIFY_SUPPLIER,
        BELMONT,
        minutes(ct(12, 23, 9, 17), 1),
        [ev.SupplierVerified(supplier_id=BELMONT)],
        VERIFIER,
    )
    t.decide(
        ct(12, 23, 9, 20),
        ev.SupplierSelected(supplier_id=BELMONT, rank_explanation="next standby", standby_ids=()),
    )
    commit(t, BELMONT, ct(12, 23, 9, 25), 1)
    handoff(t, BELMONT, ct(12, 23, 10))
    t.decide(ct(12, 23, 10, 15), ev.DeliveryWindowProposed(window=window(28, 9, 13)))


def patient_confirms_window(t: Trace) -> None:
    t.run(
        ActivityKind.SEND_SMS,
        PATIENT,
        minutes(ct(12, 23, 11), 1),
        [
            ev.PatientMessageSent(
                milestone=Milestone.WINDOW_PROPOSED,
                slots_hash="hash-window",
                text="Your delivery window is {delivery_window}. Does that work?",
                template_fallback=False,
            )
        ],
    )
    t.run(
        ActivityKind.PLACE_CALL,
        PATIENT,
        minutes(ct(12, 24, 11), 6),
        [
            call("call-patient-1", CallPurpose.PATIENT_UPDATE, PATIENT, 1),
            ev.IdentityConfirmed(call_id=CallId("call-patient-1")),
            ev.PatientReplyReceived(text="Yes, that works. What will this cost me?"),
        ],
        CALLER,
        purpose="PATIENT_UPDATE",
    )
    t.run(
        ActivityKind.CLASSIFY_REPLY,
        PATIENT,
        minutes(ct(12, 24, 11, 7), 1),
        [
            ev.PatientReplyClassified(
                intents=(Intent.CONFIRMS, Intent.QUESTION_COST),
                confidence=0.75,
                keyword_override=False,
            )
        ],
        CLASSIFIER,
    )
    t.decide(ct(12, 24, 11, 8), ev.DeliveryScheduled(window=window(28, 9, 13)))
    t.run(
        ActivityKind.SEND_SMS,
        PATIENT,
        minutes(ct(12, 24, 11, 10), 1),
        [
            ev.PatientMessageSent(
                milestone=Milestone.DELIVERY_SCHEDULED,
                slots_hash="hash-cost",
                text="Medicare pays {cost_line}",
                template_fallback=True,
            )
        ],
    )


def delivery_day(t: Trace) -> None:
    t.run(
        ActivityKind.SEND_SMS,
        PATIENT,
        minutes(ct(12, 28, 13, 30), 1),
        [
            ev.PatientMessageSent(
                milestone=Milestone.DELIVERED,
                slots_hash="hash-delivered",
                text="Did your wheelchair arrive?",
                template_fallback=False,
            ),
        ],
    )
    t.decide(ct(12, 28, 14), ev.PatientReplyReceived(text="got it, thank you"))
    t.run(
        ActivityKind.CLASSIFY_REPLY,
        PATIENT,
        minutes(ct(12, 28, 14, 1), 1),
        [
            ev.PatientReplyClassified(
                intents=(Intent.CONFIRMS,), confidence=0.5, keyword_override=False
            )
        ],
        CLASSIFIER,
    )
    t.decide(
        ct(12, 28, 14, 5),
        ev.DeliveryConfirmedByPatient(),
        ev.ProofOfDeliveryReceived(),
        ev.DeliveryCompleted(),
    )


def full_gauntlet_events() -> list[Event]:
    trace = Trace()
    wave_one(trace)
    order_requested(trace)
    wave_two(trace)
    lakeshore_clarification(trace)
    northside_retry_and_commit(trace)
    order_receipt_confirmed(trace)
    order_defective_then_valid(trace)
    northside_defaults(trace)
    belmont_fallback(trace)
    patient_confirms_window(trace)
    delivery_day(trace)
    return trace.events
