from datetime import datetime, timedelta

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CallId, SupplierId
from dme.domain.models import (
    HARD_FIELDS,
    ActivityKind,
    Answer,
    AnswerValue,
    CallOutcome,
    CallPurpose,
    SupplierField,
)
from dme.domain.state import CaseState
from dme.policy.geo import SupplierCandidate
from dme.policy.sourcing import SourcingWorkstream, call_id_for
from tests.unit.engine.support import StateBuilder, ct

NOW = ct(12, 14, 11)
EARLIER = ct(12, 14, 9)
IDS = tuple(SupplierId(f"s{n}") for n in range(1, 7))
CANDIDATES = tuple(
    SupplierCandidate(supplier_id=sid, name=f"Supplier {n}", phone=f"555-010{n}", distance_miles=n)
    for n, sid in enumerate(IDS, start=1)
)
S1, S2, S3, S4, S5, S6 = IDS


def tune_sourcing(cfg: PolicyConfig, **overrides: int) -> PolicyConfig:
    return cfg.model_copy(update={"sourcing": cfg.sourcing.model_copy(update=overrides)})


def tune_selection(cfg: PolicyConfig, **overrides: int) -> PolicyConfig:
    return cfg.model_copy(update={"selection": cfg.selection.model_copy(update=overrides)})


def answers(
    delivery_days: int | None = None, **overrides: AnswerValue
) -> dict[SupplierField, Answer]:
    values = {field: AnswerValue.YES for field in HARD_FIELDS}
    values.update({SupplierField(name): value for name, value in overrides.items()})
    found = {
        field: Answer(value=value, evidence_quote=f"quote {field.value}", evidence_turn=1)
        for field, value in values.items()
    }
    if delivery_days is not None:
        found[SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS] = Answer(
            value=AnswerValue.YES, detail=f"{delivery_days} business days"
        )
    return found


class Floor(StateBuilder):
    def phone_of(self, supplier: SupplierId) -> str:
        return next(c.phone for c in CANDIDATES if c.supplier_id == supplier)

    def dial(
        self,
        supplier: SupplierId,
        at: datetime,
        purpose: CallPurpose = CallPurpose.QUALIFY,
        attempt_no: int = 1,
    ) -> ActivityKey:
        return self.request(
            ActivityKind.PLACE_CALL,
            supplier,
            at,
            purpose=purpose.value,
            attempt_no=attempt_no,
            fields=[],
            phone=self.phone_of(supplier),
        )

    def hang_up(
        self,
        key: ActivityKey,
        supplier: SupplierId,
        at: datetime,
        purpose: CallPurpose = CallPurpose.QUALIFY,
        attempt_no: int = 1,
        outcome: CallOutcome = CallOutcome.CONNECTED_COMPLETE,
        retry_at: datetime | None = None,
    ) -> None:
        completed = ev.CallCompleted(
            call_id=call_id_for(key),
            purpose=purpose,
            counterparty_id=supplier,
            attempt_no=attempt_no,
            outcome=outcome,
            transcript=(),
            retry_not_before=retry_at,
        )
        self.add(completed, at)
        self.complete(key, at)

    def in_call(self, supplier: SupplierId, at: datetime = EARLIER) -> ActivityKey:
        return self.dial(supplier, at)

    def called(
        self,
        supplier: SupplierId,
        at: datetime = EARLIER,
        purpose: CallPurpose = CallPurpose.QUALIFY,
        attempt_no: int = 1,
    ) -> ActivityKey:
        key = self.dial(supplier, at, purpose, attempt_no)
        self.hang_up(key, supplier, at + timedelta(minutes=1), purpose, attempt_no)
        return key

    def extract(self, supplier: SupplierId, at: datetime, *payloads: ev.EventPayload) -> None:
        key = self.request(ActivityKind.EXTRACT_CALL, supplier, at, call_id="call")
        for payload in payloads:
            self.add(payload, at)
        self.complete(key, at)

    def extracted(
        self, supplier: SupplierId, found: dict[SupplierField, Answer]
    ) -> ev.SupplierAnswersExtracted:
        return ev.SupplierAnswersExtracted(
            supplier_id=supplier,
            call_id=CallId(f"call-{supplier}-0"),
            answers=found,
            downgrades=(),
        )

    def disqualified(self, supplier: SupplierId, at: datetime = EARLIER) -> None:
        self.called(supplier, at)
        found = answers(k0001_in_stock=AnswerValue.NO)
        self.extract(
            supplier,
            at + timedelta(minutes=2),
            self.extracted(supplier, found),
            ev.SupplierDisqualified(supplier_id=supplier, reason="no stock", quote="none"),
        )

    def qualified(self, supplier: SupplierId, at: datetime = EARLIER, days: int | None = 2) -> None:
        self.called(supplier, at)
        self.extract(
            supplier,
            at + timedelta(minutes=2),
            self.extracted(supplier, answers(delivery_days=days)),
            ev.SupplierQualified(supplier_id=supplier),
        )

    def verified(self, supplier: SupplierId, at: datetime = EARLIER, days: int | None = 2) -> None:
        self.qualified(supplier, at, days)
        key = self.request(ActivityKind.VERIFY_SUPPLIER, supplier, at + timedelta(minutes=3))
        self.add(ev.SupplierVerified(supplier_id=supplier), at + timedelta(minutes=4))
        self.complete(key, at + timedelta(minutes=4))

    def retrying(self, supplier: SupplierId, retry_at: datetime, at: datetime = EARLIER) -> None:
        key = self.dial(supplier, at)
        self.hang_up(
            key,
            supplier,
            at + timedelta(minutes=1),
            outcome=CallOutcome.NO_ANSWER,
            retry_at=retry_at,
        )

    def unreachable(self, supplier: SupplierId, at: datetime = EARLIER) -> None:
        key = self.dial(supplier, at)
        self.hang_up(key, supplier, at + timedelta(minutes=1), outcome=CallOutcome.NO_ANSWER)
        self.add(ev.SupplierUnreachable(supplier_id=supplier), at + timedelta(minutes=1))

    def needs_clarification(self, supplier: SupplierId, at: datetime = EARLIER) -> None:
        self.called(supplier, at)
        found = answers(delivers_to_patient_zip=AnswerValue.UNKNOWN)
        self.extract(
            supplier,
            at + timedelta(minutes=2),
            self.extracted(supplier, found),
            ev.SupplierNeedsClarification(
                supplier_id=supplier, fields=(SupplierField.DELIVERS_TO_PATIENT_ZIP,)
            ),
        )


def reconcile(state: CaseState, cfg: PolicyConfig, now: datetime = NOW) -> list[ev.Command]:
    return SourcingWorkstream(CANDIDATES).reconcile(state, now, cfg)


def targets(commands: list[ev.Command], kind: ActivityKind) -> list[str]:
    return [c.target_id for c in commands if isinstance(c, ev.StartActivity) and c.kind is kind]
