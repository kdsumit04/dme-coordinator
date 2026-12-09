from collections.abc import Mapping

from dme.adapters.sim.world import Release, SimWorld
from dme.domain.models import UtcDatetime
from dme.engine.clock import Clock
from dme.policy.phi import digits_of
from dme.ports.fax import FaxReceipt, InboundFax, InboundFaxSink, OutboundFax

RECEIPT_ID_PREFIX = "sim-fax-"
INBOUND_ID_FORMAT = "sim-fax-in:{case_ref}:{index}"


class SimFax:
    def __init__(self, world: SimWorld, clock: Clock) -> None:
        self._pcp = world.spec.pcp
        self._state = world.fax
        self._clock = clock

    @property
    def ledger(self) -> Mapping[str, FaxReceipt]:
        return self._state.ledger.receipts

    async def send(self, fax: OutboundFax) -> FaxReceipt:
        ledger = self._state.ledger
        fingerprint = (fax.to_number, fax.document_text)
        existing = ledger.lookup(fax.idempotency_key, fingerprint)
        if existing is not None:
            return existing
        ledger.begin_send()
        receipt = FaxReceipt(
            receipt_id=f"{RECEIPT_ID_PREFIX}{len(ledger) + 1}",
            idempotency_key=fax.idempotency_key,
            sent_at=self._clock.now(),
        )
        ledger.add(fax.idempotency_key, fingerprint, receipt)
        if digits_of(fax.to_number) == digits_of(self._pcp.card.fax_number):
            ordinal = self._state.next_ordinal()
            self._state.schedule.on_send(ordinal, receipt.sent_at, fax.case_ref)
        return receipt

    def pending_inbound(self, now: UtcDatetime) -> tuple[InboundFax, ...]:
        return tuple(self._inbound(release) for release in self._state.schedule.pending(now))

    async def deliver_due(self, now: UtcDatetime, sink: InboundFaxSink) -> None:
        for release in self._state.schedule.pending(now):
            await sink.deliver(self._inbound(release))
            self._state.schedule.mark_released(release.index)

    def next_inbound_at(self) -> UtcDatetime | None:
        return self._state.schedule.next_due()

    def _inbound(self, release: Release[str]) -> InboundFax:
        return InboundFax(
            provider_event_id=INBOUND_ID_FORMAT.format(
                case_ref=release.source, index=release.index
            ),
            case_ref=release.source,
            document_text=self._pcp.documents[release.index].document_text,
            received_at=release.due_at,
        )
