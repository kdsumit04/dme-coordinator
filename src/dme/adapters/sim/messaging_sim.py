from collections.abc import Mapping

from dme.adapters.sim.world import Release, SimWorld
from dme.domain.models import UtcDatetime
from dme.engine.clock import Clock
from dme.ports.messaging import InboundSms, InboundSmsSink, OutboundSms, SmsReceipt

RECEIPT_ID_PREFIX = "sim-sms-"
INBOUND_ID_FORMAT = "sim-sms-in:{index}"


class SimMessaging:
    def __init__(self, world: SimWorld, clock: Clock) -> None:
        self._replies = world.spec.patient.replies
        self._state = world.sms
        self._clock = clock

    @property
    def ledger(self) -> Mapping[str, SmsReceipt]:
        return self._state.ledger.receipts

    async def send_sms(self, message: OutboundSms) -> SmsReceipt:
        ledger = self._state.ledger
        fingerprint = (message.to_number, message.text)
        existing = ledger.lookup(message.idempotency_key, fingerprint)
        if existing is not None:
            return existing
        ledger.begin_send()
        receipt = SmsReceipt(
            receipt_id=f"{RECEIPT_ID_PREFIX}{len(ledger) + 1}",
            idempotency_key=message.idempotency_key,
            sent_at=self._clock.now(),
        )
        ledger.add(message.idempotency_key, fingerprint, receipt)
        self._state.schedule.on_send(self._state.next_ordinal(), receipt.sent_at, message.to_number)
        return receipt

    def pending_replies(self, now: UtcDatetime) -> tuple[InboundSms, ...]:
        return tuple(self._reply(release) for release in self._state.schedule.pending(now))

    async def deliver_due(self, now: UtcDatetime, sink: InboundSmsSink) -> None:
        for release in self._state.schedule.pending(now):
            await sink.deliver(self._reply(release))
            self._state.schedule.mark_released(release.index)

    def next_reply_at(self) -> UtcDatetime | None:
        return self._state.schedule.next_due()

    def _reply(self, release: Release[str]) -> InboundSms:
        return InboundSms(
            provider_event_id=INBOUND_ID_FORMAT.format(index=release.index),
            from_number=release.source,
            text=self._replies[release.index].text,
            received_at=release.due_at,
        )
