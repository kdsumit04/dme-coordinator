from typing import Protocol

from dme.domain.models import DomainModel, UtcDatetime


class OutboundSms(DomainModel):
    idempotency_key: str
    to_number: str
    text: str


class SmsReceipt(DomainModel):
    receipt_id: str
    idempotency_key: str
    sent_at: UtcDatetime


class InboundSms(DomainModel):
    provider_event_id: str
    from_number: str
    text: str
    received_at: UtcDatetime


class MessagingPort(Protocol):
    async def send_sms(self, message: OutboundSms) -> SmsReceipt: ...


class InboundSmsSink(Protocol):
    async def deliver(self, sms: InboundSms) -> None: ...
