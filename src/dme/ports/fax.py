from typing import Protocol

from dme.domain.models import DomainModel, UtcDatetime


class OutboundFax(DomainModel):
    idempotency_key: str
    to_number: str
    case_ref: str
    document_text: str


class FaxReceipt(DomainModel):
    receipt_id: str
    idempotency_key: str
    sent_at: UtcDatetime


class InboundFax(DomainModel):
    provider_event_id: str
    case_ref: str
    document_text: str
    received_at: UtcDatetime


class FaxPort(Protocol):
    async def send(self, fax: OutboundFax) -> FaxReceipt: ...


class InboundFaxSink(Protocol):
    async def deliver(self, fax: InboundFax) -> None: ...
