from dme.adapters.sim.fax_sim import SimFax
from dme.domain import events as ev
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.engine.clock import Clock
from dme.policy.outbound import FaxJob, SmsJob
from dme.ports.fax import FaxPort, InboundFax, OutboundFax
from dme.ports.messaging import MessagingPort, OutboundSms


class _InboxCollector:
    def __init__(self) -> None:
        self.faxes: list[InboundFax] = []

    async def deliver(self, fax: InboundFax) -> None:
        self.faxes.append(fax)


class SendFaxExecutor:
    def __init__(self, fax: FaxPort) -> None:
        self._fax = fax

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        job = FaxJob.model_validate(dict(request.input))
        outbound = OutboundFax(
            idempotency_key=request.key,
            to_number=job.to_number,
            case_ref=request.case_ref,
            document_text=job.document_text,
        )
        await self._fax.send(outbound)
        return ActivityOutput((job.on_sent,))


class SendSmsExecutor:
    def __init__(self, messaging: MessagingPort) -> None:
        self._messaging = messaging

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        job = SmsJob.model_validate(dict(request.input))
        outbound = OutboundSms(
            idempotency_key=request.key, to_number=job.to_number, text=job.on_sent.text
        )
        await self._messaging.send_sms(outbound)
        return ActivityOutput((job.on_sent,))


class ReceiveOrderExecutor:
    def __init__(self, inbox: SimFax, clock: Clock) -> None:
        self._inbox = inbox
        self._clock = clock

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        collector = _InboxCollector()
        await self._inbox.deliver_due(self._clock.now(), collector)
        # one document per check: RECEIVED cannot follow RECEIVED
        newest = collector.faxes[-1:]
        return ActivityOutput(
            tuple(
                ev.OrderDocumentReceived(
                    provider_event_id=fax.provider_event_id, document_text=fax.document_text
                )
                for fax in newest
            )
        )
