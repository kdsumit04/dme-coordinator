from datetime import timedelta
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from dme.adapters.sim.messaging_sim import SimMessaging
from dme.adapters.sim.world import ScenarioSpec, SimWorld
from dme.engine.clock import SimulatedClock
from dme.errors import ProviderError, ProviderErrorKind
from dme.ports.messaging import InboundSms, OutboundSms
from tests.unit.adapters.sim.support import CollectingSink, FlakySink, raw_scenario

PATIENT_NUMBER = "(773) 555-0100"
REPLY_DELAY = timedelta(minutes=30)


def _sms(key: str, text: str = "Your window is Friday.") -> OutboundSms:
    return OutboundSms(idempotency_key=key, to_number=PATIENT_NUMBER, text=text)


def _world(repo_root: Path, replies: list[dict[str, object]], failures: list[int]) -> SimWorld:
    raw = raw_scenario(repo_root)
    raw["patient"]["replies"] = replies
    raw["patient"]["outbound_failures"] = failures
    return SimWorld(ScenarioSpec.model_validate(raw))


def _sim(
    repo_root: Path,
    replies: list[dict[str, object]] | None = None,
    failures: list[int] | None = None,
) -> tuple[SimMessaging, SimulatedClock]:
    default = [{"after_outbound_sms": 1, "delay_minutes": 30, "text": "Yes, that works."}]
    world = _world(repo_root, replies or default, failures or [])
    clock = SimulatedClock(world.spec.start)
    return SimMessaging(world, clock), clock


async def test_sms_with_the_same_key_is_deduped(repo_root: Path) -> None:
    sim, clock = _sim(repo_root)
    first = await sim.send_sms(_sms("c:send_sms:patient:0"))
    clock.advance(timedelta(minutes=3))
    again = await sim.send_sms(_sms("c:send_sms:patient:0"))
    assert again == first
    assert list(sim.ledger) == ["c:send_sms:patient:0"]
    second = await sim.send_sms(_sms("c:send_sms:patient:1"))
    assert second.receipt_id == "sim-sms-2"
    assert len(sim.ledger) == 2


async def test_reused_key_with_a_different_body_is_bad_request(repo_root: Path) -> None:
    sim, _ = _sim(repo_root)
    await sim.send_sms(_sms("k1"))
    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await sim.send_sms(_sms("k1", text="different"))
    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
    assert [(log["provider"], log["kind"]) for log in logs] == [("sim_sms", "BAD_REQUEST")]


async def test_injected_failure_then_retry_with_the_same_key_succeeds(repo_root: Path) -> None:
    sim, _ = _sim(repo_root, failures=[1])
    with pytest.raises(ProviderError) as raised:
        await sim.send_sms(_sms("k1"))
    assert raised.value.kind is ProviderErrorKind.UPSTREAM_5XX
    assert (await sim.send_sms(_sms("k1"))).receipt_id == "sim-sms-1"


async def test_reply_is_released_once_after_the_first_outbound_sms(repo_root: Path) -> None:
    sim, clock = _sim(repo_root)
    assert sim.next_reply_at() is None
    await sim.send_sms(_sms("k1"))
    await sim.send_sms(_sms("k1"))
    sent_at = clock.now()
    assert sim.next_reply_at() == sent_at + REPLY_DELAY
    assert sim.pending_replies(sent_at + REPLY_DELAY - timedelta(seconds=1)) == ()
    expected = InboundSms(
        provider_event_id="sim-sms-in:0",
        from_number=PATIENT_NUMBER,
        text="Yes, that works.",
        received_at=sent_at + REPLY_DELAY,
    )
    assert sim.pending_replies(sent_at + REPLY_DELAY) == (expected,)
    sink = CollectingSink()
    await sim.deliver_due(sent_at + REPLY_DELAY, sink)
    await sim.deliver_due(sent_at + timedelta(days=2), sink)
    assert sink.delivered == [expected]
    assert sim.next_reply_at() is None


async def test_reply_armed_on_the_second_distinct_send(repo_root: Path) -> None:
    replies = [{"after_outbound_sms": 2, "delay_minutes": 5, "text": "Second."}]
    sim, clock = _sim(repo_root, replies=replies)
    await sim.send_sms(_sms("k1"))
    await sim.send_sms(_sms("k1"))
    assert sim.next_reply_at() is None
    clock.advance(timedelta(minutes=10))
    await sim.send_sms(_sms("k2"))
    assert sim.next_reply_at() == clock.now() + timedelta(minutes=5)


async def test_a_failing_sink_leaves_the_reply_pending(repo_root: Path) -> None:
    sim, clock = _sim(repo_root)
    await sim.send_sms(_sms("k1"))
    clock.advance(REPLY_DELAY)
    sink = FlakySink()
    with pytest.raises(ConnectionError):
        await sim.deliver_due(clock.now(), sink)
    assert len(sim.pending_replies(clock.now())) == 1
    await sim.deliver_due(clock.now(), sink)
    await sim.deliver_due(clock.now(), sink)
    assert [sms.provider_event_id for sms in sink.delivered] == ["sim-sms-in:0"]
