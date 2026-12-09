from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from dme.adapters.sim.fax_sim import SimFax
from dme.adapters.sim.world import ScenarioSpec, SimWorld
from dme.engine.clock import SimulatedClock
from dme.errors import ProviderError, ProviderErrorKind
from dme.ports.fax import InboundFax, OutboundFax
from tests.unit.adapters.sim.support import (
    CASE_REF,
    PCP_NUMBER,
    CollectingSink,
    FlakySink,
    raw_scenario,
)

DELAY = timedelta(minutes=1440)


def _fax(key: str, to_number: str = PCP_NUMBER, body: str = "order request") -> OutboundFax:
    return OutboundFax(
        idempotency_key=key, to_number=to_number, case_ref=CASE_REF, document_text=body
    )


def _world(
    repo_root: Path,
    extra_documents: Sequence[dict[str, object]] = (),
    failures: Sequence[int] = (),
) -> SimWorld:
    raw = raw_scenario(repo_root)
    raw["pcp"]["documents"].extend(extra_documents)
    raw["pcp"]["outbound_failures"] = list(failures)
    return SimWorld(ScenarioSpec.model_validate(raw))


def _sim(world: SimWorld) -> tuple[SimFax, SimulatedClock]:
    clock = SimulatedClock(world.spec.start)
    return SimFax(world, clock), clock


async def test_t4_5_same_key_returns_the_original_receipt_and_new_key_adds_one(
    repo_root: Path,
) -> None:
    sim, clock = _sim(_world(repo_root))
    started = clock.now()
    first = await sim.send(_fax("case-1:send_fax:pcp:0"))
    clock.advance(timedelta(minutes=5))
    again = await sim.send(_fax("case-1:send_fax:pcp:0"))
    assert again == first
    assert again.sent_at == started
    assert list(sim.ledger) == ["case-1:send_fax:pcp:0"]
    other = await sim.send(_fax("case-1:send_fax:pcp:1"))
    assert other != first
    assert (first.receipt_id, other.receipt_id) == ("sim-fax-1", "sim-fax-2")
    assert list(sim.ledger) == ["case-1:send_fax:pcp:0", "case-1:send_fax:pcp:1"]


@pytest.mark.parametrize(
    "conflicting", [_fax("k1", to_number="(312) 555-9999"), _fax("k1", body="other body")]
)
async def test_reused_key_with_different_destination_or_body_is_bad_request(
    repo_root: Path, conflicting: OutboundFax
) -> None:
    sim, _ = _sim(_world(repo_root))
    await sim.send(_fax("k1"))
    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await sim.send(conflicting)
    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
    assert [(log["provider"], log["operation"], log["kind"]) for log in logs] == [
        ("sim_fax", "send", "BAD_REQUEST")
    ]
    assert list(sim.ledger) == ["k1"]


async def test_injected_failure_raises_5xx_then_retry_with_the_same_key_succeeds(
    repo_root: Path,
) -> None:
    sim, _ = _sim(_world(repo_root, failures=[1]))
    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await sim.send(_fax("k1"))
    assert raised.value.kind is ProviderErrorKind.UPSTREAM_5XX
    assert len(logs) == 1
    assert list(sim.ledger) == []
    receipt = await sim.send(_fax("k1"))
    assert receipt.receipt_id == "sim-fax-1"
    assert list(sim.ledger) == ["k1"]


async def test_ledger_and_release_state_survive_a_rebuilt_port(repo_root: Path) -> None:
    world = _world(repo_root)
    first_port, clock = _sim(world)
    receipt = await first_port.send(_fax("k1"))
    rebuilt = SimFax(world, clock)
    assert await rebuilt.send(_fax("k1")) == receipt
    assert list(rebuilt.ledger) == ["k1"]
    assert rebuilt.next_inbound_at() == receipt.sent_at + DELAY


async def test_inbound_is_armed_by_digits_only_fax_number_comparison(repo_root: Path) -> None:
    sim, clock = _sim(_world(repo_root))
    await sim.send(_fax("k1", to_number="312-555-0198"))
    assert sim.next_inbound_at() == clock.now() + DELAY


async def test_pending_is_a_pure_query_and_deliver_due_releases_exactly_once(
    repo_root: Path,
) -> None:
    world = _world(repo_root)
    sim, clock = _sim(world)
    await sim.send(_fax("k1"))
    sent_at = clock.now()
    assert sim.next_inbound_at() == sent_at + DELAY
    assert sim.pending_inbound(sent_at + DELAY - timedelta(seconds=1)) == ()
    expected = InboundFax(
        provider_event_id=f"sim-fax-in:{CASE_REF}:0",
        case_ref=CASE_REF,
        document_text=world.spec.pcp.documents[0].document_text,
        received_at=sent_at + DELAY,
    )
    assert sim.pending_inbound(sent_at + DELAY) == (expected,)
    assert sim.pending_inbound(sent_at + DELAY) == (expected,)
    sink = CollectingSink()
    await sim.deliver_due(sent_at + DELAY, sink)
    await sim.deliver_due(sent_at + 10 * DELAY, sink)
    assert sink.delivered == [expected]
    assert sim.pending_inbound(sent_at + 10 * DELAY) == ()
    assert sim.next_inbound_at() is None


async def test_a_failing_sink_leaves_the_document_pending_until_delivery_succeeds(
    repo_root: Path,
) -> None:
    sim, clock = _sim(_world(repo_root))
    await sim.send(_fax("k1"))
    clock.advance(DELAY)
    sink = FlakySink()
    with pytest.raises(ConnectionError):
        await sim.deliver_due(clock.now(), sink)
    assert len(sim.pending_inbound(clock.now())) == 1
    await sim.deliver_due(clock.now(), sink)
    await sim.deliver_due(clock.now(), sink)
    assert [fax.provider_event_id for fax in sink.delivered] == [f"sim-fax-in:{CASE_REF}:0"]


async def test_two_documents_release_in_order_and_resends_do_not_arm_more(
    repo_root: Path,
) -> None:
    second = {"after_outbound_fax": 2, "delay_minutes": 60, "document_text": "corrected"}
    world = _world(repo_root, [second])
    sim, clock = _sim(world)
    await sim.send(_fax("k1"))
    await sim.send(_fax("k1"))
    await sim.send(_fax("elsewhere", to_number="(312) 555-0000"))
    assert sim.next_inbound_at() == clock.now() + DELAY
    clock.advance(timedelta(minutes=10))
    await sim.send(_fax("k2"))
    assert sim.next_inbound_at() == clock.now() + timedelta(minutes=60)
    sink = CollectingSink()
    await sim.deliver_due(clock.now() + 2 * DELAY, sink)
    assert [fax.document_text for fax in sink.delivered] == [
        "corrected",
        world.spec.pcp.documents[0].document_text,
    ]
