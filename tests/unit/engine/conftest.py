from pathlib import Path

import pytest

from dme.engine.clock import SimulatedClock
from dme.store.event_store import EventStore
from dme.store.jsonl import JsonlEventStore
from dme.store.memory import InMemoryEventStore
from tests.unit.engine.support import OPENED_AT, ct

CHRISTMAS_EVE = ct(12, 24, 16, 0)


@pytest.fixture
def clock() -> SimulatedClock:
    return SimulatedClock(OPENED_AT)


@pytest.fixture(params=["memory", "jsonl"])
def store(request: pytest.FixtureRequest, clock: SimulatedClock, tmp_path: Path) -> EventStore:
    if request.param == "memory":
        return InMemoryEventStore(clock)
    return JsonlEventStore(tmp_path, clock)


@pytest.fixture(params=["memory", "jsonl"])
def store_at_christmas(
    request: pytest.FixtureRequest, tmp_path: Path
) -> tuple[EventStore, SimulatedClock]:
    clock = SimulatedClock(CHRISTMAS_EVE)
    if request.param == "memory":
        return InMemoryEventStore(clock), clock
    return JsonlEventStore(tmp_path, clock), clock
