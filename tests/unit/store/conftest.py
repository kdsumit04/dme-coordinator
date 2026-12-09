from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dme.domain import events as ev
from dme.domain.models import Actor, ActorKind
from dme.engine.clock import SimulatedClock
from dme.store.event_store import EventStore
from dme.store.jsonl import JsonlEventStore
from dme.store.memory import InMemoryEventStore

START = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)
StoreFactory = Callable[[SimulatedClock], EventStore]


@pytest.fixture(params=["memory", "jsonl"])
def store_factory(request: pytest.FixtureRequest, tmp_path: Path) -> StoreFactory:
    def build(clock: SimulatedClock) -> EventStore:
        if request.param == "memory":
            return InMemoryEventStore(clock)
        return JsonlEventStore(tmp_path, clock)

    return build


@pytest.fixture
def clock() -> SimulatedClock:
    return SimulatedClock(START)


@pytest.fixture
def store(store_factory: StoreFactory, clock: SimulatedClock) -> EventStore:
    return store_factory(clock)


def suspended_event() -> ev.NewEvent:
    return ev.NewEvent(
        payload=ev.CaseSuspended(), occurred_at=START, actor=Actor(kind=ActorKind.ENGINE)
    )
