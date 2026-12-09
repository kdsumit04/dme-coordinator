from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId, SupplierId
from dme.domain.models import ActivityKind, CallPurpose
from dme.domain.state import CaseState, in_flight
from dme.engine.case_engine import CaseEngine, EngineDeps, new_event

PROCESS_RESTART = "process_restart"


def _is_commit_call(state: CaseState, key: ActivityKey) -> bool:
    return state.activities[key].input.get("purpose") == CallPurpose.COMMIT


def _abandon_payloads(state: CaseState, key: ActivityKey) -> list[ev.EventPayload]:
    payloads: list[ev.EventPayload] = [
        ev.ActivityAbandoned(activity_key=key, reason=PROCESS_RESTART)
    ]
    if _is_commit_call(state, key):
        payloads.append(
            ev.ReferralPossiblyPlaced(supplier_id=SupplierId(state.activities[key].target_id))
        )
    return payloads


def _abandoned_calls(state: CaseState) -> list[ActivityKey]:
    return [
        key for key in in_flight(state) if state.activities[key].kind is ActivityKind.PLACE_CALL
    ]


async def _abandon_in_flight_calls(engine: CaseEngine, case_id: CaseId) -> None:
    def decide(state: CaseState) -> list[ev.NewEvent]:
        now = engine.now()
        return [
            new_event(payload, now, key)
            for key in _abandoned_calls(state)
            for payload in _abandon_payloads(state, key)
        ]

    await engine.commit(case_id, decide)


async def recover(deps: EngineDeps, case_id: CaseId) -> None:
    engine = CaseEngine(deps)
    await _abandon_in_flight_calls(engine, case_id)
    await engine.redrive_in_flight(case_id)
