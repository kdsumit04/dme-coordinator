import pytest

from dme.cli.compose import Run
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import ActivityKind, CallPurpose
from dme.engine.activities import ActivityExecutor, ActivityOutput, ActivityRequest
from dme.engine.recovery import PROCESS_RESTART, recover
from tests.integration.scenario_support import NORTHSIDE, calls_to, open_scenario, payloads

EXISTING_REFERRAL_CHECK = "already hold referral"
PLACEMENT_REQUEST = "please place referral"
FIRST_QUESTION_TURN = 3


class KilledProcess(BaseException):
    pass


class DiesAfterCommitCall:
    def __init__(self, inner: ActivityExecutor) -> None:
        self._inner = inner

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        output = await self._inner(request)
        if request.input.get("purpose") == CallPurpose.COMMIT.value:
            raise KilledProcess
        return output


async def test_crash_mid_commit_recommits_by_case_ref_and_places_one_referral() -> None:
    run = await open_scenario("crash_mid_commit")
    dying = Run(
        run.parts,
        {
            **run.executors,
            ActivityKind.PLACE_CALL: DiesAfterCommitCall(run.executors[ActivityKind.PLACE_CALL]),
        },
    )
    with pytest.raises(KilledProcess):
        await dying.run()
    world = run.parts.world
    case_ref = run.state().case_ref
    held = world.held_referral(NORTHSIDE, case_ref)
    assert held is not None
    assert payloads(run, ev.SupplierCommitted) == []

    survivor = run.restart()
    await recover(survivor.engine_deps, survivor.case_id)
    await survivor.run()

    assert [a.reason for a in payloads(survivor, ev.ActivityAbandoned)] == [PROCESS_RESTART]
    assert payloads(survivor, ev.ReferralPossiblyPlaced) == [
        ev.ReferralPossiblyPlaced(supplier_id=SupplierId(NORTHSIDE))
    ]
    second_commit = calls_to(survivor, NORTHSIDE, CallPurpose.COMMIT)[0]
    agent_lines = [t.text for t in second_commit.transcript if t.speaker.value == "AGENT"]
    assert EXISTING_REFERRAL_CHECK in agent_lines[1]
    assert not [line for line in agent_lines if PLACEMENT_REQUEST in line]
    committed = payloads(survivor, ev.SupplierCommitted)
    assert [c.confirmation_ref for c in committed] == [held.confirmation]
    assert world.referrals == {(NORTHSIDE, case_ref): [held.confirmation]}
