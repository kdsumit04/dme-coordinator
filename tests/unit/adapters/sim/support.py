from pathlib import Path
from typing import Any

import yaml

from dme.adapters.sim.personas import PersonaTurn
from dme.adapters.sim.world import ScenarioSpec, SimWorld
from dme.domain.ids import ActivityKey, CallId, CaseId
from dme.domain.models import CallPurpose
from dme.llm.roles import LlmRole
from dme.llm.scripted import ScriptedLlm, ScriptKey
from dme.ports.telephony import DialRequest

HAPPY_PATH = Path("scenarios/happy_path.yaml")
NORTHSIDE = "northside-careplus-equipment"
CASE_ID = CaseId("case-1")
CALL_ID = CallId("call-1")
PCP_NUMBER = "(312) 555-0198"
CASE_REF = "MM-0K3Q7Z"


def raw_scenario(repo_root: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((repo_root / HAPPY_PATH).read_text(encoding="utf-8"))
    return loaded


def world_with_attempts(repo_root: Path, attempts: list[dict[str, Any]]) -> SimWorld:
    return world_with_card_fields(repo_root, attempts=attempts)


def world_with_card_fields(repo_root: Path, **fields: Any) -> SimWorld:
    raw = raw_scenario(repo_root)
    raw["suppliers"][NORTHSIDE].update(fields)
    return SimWorld(ScenarioSpec.model_validate(raw))


class CollectingSink:
    def __init__(self) -> None:
        self.delivered: list[Any] = []

    async def deliver(self, item: Any) -> None:
        self.delivered.append(item)


class FlakySink(CollectingSink):
    def __init__(self) -> None:
        super().__init__()
        self._failures_left = 1

    async def deliver(self, item: Any) -> None:
        if self._failures_left > 0:
            self._failures_left -= 1
            raise ConnectionError("sink down")
        await super().deliver(item)


def dial_request(
    attempt_no: int = 1,
    counterparty_id: str = NORTHSIDE,
    purpose: CallPurpose = CallPurpose.QUALIFY,
) -> DialRequest:
    return DialRequest(
        case_id=CASE_ID,
        call_id=CALL_ID,
        activity_key=ActivityKey(f"{CASE_ID}:place_call:{counterparty_id}:{attempt_no}"),
        case_ref=CASE_REF,
        counterparty_id=counterparty_id,
        phone="(773) 555-0288",
        purpose=purpose,
        attempt_no=attempt_no,
    )


def persona_script(*turns: PersonaTurn) -> ScriptedLlm:
    return ScriptedLlm(
        {
            ScriptKey(CALL_ID, LlmRole.SIM_COUNTERPARTY, index): turn
            for index, turn in enumerate(turns)
        }
    )
