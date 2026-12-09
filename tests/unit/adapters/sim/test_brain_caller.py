from pathlib import Path

from dme.adapters.sim.brain import ScenarioBrain
from dme.adapters.sim.world import load_scenario
from dme.agents.caller import CALLER_TOOLS, render_turn_message
from dme.domain.models import CallPurpose, SupplierField
from dme.llm.client import ChatMessage, LlmContext
from dme.llm.roles import LlmRole
from tests.unit.adapters.sim.support import CASE_ID, NORTHSIDE
from tests.unit.agents.support import plan_for
from tests.unit.engine.support import load_test_policy

BELMONT = "belmont-medical-equipment"
STOCK = SupplierField.K0001_IN_STOCK
ZIP_CODE = SupplierField.DELIVERS_TO_PATIENT_ZIP


async def choose(
    repo_root: Path,
    scenario: str,
    supplier: str,
    purpose: CallPurpose,
    log: list[str],
    asked: set[SupplierField] | None = None,
) -> tuple[str, dict[str, object]]:
    brain = ScenarioBrain(load_scenario(repo_root / "scenarios" / f"{scenario}.yaml"))
    plan = plan_for(purpose, load_test_policy().call, tuple(SupplierField))
    text = render_turn_message(plan, log, asked or set())
    ctx = LlmContext(CASE_ID, LlmRole.CALLER, f"{CASE_ID}:place_call:{supplier}:1", 0)
    result = await brain.converse(ctx, (ChatMessage("user", text),), CALLER_TOOLS)
    call = result.tool_calls[0]
    return call.name, call.input


async def test_a_pending_ivr_menu_is_answered_with_the_cards_digits(repo_root: Path) -> None:
    menu = (
        "Thank you for calling Belmont Medical Equipment. "
        "For billing press 1. For orders press 2. For the pharmacy press 3."
    )

    name, arguments = await choose(
        repo_root, "ivr_and_hold", BELMONT, CallPurpose.QUALIFY, [f"[IVR MENU] {menu}"]
    )

    assert (name, arguments) == ("press_digits", {"digits": "2"})


async def test_hold_is_waited_out(repo_root: Path) -> None:
    name, _ = await choose(repo_root, "ivr_and_hold", BELMONT, CallPurpose.QUALIFY, ["[ON HOLD]"])

    assert name == "wait_on_hold"


async def test_one_field_is_asked_per_say(repo_root: Path) -> None:
    log = ["COUNTERPARTY: Front desk.", "AGENT: Hi, automated assistant."]

    name, arguments = await choose(repo_root, "happy_path", NORTHSIDE, CallPurpose.QUALIFY, log)

    assert name == "say"
    assert arguments["asks"] == ["accepts_medicare_assignment"]


async def test_the_compound_hint_asks_two_fields_in_one_say_on_qualify_only(
    repo_root: Path,
) -> None:
    asked = {SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT, SupplierField.TAKING_NEW_MEDICARE_PATIENTS}
    log = ["AGENT: Hi."]

    qualify = await choose(
        repo_root, "leading_question_trap", NORTHSIDE, CallPurpose.QUALIFY, log, asked
    )
    clarify = await choose(
        repo_root, "leading_question_trap", NORTHSIDE, CallPurpose.CLARIFY, log, asked
    )

    assert qualify[1]["asks"] == [STOCK.value, ZIP_CODE.value]
    assert clarify[1]["asks"] == [STOCK.value]


async def test_everything_asked_ends_the_call_complete(repo_root: Path) -> None:
    name, arguments = await choose(
        repo_root,
        "happy_path",
        NORTHSIDE,
        CallPurpose.QUALIFY,
        ["COUNTERPARTY: ok"],
        set(SupplierField),
    )

    assert (name, arguments) == ("end_call", {"reason": "COMPLETE"})
