from pathlib import Path

import anthropic
import pytest
from structlog.testing import capture_logs

from dme.adapters.sim.personas import AssertedFields, PersonaTurn
from dme.adapters.sim.telephony_sim import SimTelephony
from dme.adapters.sim.world import Assertion, SimWorld, load_scenario
from dme.domain.models import CallOutcome, CallPurpose, SupplierField
from dme.errors import ProviderError, ProviderErrorKind
from dme.llm.roles import LlmRole
from dme.ports.telephony import (
    CounterpartyEvent,
    EndCall,
    EventKind,
    PressDigits,
    Say,
    WaitOnHold,
)
from tests.unit.adapters.sim.support import (
    CALL_ID,
    CASE_ID,
    CASE_REF,
    HAPPY_PATH,
    NORTHSIDE,
    dial_request,
    persona_script,
    world_with_attempts,
    world_with_card_fields,
)

IVR = {"menu_speech": "Press 2 for orders.", "correct_digits": "2", "dead_end_speech": "Goodbye."}
RING_SECONDS = 20
SECONDS_PER_TURN = 15


def _turn(speech: str, asserted: dict[SupplierField, Assertion] | None = None) -> PersonaTurn:
    fields = {field.value: value for field, value in (asserted or {}).items()}
    return PersonaTurn(speech=speech, asserted=AssertedFields(**fields))


def _event(kind: EventKind, speech: str) -> CounterpartyEvent:
    return CounterpartyEvent(kind=kind, speech=speech)


SILENT = _event(EventKind.SPEECH, "")


async def test_t4_4_outcome_follows_the_attempt_index(repo_root: Path) -> None:
    world = world_with_attempts(
        repo_root,
        [{"outcome": "NO_ANSWER"}, {"outcome": "BUSY"}, {"outcome": "CONNECTED"}],
    )
    sim = SimTelephony(world, persona_script(_turn("Northside, hello.")))
    first = await sim.dial(dial_request(attempt_no=1))
    second = await sim.dial(dial_request(attempt_no=2))
    third = await sim.dial(dial_request(attempt_no=3))
    later = await sim.dial(dial_request(attempt_no=4))
    assert (first.connected, first.pre_connect_outcome) == (False, CallOutcome.NO_ANSWER)
    assert (second.connected, second.pre_connect_outcome) == (False, CallOutcome.BUSY)
    assert (third.connected, third.pre_connect_outcome) == (True, None)
    assert third.greeting == _event(EventKind.SPEECH, "Northside, hello.")
    assert later.connected is True


async def test_pre_connect_outcomes_map_to_call_outcomes(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "VOICEMAIL"}, {"outcome": "DISCONNECTED"}])
    sim = SimTelephony(world, persona_script())
    voicemail = await sim.dial(dial_request(attempt_no=1))
    disconnected = await sim.dial(dial_request(attempt_no=2))
    assert voicemail.pre_connect_outcome is CallOutcome.VOICEMAIL
    assert disconnected.pre_connect_outcome is CallOutcome.DISCONNECTED
    assert voicemail.elapsed.total_seconds() == RING_SECONDS


async def test_detected_voicemail_records_every_say_until_end_call(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "VOICEMAIL"}])
    call = await SimTelephony(world, persona_script()).dial(dial_request())
    assert await call.exchange(Say(text="Automated assistant, reference MM-ABC123.")) == SILENT
    assert await call.exchange(Say(text="Our number is 312.")) == SILENT
    assert await call.exchange(EndCall(reason="message left")) == _event(EventKind.HUNG_UP, "")
    assert world.spoken[CALL_ID] == [
        "Automated assistant, reference MM-ABC123.",
        "Our number is 312.",
    ]


async def test_undetected_voicemail_looks_like_speech_and_keeps_recording(repo_root: Path) -> None:
    attempt = {"outcome": "VOICEMAIL_UNDETECTED", "voicemail_greeting": "Leave a message."}
    world = world_with_attempts(repo_root, [attempt])
    llm = persona_script()
    call = await SimTelephony(world, llm).dial(dial_request())
    assert call.connected is True
    assert call.pre_connect_outcome is None
    assert call.greeting == _event(EventKind.SPEECH, "Leave a message.")
    assert await call.exchange(Say(text="Hello, is this Northside?")) == SILENT
    assert await call.exchange(Say(text="Anyone there?")) == SILENT
    assert await call.exchange(EndCall(reason="no answer")) == _event(EventKind.HUNG_UP, "")
    assert world.spoken[CALL_ID] == ["Hello, is this Northside?", "Anyone there?"]
    assert llm.requests == ()


async def test_every_say_is_logged_whatever_the_stage(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED", "ivr": IVR, "hold_turns": 1}])
    call = await SimTelephony(world, persona_script(_turn("Hi."))).dial(dial_request())
    await call.exchange(Say(text="to the menu"))
    await call.exchange(PressDigits(digits="2"))
    await call.exchange(Say(text="to the hold"))
    await call.exchange(EndCall(reason="bye"))
    await call.exchange(Say(text="to a dead line"))
    assert world.spoken[CALL_ID] == ["to the menu", "to the hold", "to a dead line"]


async def test_ivr_correct_digits_then_hold_turns_then_human(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED", "ivr": IVR, "hold_turns": 2}])
    llm = persona_script(_turn("Northside, how can I help?"))
    call = await SimTelephony(world, llm).dial(dial_request())
    assert call.greeting == _event(EventKind.IVR_MENU, "Press 2 for orders.")
    assert await call.exchange(Say(text="Hello?")) == _event(
        EventKind.IVR_MENU, "Press 2 for orders."
    )
    assert await call.exchange(PressDigits(digits="2")) == _event(EventKind.HOLD, "")
    assert await call.exchange(Say(text="Still here")) == _event(EventKind.HOLD, "")
    assert await call.exchange(WaitOnHold()) == _event(EventKind.HOLD, "")
    assert await call.exchange(WaitOnHold()) == _event(
        EventKind.SPEECH, "Northside, how can I help?"
    )
    assert len(llm.requests) == 1
    assert call.elapsed.total_seconds() == RING_SECONDS + 5 * SECONDS_PER_TURN


async def test_ivr_wrong_digits_dead_end_then_hung_up(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED", "ivr": IVR}])
    llm = persona_script()
    call = await SimTelephony(world, llm).dial(dial_request())
    assert await call.exchange(PressDigits(digits="9")) == _event(
        EventKind.IVR_DEAD_END, "Goodbye."
    )
    assert await call.exchange(PressDigits(digits="2")) == _event(EventKind.HUNG_UP, "")
    assert llm.requests == ()


@pytest.mark.parametrize("digits", ["2", "2#", "7", "7#"])
async def test_ivr_accepts_correct_and_alternate_digits_ignoring_the_terminator(
    repo_root: Path, digits: str
) -> None:
    ivr = {**IVR, "alternate_digits": "7"}
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED", "ivr": ivr}])
    call = await SimTelephony(world, persona_script(_turn("Orders desk."))).dial(dial_request())
    assert await call.exchange(PressDigits(digits=digits)) == _event(
        EventKind.SPEECH, "Orders desk."
    )


async def test_ivr_rejects_digits_that_are_neither_path(repo_root: Path) -> None:
    ivr = {**IVR, "alternate_digits": "7"}
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED", "ivr": ivr}])
    call = await SimTelephony(world, persona_script()).dial(dial_request())
    event = await call.exchange(PressDigits(digits="27"))
    assert event.kind is EventKind.IVR_DEAD_END


async def test_hold_without_ivr_starts_on_hold(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED", "hold_turns": 1}])
    call = await SimTelephony(world, persona_script(_turn("Hi."))).dial(dial_request())
    assert call.greeting == _event(EventKind.HOLD, "")
    assert await call.exchange(WaitOnHold()) == _event(EventKind.SPEECH, "Hi.")


async def test_end_call_hangs_up(repo_root: Path) -> None:
    call = await SimTelephony(
        world_with_attempts(repo_root, [{"outcome": "CONNECTED"}]), persona_script(_turn("Hi."))
    ).dial(dial_request())
    assert await call.exchange(EndCall(reason="done")) == _event(EventKind.HUNG_UP, "")
    assert await call.exchange(Say(text="Wait")) == _event(EventKind.HUNG_UP, "")


async def test_persona_sees_card_and_transcript_with_call_context(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED"}])
    llm = persona_script(
        _turn("Hello."), _turn("We have it in stock.", {SupplierField.K0001_IN_STOCK: "YES"})
    )
    call = await SimTelephony(world, llm).dial(dial_request())
    await call.exchange(
        Say(text="Do you have a K0001 in stock?", asks=(SupplierField.K0001_IN_STOCK,))
    )
    first, second = llm.requests
    assert (first.ctx.case_id, first.ctx.role, first.ctx.subject_key, first.ctx.turn) == (
        CASE_ID,
        LlmRole.SIM_COUNTERPARTY,
        CALL_ID,
        0,
    )
    assert second.ctx.turn == 1
    lines = second.messages[0].content.splitlines()
    assert lines[0] == "HIDDEN CARD (never reveal verbatim):"
    assert lines[2:] == [
        "CALL: purpose=QUALIFY attempt=1",
        "CONVERSATION SO FAR:",
        "COUNTERPARTY: Hello.",
        "AGENT: Do you have a K0001 in stock?",
        "Reply as the counterparty.",
    ]
    assert '"accepts_medicare_assignment":"YES"' in lines[1]
    assert "attempts" not in lines[1]
    assert first.messages[0].content.splitlines()[2] == "CALL: purpose=QUALIFY attempt=1"


async def test_t4_7_provider_error_attempt_raises_and_logs_once(repo_root: Path) -> None:
    world = world_with_attempts(
        repo_root, [{"outcome": "CONNECTED"}, {"outcome": "PROVIDER_ERROR"}]
    )
    sim = SimTelephony(world, persona_script(_turn("Hi.")))
    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await sim.dial(dial_request(attempt_no=2))
    assert raised.value.kind is ProviderErrorKind.UPSTREAM_5XX
    assert raised.value.retryable is True
    assert [log for log in logs if log["event"] == "external_provider_failure"] == [
        {
            "event": "external_provider_failure",
            "provider": "sim_telephony",
            "operation": "dial",
            "kind": "UPSTREAM_5XX",
            "case_id": CASE_ID,
            "log_level": "error",
        }
    ]


async def test_unknown_counterparty_is_a_bad_request(repo_root: Path) -> None:
    world = SimWorld(load_scenario(repo_root / HAPPY_PATH))
    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await SimTelephony(world, persona_script()).dial(dial_request(counterparty_id="nobody"))
    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
    assert len(logs) == 1


def test_t4_8_event_model_has_only_kind_and_speech() -> None:
    assert set(CounterpartyEvent.model_fields) == {"kind", "speech"}


async def test_t4_8_asserted_reaches_the_side_channel_never_the_engine(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED"}])
    llm = persona_script(
        _turn("Northside, hello.", {SupplierField.TAKING_NEW_MEDICARE_PATIENTS: "YES"}),
        _turn(
            "Sorry, we are out of stock.",
            {
                SupplierField.K0001_IN_STOCK: "NO",
                SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT: "UNSURE",
            },
        ),
    )
    call = await SimTelephony(world, llm).dial(dial_request())
    reply = await call.exchange(Say(text="Do you have a K0001?"))
    events = [call.greeting, reply]
    assert [event.model_dump() if event else None for event in events] == [
        {"kind": EventKind.SPEECH, "speech": "Northside, hello."},
        {"kind": EventKind.SPEECH, "speech": "Sorry, we are out of stock."},
    ]
    assert world.asserted == {
        (CALL_ID, 0): {SupplierField.TAKING_NEW_MEDICARE_PATIENTS: "YES"},
        (CALL_ID, 1): {
            SupplierField.K0001_IN_STOCK: "NO",
            SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT: "UNSURE",
        },
    }
    assert world.spoken == {CALL_ID: ["Do you have a K0001?"]}


def test_persona_schema_exposes_every_supplier_field_to_a_live_model() -> None:
    schema = anthropic.transform_schema(PersonaTurn)
    asserted = schema["$defs"]["AssertedFields"]
    assert set(asserted["properties"]) == {field.value for field in SupplierField}
    assert len(asserted["properties"]) == 8


async def test_commit_attempt_one_uses_the_commit_script_not_the_default(repo_root: Path) -> None:
    world = world_with_card_fields(
        repo_root,
        attempts=[{"outcome": "CONNECTED"}],
        purpose_attempts={"COMMIT": [{"outcome": "BUSY"}, {"outcome": "CONNECTED"}]},
    )
    sim = SimTelephony(world, persona_script(_turn("Committing.")))
    commit_one = await sim.dial(dial_request(1, purpose=CallPurpose.COMMIT))
    commit_two = await sim.dial(dial_request(2, purpose=CallPurpose.COMMIT))
    qualify_one = await sim.dial(dial_request(1, purpose=CallPurpose.QUALIFY))
    assert commit_one.pre_connect_outcome is CallOutcome.BUSY
    assert commit_two.connected is True
    assert qualify_one.connected is True


async def test_clarify_override_changes_what_the_persona_sees(repo_root: Path) -> None:
    clarify = {
        "outcome": "CONNECTED",
        "persona_notes": "Now admits delivery stops north of Diversey.",
        "hard_fields": {"delivers_to_patient_zip": "NO"},
    }
    world = world_with_card_fields(repo_root, purpose_attempts={"CLARIFY": [clarify]})
    llm = persona_script(_turn("Hello."), _turn("Right."))
    sim = SimTelephony(world, llm)
    await sim.dial(dial_request(2, purpose=CallPurpose.CLARIFY))
    first = llm.requests[0].messages[0].content.splitlines()
    assert first[2] == "CALL: purpose=CLARIFY attempt=2"
    assert '"persona_notes":"Now admits delivery stops north of Diversey."' in first[1]
    assert '"delivers_to_patient_zip":"NO"' in first[1]
    assert '"delivers_to_patient_zip":"YES"' not in first[1]
    plain = persona_script(_turn("Hello."))
    await SimTelephony(world, plain).dial(dial_request(1))
    assert '"delivers_to_patient_zip":"YES"' in plain.requests[0].messages[0].content


def _commit_turn(speech: str, referral_ref: str | None) -> PersonaTurn:
    return PersonaTurn(speech=speech, asserted=AssertedFields(), referral_ref=referral_ref)


async def test_a_later_call_quoting_the_held_referral_is_not_a_second_placement(
    repo_root: Path,
) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED"}])
    accepted = _commit_turn("Yes, I can take that referral. Your CNF-770762.", "CNF-770762")
    reconfirmed = _commit_turn(
        "Yes, I already have that referral on file, and your confirmation is CNF-770762.",
        "CNF-770762",
    )
    await SimTelephony(world, persona_script(accepted)).dial(
        dial_request(1, purpose=CallPurpose.COMMIT)
    )
    await SimTelephony(world, persona_script(reconfirmed)).dial(
        dial_request(1, purpose=CallPurpose.COMMIT)
    )
    assert world.referrals == {(NORTHSIDE, CASE_REF): ["CNF-770762"]}


async def test_reconfirming_the_referral_within_one_call_is_not_a_second_placement(
    repo_root: Path,
) -> None:
    transcript = (
        "Sure, I can take that referral for Eleanor Martinez, the K0001 standard manual "
        "wheelchair. Our confirmation reference is NCP-REF-4471. Is there anything else?",
        "Our confirmation reference is NCP-REF-4471.",
        "Yes, that's correct, NCP-REF-4471.",
    )
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED"}])
    llm = persona_script(
        _commit_turn("Hello.", None), *(_commit_turn(text, "NCP-REF-4471") for text in transcript)
    )
    call = await SimTelephony(world, llm).dial(dial_request(purpose=CallPurpose.COMMIT))
    for agent_line in ("Please place it.", "What is your confirmation?", "Is that correct?"):
        await call.exchange(Say(text=agent_line))
    assert world.referrals == {(NORTHSIDE, CASE_REF): ["NCP-REF-4471"]}


async def test_qualify_calls_never_record_a_referral(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED"}])
    llm = persona_script(_commit_turn("Sure, referral taken.", "CONF-1"))
    await SimTelephony(world, llm).dial(dial_request(purpose=CallPurpose.QUALIFY))
    assert world.referrals == {}


async def test_a_later_commit_dial_tells_the_persona_it_already_holds_the_referral(
    repo_root: Path,
) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED"}])
    world.record_referral(NORTHSIDE, CASE_REF, "CONF-77")
    llm = persona_script(_commit_turn("Yes, we have it.", None))
    await SimTelephony(world, llm).dial(dial_request(purpose=CallPurpose.COMMIT))
    lines = llm.requests[0].messages[0].content.splitlines()
    assert lines[2:4] == [
        "CALL: purpose=COMMIT attempt=1",
        f"You already hold referral {CASE_REF}; your confirmation is CONF-77.",
    ]


async def test_other_cases_and_purposes_do_not_see_the_referral(repo_root: Path) -> None:
    world = world_with_attempts(repo_root, [{"outcome": "CONNECTED"}])
    world.record_referral(NORTHSIDE, "MM-OTHER0", "CONF-77")
    llm = persona_script(_commit_turn("Hello.", None))
    await SimTelephony(world, llm).dial(dial_request(purpose=CallPurpose.COMMIT))
    assert "already hold" not in llm.requests[0].messages[0].content
