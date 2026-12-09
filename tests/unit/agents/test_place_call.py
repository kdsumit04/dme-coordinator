from datetime import UTC, datetime

import pytest

from dme.agents.call_plans import voicemail_script
from dme.agents.caller import PlaceCallDeps, PlaceCallExecutor
from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import SupplierId, case_ref
from dme.domain.models import (
    ActivityKind,
    CallOutcome,
    CallPurpose,
    EscalationReason,
    Severity,
    Workstream,
)
from dme.engine.clock import SimulatedClock
from dme.errors import ProviderError, ProviderErrorKind
from dme.policy.phi import DisclosurePolicy, scan
from dme.policy.sourcing import call_id_for
from tests.unit.agents.support import (
    CASE,
    INTAKE_MODEL,
    OPENED_AT,
    PHONE,
    STOCK,
    SUPPLIER,
    FakeSession,
    TokenMeteredLlm,
    activity_request,
    completed_call,
    request_key,
    say_turn,
    seeded_store,
    speech,
    tool_turn,
)
from tests.unit.agents.test_caller import caller_script
from tests.unit.agents.test_extraction import ASSIGN

SUPPLIER_ID = SupplierId(SUPPLIER)
CALL_ID = call_id_for(request_key(1))
NO_ANSWER_RETRY = datetime(2026, 12, 14, 17, 0, tzinfo=UTC)
VOICEMAIL_RETRY = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)
NEXT_BUSINESS_DAY = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)


class FakeTelephony:
    def __init__(self, session: FakeSession | ProviderError) -> None:
        self._session = session
        self.dialled = []

    async def dial(self, request):
        self.dialled.append(request)
        if isinstance(self._session, ProviderError):
            raise self._session
        return self._session


def executor_for(cfg, llm, session, *payloads):
    store = seeded_store(*payloads)
    deps = PlaceCallDeps(FakeTelephony(session), llm, cfg, SimulatedClock(OPENED_AT), store)
    return PlaceCallExecutor(deps), deps.telephony


def place_request(purpose: str = "QUALIFY", attempt_no: int = 1):
    return activity_request(
        ActivityKind.PLACE_CALL,
        purpose=purpose,
        attempt_no=attempt_no,
        fields=[],
        phone=PHONE,
    )


def prior_calls(outcome: CallOutcome, count: int, purpose=CallPurpose.QUALIFY):
    return [completed_call((), purpose=purpose, outcome=outcome, n=n + 10) for n in range(count)]


async def test_no_answer_schedules_the_retry_two_business_hours_later(cfg: PolicyConfig) -> None:
    session = FakeSession([], pre_connect_outcome=CallOutcome.NO_ANSWER)
    executor, telephony = executor_for(cfg, caller_script(), session)
    output = await executor(place_request())
    assert output.payloads == (
        ev.CallCompleted(
            call_id=CALL_ID,
            purpose=CallPurpose.QUALIFY,
            counterparty_id=SUPPLIER,
            attempt_no=1,
            outcome=CallOutcome.NO_ANSWER,
            transcript=(),
            retry_not_before=NO_ANSWER_RETRY,
        ),
    )
    assert output.llm is None
    (dial,) = telephony.dialled
    assert (dial.call_id, dial.counterparty_id, dial.phone) == (CALL_ID, SUPPLIER, PHONE)


async def test_exhausted_no_answers_make_the_supplier_unreachable(cfg: PolicyConfig) -> None:
    session = FakeSession([], pre_connect_outcome=CallOutcome.NO_ANSWER)
    prior = prior_calls(CallOutcome.NO_ANSWER, 2)
    executor, _ = executor_for(cfg, caller_script(), session, *prior)
    output = await executor(place_request(attempt_no=3))
    completed, unreachable = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert completed.retry_not_before is None
    assert unreachable == ev.SupplierUnreachable(supplier_id=SUPPLIER_ID)


async def test_a_disconnected_number_is_unreachable_at_once(cfg: PolicyConfig) -> None:
    session = FakeSession([], pre_connect_outcome=CallOutcome.DISCONNECTED)
    executor, _ = executor_for(cfg, caller_script(), session)
    output = await executor(place_request())
    assert output.payloads[1] == ev.SupplierUnreachable(supplier_id=SUPPLIER_ID)


async def test_exhausted_commit_calls_fail_the_commit(cfg: PolicyConfig) -> None:
    session = FakeSession([], pre_connect_outcome=CallOutcome.NO_ANSWER)
    prior = prior_calls(CallOutcome.NO_ANSWER, 2, CallPurpose.COMMIT)
    executor, _ = executor_for(cfg, caller_script(), session, *prior)
    output = await executor(place_request("COMMIT", attempt_no=3))
    assert output.payloads[1] == ev.SupplierCommitFailed(
        supplier_id=SUPPLIER_ID, reason="commit call ended NO_ANSWER with attempts exhausted"
    )


async def test_a_first_commit_no_answer_is_retried_two_business_hours_later(
    cfg: PolicyConfig,
) -> None:
    session = FakeSession([], pre_connect_outcome=CallOutcome.NO_ANSWER)
    executor, _ = executor_for(cfg, caller_script(), session)
    output = await executor(place_request("COMMIT"))
    assert [type(p) for p in output.payloads] == [ev.CallCompleted]
    assert output.payloads[0].retry_not_before == NO_ANSWER_RETRY


async def test_t5_10_a_voicemail_call_speaks_the_script_and_the_scan_passes(
    cfg: PolicyConfig,
) -> None:
    session = FakeSession([], pre_connect_outcome=CallOutcome.VOICEMAIL)
    executor, _ = executor_for(cfg, caller_script(), session)
    output = await executor(place_request())
    (completed,) = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert completed.outcome is CallOutcome.VOICEMAIL
    assert completed.retry_not_before == VOICEMAIL_RETRY
    script = voicemail_script(case_ref(CASE), cfg.call)
    assert [t.text for t in completed.transcript] == [script]
    policy = DisclosurePolicy.for_call(CallPurpose.QUALIFY, INTAKE_MODEL)
    assert scan(completed.transcript, policy.exempting(cfg.call.contact_number, PHONE)) == ()


async def run_leaky_call(cfg: PolicyConfig, leak: str):
    session = FakeSession([speech("Northside."), speech("Sure.")])
    llm = caller_script(say_turn(leak, ASSIGN), tool_turn("end_call", reason="CALLBACK_REQUESTED"))
    executor, _ = executor_for(cfg, llm, session)
    return await executor(place_request())


@pytest.mark.parametrize(
    ("leak", "kinds"),
    [
        ("Calling about Eleanor Martinez, do you accept Medicare assignment?", ("NAME",)),
        ("For the patient born 04/22/1949, do you accept Medicare assignment?", ("DOB_SHAPED",)),
    ],
)
async def test_t5_9_a_phi_leak_on_a_qualify_call_raises_a_guardrail_escalation(
    cfg: PolicyConfig, leak: str, kinds: tuple[str, ...]
) -> None:
    output = await run_leaky_call(cfg, leak)
    completed, violation, escalation, *rest = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert violation == ev.PhiDisclosureViolation(call_id=CALL_ID, kinds=kinds)
    assert isinstance(escalation, ev.EscalationRaised)
    assert escalation.reason is EscalationReason.GUARDRAIL_VIOLATION
    assert escalation.severity is Severity.URGENT
    assert escalation.blocked_workstreams == (Workstream.SOURCING,)
    assert escalation.escalation_id == "case-1:GUARDRAIL_VIOLATION:0"
    assert [type(p) for p in rest] == []


async def test_the_escalate_tool_raises_a_counterparty_requested_human_escalation(
    cfg: PolicyConfig,
) -> None:
    session = FakeSession([speech("Northside."), speech("I need her social security number.")])
    script = caller_script(
        say_turn("Do you accept Medicare assignment?", ASSIGN),
        tool_turn("escalate_to_human", reason="SSN_REQUESTED"),
    )
    metered = TokenMeteredLlm(script, input_tokens=60, output_tokens=40)
    executor, _ = executor_for(cfg, metered, session)
    output = await executor(place_request())
    completed, escalation = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert completed.outcome is CallOutcome.COUNTERPARTY_REQUESTED_HUMAN
    assert completed.retry_not_before is None
    assert isinstance(escalation, ev.EscalationRaised)
    assert escalation.reason is EscalationReason.COUNTERPARTY_REQUESTED_HUMAN
    assert escalation.blocked_workstreams == (Workstream.SOURCING,)
    assert output.llm is not None
    assert (output.llm.role, output.llm.input_tokens, output.llm.output_tokens) == (
        "CALLER",
        120,
        80,
    )


def _short_calls(cfg: PolicyConfig, max_turns: int) -> PolicyConfig:
    return cfg.model_copy(update={"call": cfg.call.model_copy(update={"max_turns": max_turns})})


async def _commit_call_ending(cfg: PolicyConfig, outcome: CallOutcome, prior: int = 0):
    ended = {
        CallOutcome.CONNECTED_PARTIAL: tool_turn("end_call", reason="CALLBACK_REQUESTED"),
        CallOutcome.CONNECTED_COMPLETE: tool_turn("end_call", reason="COMPLETE"),
        CallOutcome.CAP_REACHED: None,
    }[outcome]
    turns = [say_turn("Is K0001 in stock?", STOCK)] + ([ended] if ended else [])
    cfg = _short_calls(cfg, 1) if ended is None else cfg
    session = FakeSession([speech("Northside."), speech("Yes.")])
    earlier = prior_calls(CallOutcome.NO_ANSWER, prior, CallPurpose.COMMIT)
    executor, _ = executor_for(cfg, caller_script(*turns), session, *earlier)
    return await executor(place_request("COMMIT", attempt_no=prior + 1))


CONNECTED_COMMIT_OUTCOMES = [
    CallOutcome.CONNECTED_PARTIAL,
    CallOutcome.CONNECTED_COMPLETE,
    CallOutcome.CAP_REACHED,
]


@pytest.mark.parametrize("outcome", CONNECTED_COMMIT_OUTCOMES)
async def test_a_connected_commit_call_carries_the_commit_retry_time_for_extraction(
    cfg: PolicyConfig, outcome: CallOutcome
) -> None:
    output = await _commit_call_ending(cfg, outcome)

    (completed,) = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert (completed.outcome, completed.retry_not_before) == (outcome, NO_ANSWER_RETRY)


@pytest.mark.parametrize("outcome", CONNECTED_COMMIT_OUTCOMES)
async def test_a_connected_commit_call_with_the_attempts_exhausted_is_still_left_to_extraction(
    cfg: PolicyConfig, outcome: CallOutcome
) -> None:
    output = await _commit_call_ending(cfg, outcome, prior=2)

    (completed,) = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert (completed.outcome, completed.retry_not_before) == (outcome, None)


async def test_a_partial_qualify_call_follows_up_one_business_day_later_per_d15(
    cfg: PolicyConfig,
) -> None:
    session = FakeSession([speech("Northside."), speech("Yes.")])
    llm = caller_script(
        say_turn("Do you accept Medicare assignment?", ASSIGN),
        tool_turn("end_call", reason="CALLBACK_REQUESTED"),
    )
    executor, _ = executor_for(cfg, llm, session)

    output = await executor(place_request())

    (completed,) = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert (completed.outcome, completed.retry_not_before) == (
        CallOutcome.CONNECTED_PARTIAL,
        NEXT_BUSINESS_DAY,
    )


async def test_a_possibly_placed_referral_opens_the_commit_with_the_existing_referral_check(
    cfg: PolicyConfig,
) -> None:
    session = FakeSession([speech("Northside.")])
    llm = caller_script(tool_turn("end_call", reason="CALLBACK_REQUESTED"))
    placed = ev.ReferralPossiblyPlaced(supplier_id=SUPPLIER_ID)
    executor, _ = executor_for(cfg, llm, session, placed)
    await executor(place_request("COMMIT"))
    message = llm.requests[0].messages[0].content
    assert "GOAL: First ask whether the supplier already holds referral" in message
    assert "FIELDS STILL TO ASK: k0001_in_stock" in message


async def test_a_telephony_failure_propagates_for_the_engine_to_journal(cfg: PolicyConfig) -> None:
    from dme.errors import ProviderFailure, report_provider_failure

    failure = report_provider_failure(ProviderFailure("sim", "dial", ProviderErrorKind.TIMEOUT), {})
    executor, _ = executor_for(cfg, caller_script(), failure)
    with pytest.raises(ProviderError):
        await executor(place_request())


DIRECT_LINE = "(773) 555-0448"
PATIENT_CONTACT_NUMBER = "(312) 555-0198"


async def run_direct_line_call(cfg: PolicyConfig, agent_line: str):
    session = FakeSession([speech(f"My direct line is {DIRECT_LINE}."), speech("Yes.")])
    llm = caller_script(
        say_turn(agent_line, ASSIGN), tool_turn("end_call", reason="CALLBACK_REQUESTED")
    )
    executor, _ = executor_for(cfg, llm, session)
    return await executor(place_request())


async def test_a_number_the_counterparty_spoke_may_be_echoed_back(cfg: PolicyConfig) -> None:
    output = await run_direct_line_call(cfg, f"Is your direct line {DIRECT_LINE}?")

    assert [type(p) for p in output.payloads] == [ev.CallCompleted]


@pytest.mark.parametrize("other_number", [PATIENT_CONTACT_NUMBER, "(773) 555-0999"])
async def test_a_number_the_counterparty_never_spoke_is_still_a_violation(
    cfg: PolicyConfig, other_number: str
) -> None:
    output = await run_direct_line_call(
        cfg, f"Is your direct line {DIRECT_LINE}? Or {other_number}?"
    )

    violation = output.payloads[1]
    assert violation == ev.PhiDisclosureViolation(call_id=CALL_ID, kinds=("PHONE",))


async def _commit_call_after_speech(cfg: PolicyConfig, reason: str, prior: int = 0):
    session = FakeSession([speech("Northside."), speech("Wrong line for referrals.")])
    turns = [say_turn("Can you place referral MM-ABC123?"), tool_turn("end_call", reason=reason)]
    earlier = prior_calls(CallOutcome.NO_ANSWER, prior, CallPurpose.COMMIT)
    executor, _ = executor_for(cfg, caller_script(*turns), session, *earlier)
    return await executor(place_request("COMMIT", attempt_no=prior + 1))


@pytest.mark.parametrize("prior", [0, 2])
async def test_a_wrong_number_after_speech_on_a_commit_call_is_left_to_extraction(
    cfg: PolicyConfig, prior: int
) -> None:
    output = await _commit_call_after_speech(cfg, "WRONG_NUMBER", prior)

    (completed,) = output.payloads
    assert isinstance(completed, ev.CallCompleted)
    assert completed.outcome is CallOutcome.DISCONNECTED
    assert [turn.speaker.value for turn in completed.transcript] == [
        "AGENT",
        "COUNTERPARTY",
        "AGENT",
        "COUNTERPARTY",
    ]
