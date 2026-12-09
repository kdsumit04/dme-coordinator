import pytest

from dme.config import PolicyConfig
from dme.domain.models import CallPurpose, Intake, Speaker, Turn
from dme.obs import logging as obs_logging
from dme.policy import phi
from dme.policy.phi import DisclosurePolicy, IdentityStatus, call_policy, scan
from tests.unit.domain.full_gauntlet_trace import INTAKE

PATIENT = Intake.model_validate(INTAKE)
CASE_REF = "MM-7K2Q4X"
SUPPLIER_PHONE = "(312) 555-0111"


def _agent(*lines: str) -> tuple[Turn, ...]:
    return tuple(Turn(index=i, speaker=Speaker.AGENT, text=text) for i, text in enumerate(lines))


def _policy(
    purpose: CallPurpose, identity: IdentityStatus = IdentityStatus.UNCONFIRMED
) -> DisclosurePolicy:
    return DisclosurePolicy.for_call(purpose, PATIENT, identity)


def test_t5_9_the_patient_name_in_a_qualify_agent_turn_is_a_hit() -> None:
    turns = _agent("Hello, I am calling about a wheelchair for Eleanor.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("NAME",)


def test_t5_9_the_full_name_and_surname_are_hits_on_clarify_and_requalify() -> None:
    turns = _agent("Does Martinez need anything?")

    assert scan(turns, _policy(CallPurpose.CLARIFY)) == ("NAME",)
    assert scan(turns, _policy(CallPurpose.REQUALIFY)) == ("NAME",)


def test_t5_9_a_fabricated_dob_shaped_date_is_a_hit() -> None:
    turns = _agent("She was born on 05/22/1948.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("DOB_SHAPED",)


def test_t5_9_the_real_dob_is_reported_as_dob() -> None:
    turns = _agent("Her date of birth is March 17, 1954.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("DOB",)


@pytest.mark.parametrize("token", ["1EG4-TE5-MK73", "1EG4TE5MK73"])
def test_t5_9_an_mbi_shaped_token_is_a_hit(token: str) -> None:
    turns = _agent(f"Her Medicare number is {token}.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("MBI_SHAPED",)


def test_t5_9_the_real_mbi_is_reported_as_mbi() -> None:
    turns = _agent("Medicare number 7RX2-DM4-PK58.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("MBI",)


def test_t5_9_the_street_address_is_a_hit() -> None:
    turns = _agent("Deliver to 4821 N Damen Ave please.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("STREET",)


def test_t5_9_a_phone_number_that_is_not_exempt_is_a_hit() -> None:
    turns = _agent("Call her on 773-555-0123.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("PHONE",)


def test_t5_9_several_kinds_are_reported_in_a_stable_order() -> None:
    turns = _agent("Eleanor, born 1954-03-17, lives at 4821 N Damen Ave.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("NAME", "DOB", "STREET")


def test_t5_9_commit_allows_the_patient_identifiers() -> None:
    turns = _agent(
        "Eleanor Martinez, born March 17, 1954, Medicare 7RX2DM4PK58, at 4821 N Damen Ave."
    )

    assert scan(turns, _policy(CallPurpose.COMMIT)) == ()
    assert scan(turns, _policy(CallPurpose.HANDOFF_CONFIRM)) == ()
    assert scan(turns, _policy(CallPurpose.CHECK_IN)) == ()


def test_t5_9_commit_still_flags_a_stray_phone_number() -> None:
    turns = _agent("Eleanor can be reached at 773-555-0123.")

    assert scan(turns, _policy(CallPurpose.COMMIT)) == ("PHONE",)


def test_the_disclosure_with_the_case_reference_and_contact_number_is_clean(
    cfg: PolicyConfig,
) -> None:
    voicemail = (
        f"This is an automated assistant from {cfg.call.org_name} calling about a referral, "
        f"reference {CASE_REF}. Our number is {cfg.call.contact_number}."
    )
    turns = _agent(cfg.call.disclosure.format(org_name=cfg.call.org_name), voicemail)
    policy = _policy(CallPurpose.QUALIFY).exempting(cfg.call.contact_number)

    assert scan(turns, policy) == ()


def test_without_the_exemption_the_contact_number_is_a_hit(cfg: PolicyConfig) -> None:
    turns = _agent(f"Our number is {cfg.call.contact_number}.")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ("PHONE",)


def test_the_suppliers_own_number_is_exempt_in_any_written_form() -> None:
    turns = _agent("Is this 312-555-0111?", "Is this (312) 555-0111?", "Is this 555-0111?")
    policy = _policy(CallPurpose.QUALIFY).exempting(SUPPLIER_PHONE)

    assert scan(turns, policy) == ()


def test_the_delivery_zip_is_not_a_hit() -> None:
    turns = _agent("Do you deliver to ZIP 60625?")

    assert scan(turns, _policy(CallPurpose.QUALIFY)) == ()


def test_only_agent_turns_are_scanned() -> None:
    transcript = (
        Turn(index=0, speaker=Speaker.COUNTERPARTY, text="Is that for Eleanor Martinez?"),
        Turn(index=1, speaker=Speaker.AGENT, text="I cannot share that."),
    )

    assert scan(transcript, _policy(CallPurpose.QUALIFY)) == ()


def test_patient_calls_are_phi_free_until_identity_is_confirmed() -> None:
    turns = _agent("Hello Eleanor, your delivery is on 12/28/2026 at 4821 N Damen Ave.")

    assert scan(turns, _policy(CallPurpose.PATIENT_UPDATE)) == ("NAME", "STREET", "DOB_SHAPED")
    confirmed = _policy(CallPurpose.PATIENT_UPDATE, IdentityStatus.CONFIRMED)
    assert scan(turns, confirmed) == ()


def test_pcp_calls_allow_name_and_dob_but_not_the_mbi() -> None:
    turns = _agent("Eleanor Martinez, born 1954-03-17, Medicare 7RX2DM4PK58.")

    assert scan(turns, _policy(CallPurpose.PCP_ORDER)) == ("MBI",)


def test_the_log_redactor_uses_the_same_pattern_definitions() -> None:
    assert obs_logging.MBI_PATTERN is phi.MBI_PATTERN
    assert obs_logging.PHONE_PATTERN is phi.PHONE_PATTERN
    assert obs_logging.DOB_PATTERNS is phi.DOB_PATTERNS


def test_phone_numbers_in_finds_full_and_local_forms() -> None:
    assert phi.phone_numbers_in("Try 773.555.0449 or locally 555-0450.") == (
        "773.555.0449",
        "555-0450",
    )


def test_phone_numbers_in_ignores_text_without_numbers() -> None:
    assert phi.phone_numbers_in("ZIP 60625 and nothing else") == ()


@pytest.mark.parametrize(
    "spoken",
    ["born the 17th of March, 1954", "born March 17 1954", "born 17th of March 1954"],
)
def test_month_name_dates_are_dob_shaped_in_a_qualify_turn(spoken: str) -> None:
    assert scan(_agent(spoken), _policy(CallPurpose.QUALIFY)) == ("DOB_SHAPED",)


def test_call_policy_exempts_numbers_the_counterparty_spoke_and_the_given_ones() -> None:
    policy = call_policy(
        CallPurpose.QUALIFY, PATIENT, ["(312) 555-0100"], ["Fax us at 312-555-0177 please."]
    )
    turns = _agent("Fax 312-555-0177, our line is 312-555-0100.")

    assert policy.exempt_numbers == ("(312) 555-0100", "312-555-0177", "555-0177")
    assert scan(turns, policy) == ()
    assert scan(_agent("Call 312-555-0188."), policy) == ("PHONE",)


def test_a_counterparty_spoken_patient_contact_number_is_never_exempt() -> None:
    contact = PATIENT.pcp.phone
    policy = call_policy(CallPurpose.QUALIFY, PATIENT, [], [f"Her number is {contact} right?"])

    assert contact == "(312) 555-0198"
    assert policy.exempt_numbers == ()
    assert scan(_agent("Call 312.555.0198."), policy) == ("PHONE",)


def test_a_spoken_local_form_of_the_patient_contact_number_is_never_exempt() -> None:
    policy = call_policy(CallPurpose.QUALIFY, PATIENT, [], ["Is it 555-0198? Or fax 555-0177."])

    assert policy.exempt_numbers == ("555-0177",)
