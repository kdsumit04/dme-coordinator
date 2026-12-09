from dme.agents import extraction
from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import AnswerValue
from tests.unit.agents.support import counterparty_turns
from tests.unit.agents.test_extraction import (
    AGENT,
    CP,
    SUPPLIER_ID,
    UNSURE,
    commit_result,
    committed,
    run_commit,
    yes,
)

LIVE_NO_FAX = counterparty_turns(
    (CP, "Good morning, Prairie State Medical Supply, this is Marcus at the front desk.", ()),
    (AGENT, "Hi, this is an automated assistant. This call may be recorded.", ()),
    (CP, "Sure, go ahead. What do you need?", ()),
    (AGENT, "Could you place the referral for a standard manual wheelchair, K0001?", ()),
    (
        CP,
        "Absolutely, we can take that referral for Eleanor Martinez for the standard manual "
        "wheelchair, K0001. What else do you need from me?",
        (),
    ),
    (AGENT, "Could you give me a confirmation reference for this referral?", ()),
    (
        CP,
        "Sure, I can give you a confirmation reference for that. Our referral confirmation "
        "number is MM-SRG4QK-PS, and the contact on our end is Marcus.",
        (),
    ),
    (AGENT, "Do you have a fax number for sending documents?", ()),
    (
        CP,
        "We don't have a fax number to share, so please just call us at (773) 555-0212 and "
        "ask for Marcus.",
        (),
    ),
)
LIVE_GREETING_ACCEPTANCE = counterparty_turns(
    (
        CP,
        "Belmont Medical Equipment, this is Dolores speaking. Yes, we have the referral on "
        "file, and your confirmation reference is REF-MM-SRG4QK. We're happy to take it.",
        (),
    ),
    (AGENT, "Hi, this is an automated assistant. This call may be recorded.", ()),
    (CP, "Thanks for confirming. Everything's all set on our end.", ()),
)
FAX_FORMATS = counterparty_turns(
    (CP, "Prairie State Medical Supply.", ()),
    (AGENT, "Can you place referral MM-ABC123 for this patient?", ()),
    (CP, "Yes, we have accepted referral MM-ABC123 for her.", ()),
    (AGENT, "What is your confirmation reference?", ()),
    (CP, "Our confirmation reference is MM-ABC123.", ()),
    (AGENT, "What fax number should we send documents to?", ()),
    (CP, "You can fax us at 773.555.0212 any time.", ()),
)


async def test_a_supplier_that_states_no_fax_number_leaves_a_live_acceptance_unconfirmed(
    cfg: PolicyConfig,
) -> None:
    result = commit_result(
        accepted=yes(
            "Absolutely, we can take that referral for Eleanor Martinez for the standard "
            "manual wheelchair, K0001.",
            4,
        ),
        confirmation_ref=yes(
            "Our referral confirmation number is MM-SRG4QK-PS, and the contact on our end "
            "is Marcus.",
            6,
            "MM-SRG4QK-PS",
        ),
        fax_number=UNSURE,
    )
    output, _ = await run_commit(cfg, result, LIVE_NO_FAX)
    assert output.payloads == (ev.ReferralPossiblyPlaced(supplier_id=SUPPLIER_ID),)


async def test_a_fax_number_is_matched_by_digits_whatever_its_formatting(cfg: PolicyConfig) -> None:
    result = commit_result(
        accepted=yes("Yes, we have accepted referral MM-ABC123 for her", 2),
        confirmation_ref=yes("Our confirmation reference is MM-ABC123", 4, "MM-ABC123"),
        fax_number=yes("You can fax us at 773.555.0212 any time", 6, "(773) 555-0212"),
    )
    output, _ = await run_commit(cfg, result, FAX_FORMATS)
    assert output.payloads == (
        committed(confirmation_ref="MM-ABC123", fax_number="(773) 555-0212"),
    )


async def test_a_fax_number_with_different_digits_is_not_verified(cfg: PolicyConfig) -> None:
    result = commit_result(
        accepted=yes("Yes, we have accepted referral MM-ABC123 for her", 2),
        confirmation_ref=yes("Our confirmation reference is MM-ABC123", 4, "MM-ABC123"),
        fax_number=yes("You can fax us at 773.555.0212 any time", 6, "(773) 555-0213"),
    )
    output, _ = await run_commit(cfg, result, FAX_FORMATS)
    assert output.payloads == (ev.ReferralPossiblyPlaced(supplier_id=SUPPLIER_ID),)


def test_an_acceptance_volunteered_in_the_greeting_before_any_question_stays_unverified(
    cfg: PolicyConfig,
) -> None:
    result = commit_result(
        accepted=yes("We're happy to take it.", 0),
        confirmation_ref=yes(
            "Yes, we have the referral on file, and your confirmation reference is REF-MM-SRG4QK.",
            0,
            "REF-MM-SRG4QK",
        ),
    )
    verified = extraction.verify_commit(result, LIVE_GREETING_ACCEPTANCE, cfg.evidence)
    assert verified.accepted.value is AnswerValue.UNKNOWN
    assert verified.confirmation.value is AnswerValue.UNKNOWN
