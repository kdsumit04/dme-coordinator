from dme.domain.models import Answer, AnswerValue, SupplierField, SupplierPromise
from dme.domain.state import SupplierContactState
from dme.policy.evidence import value_of
from dme.policy.phi import digits_of
from dme.policy.selection import delivery_business_days

EARLIEST = SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS


def test_digits_of_keeps_only_the_digits() -> None:
    assert digits_of("(773) 555-0212 ext. 4") == "77355502124"


def test_value_of_reads_a_missing_field_as_unknown() -> None:
    answers = {EARLIEST: Answer(value=AnswerValue.YES, detail="2 business days")}

    assert value_of(answers, EARLIEST) is AnswerValue.YES
    assert value_of(answers, SupplierField.DIRECT_LINE) is AnswerValue.UNKNOWN


def test_delivery_business_days_is_the_first_number_of_a_verified_detail() -> None:
    yes = {EARLIEST: Answer(value=AnswerValue.YES, detail="about 4 business days")}
    unverified = {EARLIEST: Answer(value=AnswerValue.UNKNOWN, detail="4 business days")}

    assert delivery_business_days(yes) == 4
    assert delivery_business_days(unverified) is None


def test_the_promised_days_of_a_contact_default_to_zero() -> None:
    promised = SupplierContactState(
        promise=SupplierPromise(text="we will call", within_business_days=3)
    )

    assert promised.promised_business_days == 3
    assert SupplierContactState().promised_business_days == 0
