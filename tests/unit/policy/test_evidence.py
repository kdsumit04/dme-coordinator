import pytest

from dme.config import PolicyConfig
from dme.domain.models import (
    Answer,
    AnswerDowngrade,
    AnswerValue,
    CommitFact,
    Speaker,
    SupplierField,
    Turn,
)
from dme.policy.evidence import (
    HARD_FIELD_ORDER,
    compare_hard,
    normalise,
    numbers_in,
    verify,
    verify_commit_fact,
)

CURLY_APOSTROPHE = chr(0x2019)
MODIFIER_APOSTROPHE = chr(0x02BC)
OPEN_QUOTE = chr(0x201C)
CLOSE_QUOTE = chr(0x201D)
STOCK = SupplierField.K0001_IN_STOCK
DELIVERY = SupplierField.DELIVERS_TO_PATIENT_ZIP
TAKING = SupplierField.TAKING_NEW_MEDICARE_PATIENTS
ASSIGNMENT = SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT
EARLIEST = SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS
UNKNOWN = Answer(value=AnswerValue.UNKNOWN)
NOT_A_SINGLE_QUESTION = "bare_affirmative_without_single_question"
ACCEPTED = CommitFact.ACCEPTED


def _agent(index: int, text: str, *asks: SupplierField) -> Turn:
    return Turn(index=index, speaker=Speaker.AGENT, text=text, asks=asks)


def _cp(index: int, text: str) -> Turn:
    return Turn(index=index, speaker=Speaker.COUNTERPARTY, text=text)


QUESTIONS = {
    STOCK: "Do you have the wheelchair in stock?",
    DELIVERY: "Do you deliver to ZIP code 60625?",
    TAKING: "Are you taking new Medicare patients?",
    ASSIGNMENT: "Do you accept Medicare assignment?",
    EARLIEST: "What is your earliest delivery?",
}


def _exchange(reply: str, *asks: SupplierField) -> tuple[Turn, ...]:
    return (_agent(0, QUESTIONS[asks[0]], *asks), _cp(1, reply))


def _claim(value: AnswerValue, quote: str | None, turn: int | None, detail: str | None = None):  # type: ignore[no-untyped-def]
    return Answer(value=value, evidence_quote=quote, evidence_turn=turn, detail=detail)


def _yes(quote: str, turn: int = 1, detail: str | None = None) -> Answer:
    return _claim(AnswerValue.YES, quote, turn, detail)


def _downgrade(field: SupplierField, reason: str) -> AnswerDowngrade:
    return AnswerDowngrade(field=field, reason=reason)


def _verify(
    answer: Answer, transcript: tuple[Turn, ...], field: SupplierField, cfg: PolicyConfig
) -> tuple[Answer, AnswerDowngrade | None]:
    return verify(answer, transcript, field, cfg.evidence)


def test_a_clean_single_field_answer_stays_yes(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yes, we have that wheelchair in stock.", STOCK)
    claim = _yes("we have that wheelchair in stock")

    assert _verify(claim, transcript, STOCK, cfg) == (claim, None)


def test_t5_4_quote_not_in_the_cited_turn_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yes, we have it.", STOCK)

    assert _verify(_yes("Yes, we have it in stock"), transcript, STOCK, cfg) == (
        UNKNOWN,
        _downgrade(STOCK, "quote_not_in_cited_turn"),
    )


def test_t5_4_quote_found_only_in_a_different_turn_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = (*_exchange("Yes, we have it.", STOCK), _cp(2, "We stock K0001 daily."))

    assert _verify(_yes("We stock K0001 daily", 1), transcript, STOCK, cfg)[1] == _downgrade(
        STOCK, "quote_not_in_cited_turn"
    )


def test_t5_4_missing_quote_or_turn_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yes.", STOCK)

    assert _verify(_claim(AnswerValue.YES, None, 1), transcript, STOCK, cfg)[1] == _downgrade(
        STOCK, "missing_evidence"
    )
    assert _verify(_claim(AnswerValue.YES, "Yes", None), transcript, STOCK, cfg)[1] == _downgrade(
        STOCK, "missing_evidence"
    )


@pytest.mark.parametrize("speaker", [Speaker.AGENT, Speaker.DOCUMENT])
def test_t5_4_a_quote_not_spoken_by_the_counterparty_becomes_unknown(
    cfg: PolicyConfig, speaker: Speaker
) -> None:
    spoken = Turn(index=1, speaker=speaker, text="We have K0001 in stock, right?")
    transcript = (_agent(0, "Is K0001 in stock?", STOCK), spoken)

    result = _verify(_yes("We have K0001 in stock, right?"), transcript, STOCK, cfg)

    assert result == (UNKNOWN, _downgrade(STOCK, "speaker_not_allowed"))


def test_t5_4_negated_quote_claimed_as_yes_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = _exchange("We are not taking new Medicare patients right now.", TAKING)

    result = _verify(_yes("we are not taking new Medicare patients"), transcript, TAKING, cfg)

    assert result == (UNKNOWN, _downgrade(TAKING, "negated"))


def test_t5_4_negation_in_the_clause_around_a_clean_quote_downgrades(cfg: PolicyConfig) -> None:
    transcript = _exchange("We are not taking new Medicare patients right now.", TAKING)

    result = _verify(_yes("taking new Medicare patients"), transcript, TAKING, cfg)

    assert result == (UNKNOWN, _downgrade(TAKING, "negated"))


def test_negation_in_another_sentence_of_the_cited_turn_downgrades(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yes. Well, actually no, we stopped taking them last month.", TAKING)

    assert _verify(_yes("Yes"), transcript, TAKING, cfg) == (UNKNOWN, _downgrade(TAKING, "negated"))


@pytest.mark.parametrize(
    "reply",
    [
        "Yes, we deliver there. We cannot do Sundays.",
        "Yes, we deliver there. We can not do Sundays.",
        "Yes, we deliver there. We do not do Sundays.",
        "Yes, we deliver there. It does not cover Sundays.",
        "Yes, we deliver there. It doesn't cover Sundays.",
        "Yes, we deliver there. We stopped Sundays.",
        "Yes, we deliver there. Unfortunately not Sundays.",
    ],
)
def test_the_configured_negation_tokens_downgrade_a_yes(cfg: PolicyConfig, reply: str) -> None:
    transcript = _exchange(reply, DELIVERY)

    result = _verify(_yes("Yes, we deliver there"), transcript, DELIVERY, cfg)

    assert result == (UNKNOWN, _downgrade(DELIVERY, "negated"))


def test_t5_4_contraction_negation_with_a_curly_apostrophe_downgrades(cfg: PolicyConfig) -> None:
    transcript = _exchange(f"We don{CURLY_APOSTROPHE}t have it in stock, sorry.", STOCK)

    result = _verify(_yes("We don't have it in stock"), transcript, STOCK, cfg)

    assert result == (UNKNOWN, _downgrade(STOCK, "negated"))


def test_a_modifier_letter_apostrophe_is_folded_like_a_curly_one(cfg: PolicyConfig) -> None:
    transcript = _exchange(f"Yes, but we don{MODIFIER_APOSTROPHE}t deliver there.", DELIVERY)

    result = _verify(_yes("Yes, but we don't deliver there"), transcript, DELIVERY, cfg)

    assert result == (UNKNOWN, _downgrade(DELIVERY, "negated"))


def test_t5_4_a_no_answer_may_quote_a_negation(cfg: PolicyConfig) -> None:
    transcript = _exchange("We don't have it in stock, sorry.", STOCK)
    claim = _claim(AnswerValue.NO, "We don't have it in stock", 1)

    assert _verify(claim, transcript, STOCK, cfg) == (claim, None)


@pytest.mark.parametrize("word", ["note", "know", "nothing", "another"])
def test_negation_tokens_match_whole_words_only(cfg: PolicyConfig, word: str) -> None:
    transcript = _exchange(f"Please {word} that we deliver to that zip.", DELIVERY)
    claim = _yes(f"Please {word} that we deliver to that zip")

    assert _verify(claim, transcript, DELIVERY, cfg) == (claim, None)


def test_a_quote_matches_whole_words_only(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yesterday we sold the last one.", STOCK)

    result = _verify(_yes("Yes"), transcript, STOCK, cfg)

    assert result == (UNKNOWN, _downgrade(STOCK, "quote_not_in_cited_turn"))


def test_t5_4_bare_yes_after_a_compound_question_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yes.", STOCK, DELIVERY)

    assert _verify(_yes("Yes."), transcript, STOCK, cfg) == (
        UNKNOWN,
        _downgrade(STOCK, NOT_A_SINGLE_QUESTION),
    )


def test_a_long_quote_after_a_compound_question_is_still_unknown_for_every_field(
    cfg: PolicyConfig,
) -> None:
    transcript = _exchange("Yes, we can do all of that for you.", STOCK, DELIVERY)
    claim = _yes("we can do all of that for you")

    assert _verify(claim, transcript, STOCK, cfg) == (
        UNKNOWN,
        _downgrade(STOCK, NOT_A_SINGLE_QUESTION),
    )
    assert _verify(claim, transcript, DELIVERY, cfg) == (
        UNKNOWN,
        _downgrade(DELIVERY, NOT_A_SINGLE_QUESTION),
    )


def test_an_answer_about_one_field_cannot_support_another_field(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yes, we have that wheelchair in stock.", STOCK)
    claim = _yes("we have that wheelchair in stock")

    assert _verify(claim, transcript, STOCK, cfg) == (claim, None)
    assert _verify(claim, transcript, DELIVERY, cfg) == (
        UNKNOWN,
        _downgrade(DELIVERY, NOT_A_SINGLE_QUESTION),
    )
    assert _verify(claim, transcript, ASSIGNMENT, cfg)[0] == UNKNOWN


def test_a_compound_question_with_one_question_mark_and_one_tag_is_not_a_single_question(
    cfg: PolicyConfig,
) -> None:
    transcript = (
        _agent(0, "Do you have the K0001 in stock, and do you deliver to ZIP 60625?", STOCK),
        _cp(1, "Yes."),
    )

    assert _verify(_yes("Yes."), transcript, STOCK, cfg) == (
        UNKNOWN,
        _downgrade(STOCK, NOT_A_SINGLE_QUESTION),
    )


def test_a_tag_naming_a_field_the_question_text_never_asks_about_is_rejected(
    cfg: PolicyConfig,
) -> None:
    transcript = (_agent(0, "Do you deliver on Saturdays?", DELIVERY), _cp(1, "Yes, we do."))

    assert _verify(_yes("Yes, we do."), transcript, DELIVERY, cfg) == (
        UNKNOWN,
        _downgrade(DELIVERY, NOT_A_SINGLE_QUESTION),
    )


def test_a_question_matching_the_field_keywords_without_the_tag_is_rejected(
    cfg: PolicyConfig,
) -> None:
    transcript = (_agent(0, QUESTIONS[STOCK]), _cp(1, "Yes, we do."))

    assert _verify(_yes("Yes, we do."), transcript, STOCK, cfg)[1] == _downgrade(
        STOCK, NOT_A_SINGLE_QUESTION
    )


def test_t5_4_bare_yes_after_a_single_question_stays_yes(cfg: PolicyConfig) -> None:
    transcript = _exchange("Yes.", STOCK)

    assert _verify(_yes("Yes."), transcript, STOCK, cfg) == (_yes("Yes."), None)


def test_t5_4_bare_yes_with_no_preceding_agent_turn_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = (_cp(0, "Yes."),)

    assert _verify(_yes("Yes.", 0), transcript, STOCK, cfg)[0] == UNKNOWN


def test_a_reply_answers_the_nearest_preceding_agent_turn(cfg: PolicyConfig) -> None:
    transcript = (
        _agent(0, "Is K0001 in stock and do you deliver?", STOCK, DELIVERY),
        _cp(1, "Hold on."),
        _agent(2, "Is K0001 in stock?", STOCK),
        _cp(3, "Yes."),
        _cp(4, "Yes, we have it."),
    )

    assert _verify(_yes("Yes.", 3), transcript, STOCK, cfg)[1] is None
    assert _verify(_yes("Yes, we have it", 4), transcript, STOCK, cfg)[1] is None
    assert _verify(_yes("Hold on", 1), transcript, STOCK, cfg)[1] == _downgrade(
        STOCK, NOT_A_SINGLE_QUESTION
    )


def test_unknown_answers_pass_through_untouched(cfg: PolicyConfig) -> None:
    claim = Answer(value=AnswerValue.UNKNOWN, detail="vague")

    assert _verify(claim, (), STOCK, cfg) == (claim, None)


def test_quote_matching_ignores_case_whitespace_edge_punctuation_and_curly_quotes(
    cfg: PolicyConfig,
) -> None:
    transcript = _exchange(f"We don{CURLY_APOSTROPHE}t have it in stock, sorry.", STOCK)
    claim = _claim(
        AnswerValue.NO,
        f"  {OPEN_QUOTE}WE  DON{CURLY_APOSTROPHE}T have it in STOCK,{CLOSE_QUOTE} ",
        1,
    )

    assert _verify(claim, transcript, STOCK, cfg) == (claim, None)


def test_normalise_collapses_whitespace_and_trims_edge_punctuation() -> None:
    assert normalise('  "Yes,   we do!" ') == "yes, we do"


def test_soft_fields_need_the_same_evidence(cfg: PolicyConfig) -> None:
    transcript = _exchange("Our earliest delivery is 2 business days.", EARLIEST)

    result = _verify(_yes("two business days"), transcript, EARLIEST, cfg)

    assert result == (UNKNOWN, _downgrade(EARLIEST, "quote_not_in_cited_turn"))


def test_a_detail_with_a_number_missing_from_the_quote_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = _exchange("Our earliest delivery is 9 business days.", EARLIEST)
    claim = _yes("Our earliest delivery is 9 business days", detail="1 business day")

    assert _verify(claim, transcript, EARLIEST, cfg) == (
        UNKNOWN,
        _downgrade(EARLIEST, "detail_not_in_quote"),
    )


@pytest.mark.parametrize("detail", ["3 business days", "three business days", "business days"])
def test_a_detail_whose_numbers_the_quote_states_stays_yes(cfg: PolicyConfig, detail: str) -> None:
    transcript = _exchange("Our earliest delivery is three business days.", EARLIEST)
    claim = _yes("Our earliest delivery is three business days", detail=detail)

    assert _verify(claim, transcript, EARLIEST, cfg) == (claim, None)


def test_numbers_in_reads_digits_and_number_words_up_to_twenty() -> None:
    assert numbers_in("Within 2 days, maybe Three, not twenty or someone") == {2, 3, 20}


def _commit_transcript(question: str, reply: str) -> tuple[Turn, ...]:
    return (_agent(0, question), _cp(1, reply))


@pytest.mark.parametrize("reply", ["Sure, got it.", "CNF-123456.", "Yes."])
def test_a_bare_commit_fact_after_exactly_one_question_stays_yes(
    cfg: PolicyConfig, reply: str
) -> None:
    transcript = _commit_transcript("Can you place referral MM-ABC123?", reply)
    claim = _yes(reply)

    assert verify_commit_fact(claim, transcript, ACCEPTED, cfg.evidence) == claim


@pytest.mark.parametrize(
    "question",
    [
        "Please place referral MM-ABC123.",
        "Can you place referral MM-ABC123? And what is your fax number?",
        "Can you place referral MM-ABC123 and give me your fax number?",
    ],
)
def test_a_bare_commit_fact_after_zero_or_two_questions_becomes_unknown(
    cfg: PolicyConfig, question: str
) -> None:
    transcript = _commit_transcript(question, "Sure, got it.")

    assert verify_commit_fact(_yes("Sure, got it."), transcript, ACCEPTED, cfg.evidence) == UNKNOWN


def test_a_long_commit_fact_also_needs_a_single_question_about_its_own_topic(
    cfg: PolicyConfig,
) -> None:
    claim = _yes("Yes, we accepted referral MM-ABC123")
    compound = _commit_transcript("Place it? And your fax?", "Yes, we accepted referral MM-ABC123.")
    fax_question = _commit_transcript(
        "What is your fax number?", "Yes, we accepted referral MM-ABC123."
    )

    assert verify_commit_fact(claim, compound, ACCEPTED, cfg.evidence) == UNKNOWN
    assert verify_commit_fact(claim, fax_question, ACCEPTED, cfg.evidence) == UNKNOWN


def test_an_acceptance_cannot_be_cited_from_the_reply_to_the_stock_or_fax_question(
    cfg: PolicyConfig,
) -> None:
    reply = "Sure, we can do that for you."

    for question in ("What is your fax number?", "Do you have the wheelchair in stock?"):
        transcript = _commit_transcript(question, reply)
        assert verify_commit_fact(_yes(reply), transcript, ACCEPTED, cfg.evidence) == UNKNOWN


def test_a_commit_fact_with_no_preceding_agent_turn_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = (_cp(0, "Yes, we accepted referral MM-ABC123."),)

    assert (
        verify_commit_fact(_yes("we accepted referral", 0), transcript, ACCEPTED, cfg.evidence)
        == UNKNOWN
    )


def test_a_commit_fact_answers_the_agent_turn_before_it_not_the_last_one(
    cfg: PolicyConfig,
) -> None:
    transcript = (
        _agent(0, "Can you place referral MM-ABC123?"),
        _cp(1, "Sure."),
        _agent(2, "What is your fax? And your direct line?"),
        _cp(3, "Our fax is 555-0142."),
    )

    assert verify_commit_fact(_yes("Sure."), transcript, ACCEPTED, cfg.evidence) == _yes("Sure.")


def test_a_commit_fact_detail_with_a_number_missing_from_the_quote_becomes_unknown(
    cfg: PolicyConfig,
) -> None:
    transcript = _commit_transcript("When will you call the patient?", "Within 10 business days.")
    claim = _yes("Within 10 business days", detail="within 1 business day")

    assert verify_commit_fact(claim, transcript, CommitFact.PROMISE, cfg.evidence) == UNKNOWN


def test_a_negated_commit_fact_claimed_as_yes_becomes_unknown(cfg: PolicyConfig) -> None:
    transcript = _commit_transcript("Can you place referral MM-ABC123?", "We cannot take new ones.")

    claim = _yes("We cannot take new ones")

    assert verify_commit_fact(claim, transcript, ACCEPTED, cfg.evidence) == UNKNOWN


def _values(**given: AnswerValue) -> dict[SupplierField, Answer]:
    return {SupplierField(name): Answer(value=value) for name, value in given.items()}


def test_compare_hard_agreement_has_no_disputes() -> None:
    everything = _values(**{f.value: AnswerValue.YES for f in HARD_FIELD_ORDER})

    assert compare_hard(everything, dict(everything)) == ()


def test_compare_hard_counts_unknown_against_yes_as_a_dispute() -> None:
    extracted = _values(k0001_in_stock=AnswerValue.YES, delivers_to_patient_zip=AnswerValue.YES)
    blind = _values(k0001_in_stock=AnswerValue.UNKNOWN, delivers_to_patient_zip=AnswerValue.YES)

    assert compare_hard(extracted, blind) == (STOCK,)


def test_compare_hard_treats_a_missing_field_as_unknown_and_reports_in_field_order() -> None:
    extracted = _values(
        delivers_to_patient_zip=AnswerValue.YES, accepts_medicare_assignment=AnswerValue.NO
    )
    blind = _values(accepts_medicare_assignment=AnswerValue.YES)

    assert compare_hard(extracted, blind) == (
        SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT,
        DELIVERY,
    )


def test_compare_hard_ignores_soft_fields() -> None:
    extracted = _values(contact_name=AnswerValue.YES)

    assert compare_hard(extracted, {}) == ()
