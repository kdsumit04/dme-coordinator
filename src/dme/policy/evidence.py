import re
import string
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cache

from dme.config import Evidence
from dme.domain.models import (
    HARD_FIELDS,
    Answer,
    AnswerDowngrade,
    AnswerValue,
    CommitFact,
    Speaker,
    SupplierField,
    Turn,
)

HARD_FIELD_ORDER = tuple(field for field in SupplierField if field in HARD_FIELDS)
CURLY_QUOTES = {
    0x2018: "'",
    0x2019: "'",
    0x02BC: "'",
    0x201C: '"',
    0x201D: '"',
}
CONTRACTION_SUFFIX_PREFIX = "n'"
QUESTION_MARK = "?"
NUMBER_WORDS = {
    word: value
    for value, word in enumerate(
        [
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ],
        start=1,
    )
}
NUMBER_PATTERN = re.compile(rf"\d+|(?<![\w'])(?:{'|'.join(NUMBER_WORDS)})(?![\w'])")


class DowngradeReason(StrEnum):
    MISSING_EVIDENCE = "missing_evidence"
    QUOTE_NOT_IN_TURN = "quote_not_in_cited_turn"
    SPEAKER_NOT_ALLOWED = "speaker_not_allowed"
    NEGATED = "negated"
    NOT_A_SINGLE_QUESTION = "bare_affirmative_without_single_question"
    DETAIL_NOT_IN_QUOTE = "detail_not_in_quote"


@dataclass(frozen=True)
class Citation:
    turn: Turn
    answered: Turn | None
    quote: str


def _fold(text: str) -> str:
    return " ".join(text.translate(CURLY_QUOTES).casefold().split())


def normalise(text: str) -> str:
    return _fold(text).strip(string.punctuation + string.whitespace)


def numbers_in(text: str) -> frozenset[int]:
    found = NUMBER_PATTERN.findall(_fold(text))
    return frozenset(int(n) if n.isdigit() else NUMBER_WORDS[n] for n in found)


def _contains_words(text: str, quote: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(quote)}(?!\w)", text) is not None


def _answered_turn(transcript: Sequence[Turn], position: int) -> Turn | None:
    return next(
        (t for t in reversed(transcript[:position]) if t.speaker is Speaker.AGENT),
        None,
    )


def _cite(answer: Answer, transcript: Sequence[Turn]) -> Citation | None:
    quote = normalise(answer.evidence_quote or "")
    for position, turn in enumerate(transcript):
        if (
            turn.index == answer.evidence_turn
            and quote
            and _contains_words(_fold(turn.text), quote)
        ):
            return Citation(turn, _answered_turn(transcript, position), quote)
    return None


@cache
def _negation_pattern(tokens: tuple[str, ...]) -> re.Pattern[str]:
    parts = []
    for token in sorted(_fold(t) for t in tokens):
        escaped = re.escape(token)
        if token.startswith(CONTRACTION_SUFFIX_PREFIX):
            parts.append(rf"\w{escaped}(?!\w)")
        else:
            parts.append(rf"(?<![\w']){escaped}(?![\w'])")
    return re.compile("|".join(parts))


def _negated(citation: Citation, rules: Evidence) -> bool:
    return _negation_pattern(rules.negation_tokens).search(_fold(citation.turn.text)) is not None


def _detail_unsupported(answer: Answer, citation: Citation) -> bool:
    return not numbers_in(answer.detail or "") <= numbers_in(citation.quote)


def _mentions(text: str, keywords: Sequence[str]) -> bool:
    return any(_contains_words(text, _fold(keyword)) for keyword in keywords)


def _asked_alone(asking: Turn | None, topic: str, rules: Evidence) -> bool:
    if asking is None:
        return False
    text = _fold(asking.text)
    if text.count(QUESTION_MARK) != 1:
        return False
    others = (words for other, words in rules.field_keywords.items() if other != topic)
    return _mentions(text, rules.field_keywords[topic]) and not any(
        _mentions(text, words) for words in others
    )


def _tagged_alone(asking: Turn | None, field: SupplierField) -> bool:
    return asking is not None and asking.asks == (field,)


def _grounding_failure(answer: Answer, citation: Citation | None) -> DowngradeReason | None:
    if answer.evidence_quote is None or answer.evidence_turn is None:
        return DowngradeReason.MISSING_EVIDENCE
    if citation is None:
        return DowngradeReason.QUOTE_NOT_IN_TURN
    if citation.turn.speaker is not Speaker.COUNTERPARTY:
        return DowngradeReason.SPEAKER_NOT_ALLOWED
    return None


def _content_failure(answer: Answer, citation: Citation, rules: Evidence) -> DowngradeReason | None:
    if answer.value is AnswerValue.YES and _negated(citation, rules):
        return DowngradeReason.NEGATED
    if _detail_unsupported(answer, citation):
        return DowngradeReason.DETAIL_NOT_IN_QUOTE
    return None


def _failure(
    answer: Answer,
    transcript: Sequence[Turn],
    asked: Callable[[Turn | None], bool],
    rules: Evidence,
) -> DowngradeReason | None:
    citation = _cite(answer, transcript)
    failure = _grounding_failure(answer, citation)
    if failure is not None or citation is None:
        return failure
    content = _content_failure(answer, citation, rules)
    if content is not None:
        return content
    return None if asked(citation.answered) else DowngradeReason.NOT_A_SINGLE_QUESTION


# D11
def verify(
    answer: Answer, transcript: Sequence[Turn], field: SupplierField, rules: Evidence
) -> tuple[Answer, AnswerDowngrade | None]:
    if answer.value is AnswerValue.UNKNOWN:
        return answer, None

    def asked(turn: Turn | None) -> bool:
        return _tagged_alone(turn, field) and _asked_alone(turn, field.value, rules)

    reason = _failure(answer, transcript, asked, rules)
    if reason is None:
        return answer, None
    return Answer(value=AnswerValue.UNKNOWN), AnswerDowngrade(field=field, reason=reason.value)


# D11
def verify_commit_fact(
    answer: Answer, transcript: Sequence[Turn], fact: CommitFact, rules: Evidence
) -> Answer:
    if answer.value is AnswerValue.UNKNOWN:
        return answer

    def asked(turn: Turn | None) -> bool:
        return _asked_alone(turn, fact.value, rules)

    reason = _failure(answer, transcript, asked, rules)
    return answer if reason is None else Answer(value=AnswerValue.UNKNOWN)


def value_of(answers: Mapping[SupplierField, Answer], field: SupplierField) -> AnswerValue:
    answer = answers.get(field)
    return AnswerValue.UNKNOWN if answer is None else answer.value


# D12
def compare_hard(
    extracted: Mapping[SupplierField, Answer], blind: Mapping[SupplierField, Answer]
) -> tuple[SupplierField, ...]:
    return tuple(
        field
        for field in HARD_FIELD_ORDER
        if value_of(extracted, field) is not value_of(blind, field)
    )
