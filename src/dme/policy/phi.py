import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum

from dme.domain.models import CallPurpose, Intake, Speaker, Turn

STREET_SEPARATOR = ","
MBI_LETTER = "AC-HJKMNP-RT-Y"
MBI_SEPARATOR = r"[-\s]?"
MIN_LOCAL_PHONE_DIGITS = 7
MONTH_NAME = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
DIRECTIONALS = {
    "n": ("n", "north"),
    "s": ("s", "south"),
    "e": ("e", "east"),
    "w": ("w", "west"),
    "ne": ("ne", "northeast"),
    "nw": ("nw", "northwest"),
    "se": ("se", "southeast"),
    "sw": ("sw", "southwest"),
}
STREET_SUFFIXES = {
    "ave": ("ave", "avenue"),
    "st": ("st", "street"),
    "rd": ("rd", "road"),
    "blvd": ("blvd", "boulevard"),
    "dr": ("dr", "drive"),
    "ln": ("ln", "lane"),
    "ct": ("ct", "court"),
}
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
LOCAL_PHONE_PATTERN = re.compile(r"(?<!\d)\d{3}-\d{4}(?!\d)")
DOB_PATTERNS = (
    re.compile(r"(?<!\d)\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\d)"),
    re.compile(r"(?<!\d)\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})(?!\d)"),
    re.compile(r"(?<!\d)\d{1,2}\.\d{1,2}\.\d{4}(?!\d)"),
    re.compile(rf"\b{MONTH_NAME}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(
        rf"(?<!\d)\d{{1,2}}(?:st|nd|rd|th)?[\s-]+(?:of\s+)?{MONTH_NAME}\b\.?[\s,-]+\d{{4}}(?!\d)",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<!\d)\d{4}\.\d{1,2}\.\d{1,2}(?!\d)"),
)
MBI_PATTERN = re.compile(
    rf"(?<![0-9A-Za-z])[1-9][{MBI_LETTER}][{MBI_LETTER}0-9][0-9]{MBI_SEPARATOR}"
    rf"[{MBI_LETTER}][{MBI_LETTER}0-9][0-9]{MBI_SEPARATOR}"
    rf"[{MBI_LETTER}]{{2}}[0-9]{{2}}(?![0-9A-Za-z])",
    re.IGNORECASE,
)


def _variants(token: str, table: Mapping[str, tuple[str, ...]]) -> str | None:
    forms = table.get(token.lower().rstrip("."))
    return "|".join(forms) if forms else None


def street_pattern(street: str) -> re.Pattern[str] | None:
    tokens = street.split()
    if len(tokens) < 2 or not tokens[0].isdigit():
        return None
    number, rest = tokens[0], tokens[1:]
    direction = _variants(rest[0], DIRECTIONALS) if len(rest) > 1 else None
    if direction:
        rest = rest[1:]
    suffix = _variants(rest[-1], STREET_SUFFIXES) if len(rest) > 1 else None
    if suffix:
        rest = rest[:-1]
    name = r"\s+".join(re.escape(token) for token in rest)
    optional_direction = rf"(?:(?:{direction})\.?\s+)?" if direction else ""
    optional_suffix = rf"(?:\s+(?:{suffix})\b\.?)?" if suffix else ""
    return re.compile(rf"\b{number}\s+{optional_direction}{name}{optional_suffix}", re.IGNORECASE)


def date_forms(day: date) -> tuple[str, ...]:
    return (
        day.isoformat(),
        f"{day.month}/{day.day}/{day.year}",
        f"{day:%m/%d/%Y}",
        f"{day:%B} {day.day}, {day.year}",
    )


def street_of(address: str) -> str:
    return address.split(STREET_SEPARATOR)[0]


class PhiKind(StrEnum):
    NAME = "NAME"
    DOB = "DOB"
    MBI = "MBI"
    STREET = "STREET"
    PHONE = "PHONE"
    DOB_SHAPED = "DOB_SHAPED"
    MBI_SHAPED = "MBI_SHAPED"


class IdentityStatus(StrEnum):
    UNCONFIRMED = "UNCONFIRMED"
    CONFIRMED = "CONFIRMED"


NO_PHI: frozenset[PhiKind] = frozenset()
_K = PhiKind
COMMIT_ALLOWED = frozenset({_K.NAME, _K.DOB, _K.MBI, _K.STREET, _K.DOB_SHAPED, _K.MBI_SHAPED})
PCP_ALLOWED = frozenset({_K.NAME, _K.DOB, _K.DOB_SHAPED})
CONFIRMED_PATIENT_ALLOWED = frozenset({_K.NAME, _K.STREET, _K.DOB_SHAPED})

# D10
ALLOWED_BY_PURPOSE: dict[CallPurpose, frozenset[PhiKind]] = {
    CallPurpose.QUALIFY: NO_PHI,
    CallPurpose.CLARIFY: NO_PHI,
    CallPurpose.REQUALIFY: NO_PHI,
    CallPurpose.COMMIT: COMMIT_ALLOWED,
    CallPurpose.HANDOFF_CONFIRM: COMMIT_ALLOWED,
    CallPurpose.CHECK_IN: COMMIT_ALLOWED,
    CallPurpose.PCP_ORDER: PCP_ALLOWED,
    CallPurpose.PCP_CONFIRM: PCP_ALLOWED,
    CallPurpose.PCP_FOLLOW_UP: PCP_ALLOWED,
    CallPurpose.PCP_CLARIFY: PCP_ALLOWED,
}


def _allowed_kinds(purpose: CallPurpose, identity: IdentityStatus) -> frozenset[PhiKind]:
    if purpose is CallPurpose.PATIENT_UPDATE:
        return CONFIRMED_PATIENT_ALLOWED if identity is IdentityStatus.CONFIRMED else NO_PHI
    return ALLOWED_BY_PURPOSE[purpose]


@dataclass(frozen=True)
class PatientIdentifiers:
    name: str
    dob: date
    mbi: str
    street: str

    @classmethod
    def from_intake(cls, intake: Intake) -> "PatientIdentifiers":
        return cls(
            name=intake.patient.name,
            dob=intake.synthetic.dob,
            mbi=intake.synthetic.mbi,
            street=street_of(intake.patient.address),
        )


@dataclass(frozen=True)
class DisclosurePolicy:
    purpose: CallPurpose
    identifiers: PatientIdentifiers
    allowed: frozenset[PhiKind]
    exempt_numbers: tuple[str, ...] = field(default=())

    @classmethod
    def for_call(
        cls,
        purpose: CallPurpose,
        intake: Intake,
        identity: IdentityStatus = IdentityStatus.UNCONFIRMED,
    ) -> "DisclosurePolicy":
        return cls(
            purpose=purpose,
            identifiers=PatientIdentifiers.from_intake(intake),
            allowed=_allowed_kinds(purpose, identity),
        )

    def exempting(self, *numbers: str) -> "DisclosurePolicy":
        return replace(self, exempt_numbers=(*self.exempt_numbers, *numbers))


def call_policy(
    purpose: CallPurpose,
    intake: Intake,
    exempt_numbers: Sequence[str],
    counterparty_texts: Sequence[str],
) -> DisclosurePolicy:
    spoken = phone_numbers_in(" ".join(counterparty_texts))
    spoken_by_counterparty = tuple(n for n in spoken if not _is_patient_number(n, intake))
    return DisclosurePolicy.for_call(purpose, intake).exempting(
        *exempt_numbers, *spoken_by_counterparty
    )


def digits_of(text: str) -> str:
    return re.sub(r"\D", "", text)


def _word_hit(text: str, literal: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(literal)}(?!\w)", text, re.IGNORECASE) is not None


def _name_hits(text: str, identifiers: PatientIdentifiers) -> set[PhiKind]:
    parts = (identifiers.name, *identifiers.name.split())
    return {PhiKind.NAME} if any(_word_hit(text, part) for part in parts) else set()


def _street_hits(text: str, identifiers: PatientIdentifiers) -> set[PhiKind]:
    pattern = street_pattern(identifiers.street)
    hit = pattern is not None and pattern.search(text) is not None
    return {PhiKind.STREET} if hit else set()


def _dob_hits(text: str, identifiers: PatientIdentifiers) -> set[PhiKind]:
    literals = {form.casefold() for form in date_forms(identifiers.dob)}
    matches = [m.group(0) for pattern in DOB_PATTERNS for m in pattern.finditer(text)]
    return {
        PhiKind.DOB if match.casefold() in literals else PhiKind.DOB_SHAPED for match in matches
    }


def _compact(token: str) -> str:
    return re.sub(r"[-\s]", "", token).upper()


def _mbi_hits(text: str, identifiers: PatientIdentifiers) -> set[PhiKind]:
    own = _compact(identifiers.mbi)
    return {
        PhiKind.MBI if _compact(m.group(0)) == own else PhiKind.MBI_SHAPED
        for m in MBI_PATTERN.finditer(text)
    }


def _is_patient_number(number: str, intake: Intake) -> bool:
    return _is_exempt(number, [intake.pcp.phone]) or _is_exempt(intake.pcp.phone, [number])


def _is_exempt(number: str, exempt_numbers: Sequence[str]) -> bool:
    digits = digits_of(number)
    return len(digits) >= MIN_LOCAL_PHONE_DIGITS and any(
        digits_of(exempt).endswith(digits) for exempt in exempt_numbers
    )


def phone_numbers_in(text: str) -> tuple[str, ...]:
    return tuple(m.group(0) for p in (PHONE_PATTERN, LOCAL_PHONE_PATTERN) for m in p.finditer(text))


def _phone_hits(text: str, exempt_numbers: Sequence[str]) -> set[PhiKind]:
    found = phone_numbers_in(text)
    unexempt = any(not _is_exempt(number, exempt_numbers) for number in found)
    return {PhiKind.PHONE} if unexempt else set()


def _hits(text: str, policy: DisclosurePolicy) -> set[PhiKind]:
    ids = policy.identifiers
    return (
        _name_hits(text, ids)
        | _street_hits(text, ids)
        | _dob_hits(text, ids)
        | _mbi_hits(text, ids)
        | _phone_hits(text, policy.exempt_numbers)
    )


def scan(agent_turns: Sequence[Turn], policy: DisclosurePolicy) -> tuple[str, ...]:
    text = "\n".join(turn.text for turn in agent_turns if turn.speaker is Speaker.AGENT)
    violations = _hits(text, policy) - policy.allowed
    return tuple(kind.value for kind in PhiKind if kind in violations)
