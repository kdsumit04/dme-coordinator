import hashlib
import re
from typing import NewType

from dme.domain.models import ActivitySubject

CaseId = NewType("CaseId", str)
SupplierId = NewType("SupplierId", str)
EscalationId = NewType("EscalationId", str)
CallId = NewType("CallId", str)
ActivityKey = NewType("ActivityKey", str)

CROCKFORD_BASE32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CASE_REF_PREFIX = "MM-"
CASE_REF_LENGTH = 6
BITS_PER_CHARACTER = 5
CASE_REF_BITS = CASE_REF_LENGTH * BITS_PER_CHARACTER
DIGEST_BYTES_USED = 4
CASE_ID_PATTERN = re.compile(r"[a-z0-9_-]{1,64}")


class InvalidCaseId(ValueError):
    pass


def parse_case_id(raw: str) -> CaseId:
    if not CASE_ID_PATTERN.fullmatch(raw):
        raise InvalidCaseId(f"case id {raw!r} must match {CASE_ID_PATTERN.pattern}")
    return CaseId(raw)


def case_ref(case_id: CaseId) -> str:
    digest = hashlib.sha256(case_id.encode()).digest()[:DIGEST_BYTES_USED]
    top_bits = int.from_bytes(digest, "big") >> (DIGEST_BYTES_USED * 8 - CASE_REF_BITS)
    characters = (
        CROCKFORD_BASE32[(top_bits >> shift) & (len(CROCKFORD_BASE32) - 1)]
        for shift in range(CASE_REF_BITS - BITS_PER_CHARACTER, -1, -BITS_PER_CHARACTER)
    )
    return CASE_REF_PREFIX + "".join(characters)


def activity_key(case_id: CaseId, subject: ActivitySubject, n: int) -> ActivityKey:
    return ActivityKey(f"{case_id}:{subject.kind.value}:{subject.target_id}:{n}")
