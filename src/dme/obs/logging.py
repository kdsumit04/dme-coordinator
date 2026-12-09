import logging
import re
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

import structlog

from dme.domain.models import Intake
from dme.policy.phi import (
    DOB_PATTERNS,
    LOCAL_PHONE_PATTERN,
    MBI_PATTERN,
    PHONE_PATTERN,
    date_forms,
    street_of,
    street_pattern,
)

REDACTED = "[REDACTED]"
API_KEY_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_-]+")
PATTERN_CLASSES = (PHONE_PATTERN, LOCAL_PHONE_PATTERN, *DOB_PATTERNS, MBI_PATTERN, API_KEY_PATTERN)


@dataclass(frozen=True)
class RedactionPolicy:
    literals: tuple[str, ...]
    street: re.Pattern[str] | None = None

    @classmethod
    def from_intake(cls, intake: Intake) -> "RedactionPolicy":
        street = street_of(intake.patient.address)
        literals = (
            intake.patient.name,
            *intake.patient.name.split(),
            street,
            intake.synthetic.mbi,
            intake.pcp.phone,
            *date_forms(intake.synthetic.dob),
        )
        longest_first = sorted({text for text in literals if text.strip()}, key=len, reverse=True)
        return cls(tuple(longest_first), street_pattern(street))

    def redact(self, event_dict: Mapping[str, Any]) -> dict[str, Any]:
        return {
            self._redact_value(key): self._redact_value(value) for key, value in event_dict.items()
        }

    def __call__(
        self, _logger: object, _method_name: str, event_dict: MutableMapping[str, Any]
    ) -> MutableMapping[str, Any]:
        return self.redact(event_dict)

    def _redact_value(self, value: object) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, str):
            return self._redact_text(value)
        if isinstance(value, Mapping):
            return {
                self._redact_value(key): self._redact_value(item) for key, item in value.items()
            }
        if isinstance(value, list | tuple | set | frozenset):
            return [self._redact_value(item) for item in value]
        return self._redact_converted(value)

    def _redact_converted(self, value: object) -> Any:
        text = _as_text(value)
        redacted = self._redact_text(text)
        keeps_type = isinstance(value, int | float) and redacted == text
        return value if keeps_type else redacted

    def _redact_text(self, text: str) -> str:
        for literal in self.literals:
            text = re.sub(re.escape(literal), REDACTED, text, flags=re.IGNORECASE)
        if self.street is not None:
            text = self.street.sub(REDACTED, text)
        for pattern in PATTERN_CLASSES:
            text = pattern.sub(REDACTED, text)
        return text


def _as_text(value: object) -> str:
    return repr(value) if isinstance(value, bytes | bytearray) else str(value)


def configure_logging(redaction: RedactionPolicy, level: int = logging.INFO) -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.format_exc_info,
            redaction,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        cache_logger_on_first_use=False,
    )
