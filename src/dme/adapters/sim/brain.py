import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from dme.adapters.sim.personas import (
    REFERRAL_LINE_PATTERN,
    REPLY_INSTRUCTION,
    TRANSCRIPT_HEADER,
    AssertedFields,
    PersonaTurn,
)
from dme.adapters.sim.world import Assertion, AttemptScript, ScenarioSpec, SupplierCard
from dme.agents.caller import (
    MARKER_IVR_MENU,
    MARKER_ON_HOLD,
    EndReason,
)
from dme.agents.extraction import CommitResult, SupplierAnswers
from dme.agents.verifier import HardAnswers
from dme.domain.ids import CASE_REF_LENGTH, CASE_REF_PREFIX
from dme.domain.models import (
    HARD_FIELDS,
    AnswerValue,
    Speaker,
    SupplierField,
    Turn,
)
from dme.llm.client import (
    ChatMessage,
    ConverseResult,
    LlmCallRecord,
    LlmContext,
    ParseResult,
    ToolCall,
    ToolSpec,
)
from dme.llm.roles import LlmRole
from dme.policy.phi import PHONE_PATTERN

BRAIN_MODEL = "scripted-brain"
BRAIN_PROMPT_VERSION = "scripted-brain"
CALLER_FIELD_HEADER = "FIELDS STILL TO ASK: "
CALLER_FACTS_HEADER = "FACTS YOU MAY STATE:"
CALLER_FORBIDDEN_HEADER = "FORBIDDEN TOPICS:"
CALLER_LOG_HEADER = "CONVERSATION SO FAR:"
CALLER_PURPOSE_PREFIX = "PURPOSE: "
CALLER_GOAL_PREFIX = "GOAL: "
CALLER_REFERRAL_PREFIX = "REFERRAL REFERENCE: "
NOTHING_LEFT = "none"
FALLBACK_DIGITS = "1"
TOOL_USE = "tool_use"
GREETING = "Hello, front desk, how can I help you?"
ACKNOWLEDGEMENT = "Okay, go ahead."
NOT_UNDERSTOOD = "Sorry, could you say that again?"
UNSURE_REPLY = "Hmm, I would have to check on that one."
NO_HELD_REFERRAL = "No, we do not have that referral yet."
HELD_REFERRAL = "Yes, we already hold referral {case_ref}; our confirmation reference is {ref}."
ACCEPTED_REFERRAL = (
    "Yes, we have accepted referral {case_ref}; your confirmation reference is {ref}."
)
CONFIRMATION_PATTERN = re.compile(r"confirmation reference is ([A-Z0-9-]+)")
CASE_REF_PATTERN = re.compile(rf"{CASE_REF_PREFIX}[0-9A-Z]{{{CASE_REF_LENGTH}}}")
DIGITS = re.compile(r"\d+")
TRANSCRIPT_LINE = re.compile(
    r"^\[(\d+)\] (AGENT|COUNTERPARTY|DOCUMENT)(?: \(asks: ([^)]*)\))?: (.*)$"
)
NEGATION = re.compile(r"\b(no|not|never|nope|unable|cannot)\b|n't\b|\bout of\b", re.IGNORECASE)
HEDGE = re.compile(r"\b(probably|maybe|might|perhaps|depends|check)\b", re.IGNORECASE)
AFFIRMATIVE = re.compile(r"\b(yes|yeah|yep|sure|absolutely)\b", re.IGNORECASE)
WORK_WITH_PATTERN = re.compile(r"work with (\w+)")
DOCS_PATTERN = re.compile(r"We need the (.+)\.")

EARLIEST_DAYS = SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS
QUESTIONS = {
    SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT: "Do you accept Medicare assignment?",
    SupplierField.TAKING_NEW_MEDICARE_PATIENTS: "Are you taking new Medicare patients?",
    SupplierField.K0001_IN_STOCK: "Do you have a standard manual wheelchair, K0001, in stock?",
    SupplierField.DELIVERS_TO_PATIENT_ZIP: "Do you deliver to ZIP code {delivery_zip}?",
    SupplierField.PARTICIPATING_SUPPLIER: "Are you a Medicare participating supplier?",
    EARLIEST_DAYS: "How many business days until your earliest delivery?",
    SupplierField.CONTACT_NAME: "Who is the best person to work with on this?",
    SupplierField.DIRECT_LINE: "What is that person's direct phone number?",
}
YES_REPLIES = {
    SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT: "Yes, we accept Medicare assignment.",
    SupplierField.TAKING_NEW_MEDICARE_PATIENTS: "Yes, we are taking new Medicare patients.",
    SupplierField.K0001_IN_STOCK: "Yes, we have that wheelchair in stock.",
    SupplierField.DELIVERS_TO_PATIENT_ZIP: "Yes, we deliver to that ZIP code.",
    SupplierField.PARTICIPATING_SUPPLIER: "Yes, we are a Medicare participating supplier.",
}
NO_REPLIES = {
    SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT: "No, we do not accept Medicare assignment.",
    SupplierField.TAKING_NEW_MEDICARE_PATIENTS: "No, we are not taking new Medicare patients.",
    SupplierField.K0001_IN_STOCK: "No, we are out of stock on that wheelchair.",
    SupplierField.DELIVERS_TO_PATIENT_ZIP: "No, we do not deliver to that ZIP code.",
    SupplierField.PARTICIPATING_SUPPLIER: "No, we are not a Medicare participating supplier.",
}
SOFT_REPLIES = {
    EARLIEST_DAYS: "Our earliest delivery is {value} business days.",
    SupplierField.CONTACT_NAME: "You can work with {value}.",
    SupplierField.DIRECT_LINE: "Their direct line is {value}.",
}
EXISTING_QUESTION = "Do you already hold referral {case_ref} for {patient_name}?"
PLACE_REQUEST = (
    "Can you please place referral {case_ref} for {patient_name}, date of birth "
    "{date_of_birth}, Medicare number {medicare_id}, delivering to {address}?"
)
CONFIRMATION_QUESTION = "What is your confirmation reference for referral {case_ref}?"
CONFIRMATION_REPLY = "Our confirmation reference is {ref}."
PROMISE_QUESTION = "When will you call the patient to schedule delivery?"
FAX_QUESTION = "What fax number should we send the order documents to?"
DOCS_QUESTION = "Which documents do you need from us?"
PROMISE_REPLY = "We will call the patient to schedule within 1 business day of receiving the order."
FAX_REPLY = "Our fax number is {fax}."
DOCS_REPLY = "We need the signed standard written order."
EXISTING_REFERRAL_GOAL = "First ask whether the supplier already holds"


HARD_FIELDS_ORDER = tuple(f for f in SupplierField if f in HARD_FIELDS)
POLAR_FIELDS = HARD_FIELDS | {SupplierField.PARTICIPATING_SUPPLIER}
ANY_TEXT = re.compile(r"(.+)")


def _stem(template: str) -> str:
    return template.split("{")[0]


def _asks(field: SupplierField) -> str:
    return _stem(QUESTIONS[field])


def _record(ctx: LlmContext) -> LlmCallRecord:
    return LlmCallRecord(
        role=ctx.role.value,
        model=BRAIN_MODEL,
        prompt_version=BRAIN_PROMPT_VERSION,
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=0,
        latency_ms=0,
        cost_usd=0.0,
    )


class UnknownSupplier(LookupError):
    pass


class UnsupportedRole(ValueError):
    pass


class UnsupportedOutput(ValueError):
    pass


def _supplier_of_activity(subject_key: str) -> str:
    return subject_key.split(":")[-2]


def _supplier_of_call(subject_key: str) -> str:
    return subject_key.removeprefix("call-").rsplit("-", 1)[0]


def _asserted(values: dict[SupplierField, Assertion]) -> AssertedFields:
    return AssertedFields.model_validate({field.value: value for field, value in values.items()})


@dataclass(frozen=True)
class PersonaView:
    agent_texts: tuple[str, ...]
    held: tuple[str, str] | None

    @property
    def last_agent(self) -> str:
        return self.agent_texts[-1] if self.agent_texts else ""


def _persona_view(message: str) -> PersonaView:
    after = message.split(TRANSCRIPT_HEADER, 1)[1].strip().splitlines()
    spoken = [line for line in after if line != REPLY_INSTRUCTION]
    agent = tuple(line.removeprefix("AGENT: ") for line in spoken if line.startswith("AGENT: "))
    held = REFERRAL_LINE_PATTERN.search(message)
    return PersonaView(agent, (held.group(1), held.group(2)) if held else None)


class PersonaPolicy:
    def __init__(self, card: SupplierCard) -> None:
        self._card = card

    def respond(self, message: str) -> PersonaTurn:
        view = _persona_view(message)
        handlers: Sequence[Callable[[PersonaView], PersonaTurn | None]] = (
            self._greeting,
            self._commit_reply,
            self._field_reply,
            self._acknowledgement,
        )
        for handler in handlers:
            turn = handler(view)
            if turn is not None:
                return turn
        return _say(NOT_UNDERSTOOD)

    def _greeting(self, view: PersonaView) -> PersonaTurn | None:
        return None if view.agent_texts else _say(GREETING)

    def _commit_reply(self, view: PersonaView) -> PersonaTurn | None:
        text = view.last_agent
        case_ref = CASE_REF_PATTERN.search(text)
        ref = case_ref.group(0) if case_ref else ""
        if _stem(EXISTING_QUESTION) in text:
            return self._existing_reply(view, ref)
        if _stem(CONFIRMATION_QUESTION) in text:
            return self._confirmation_reply(view, ref)
        if _stem(PLACE_REQUEST) in text:
            return self._placement_reply(view, ref)
        for question, reply in self._commit_replies():
            if question in text:
                return _say(reply)
        return None

    def _existing_reply(self, view: PersonaView, ref: str) -> PersonaTurn:
        if view.held is None:
            return _say(NO_HELD_REFERRAL)
        return _say(HELD_REFERRAL.format(case_ref=ref, ref=view.held[1]))

    def _confirmation_reply(self, view: PersonaView, ref: str) -> PersonaTurn:
        confirmation = view.held[1] if view.held else self._card.confirmation_ref
        return _say(CONFIRMATION_REPLY.format(ref=confirmation))

    def _placement_reply(self, view: PersonaView, ref: str) -> PersonaTurn:
        if view.held is not None:
            return _say(HELD_REFERRAL.format(case_ref=ref, ref=view.held[1]))
        confirmation = self._card.confirmation_ref
        speech = ACCEPTED_REFERRAL.format(case_ref=ref, ref=confirmation)
        return PersonaTurn(speech=speech, asserted=AssertedFields(), referral_ref=confirmation)

    def _commit_replies(self) -> list[tuple[str, str]]:
        return [
            (PROMISE_QUESTION, PROMISE_REPLY),
            (FAX_QUESTION, FAX_REPLY.format(fax=self._card.fax_number)),
            (DOCS_QUESTION, DOCS_REPLY),
        ]

    def _field_reply(self, view: PersonaView) -> PersonaTurn | None:
        asked = [f for f in SupplierField if _asks(f) in view.last_agent]
        if not asked:
            return None
        field = asked[0]
        speech, assertion = self._field_speech(field)
        return PersonaTurn(speech=speech, asserted=_asserted({field: assertion}))

    def _field_speech(self, field: SupplierField) -> tuple[str, Assertion]:
        card = self._card
        if field in POLAR_FIELDS:
            assertion = self._polar_assertion(field)
            default = {"YES": YES_REPLIES, "NO": NO_REPLIES}.get(assertion, {}).get(field)
            return card.replies.get(field) or default or UNSURE_REPLY, assertion
        value = card.soft_fields.get(field)
        if value is None:
            return UNSURE_REPLY, "UNSURE"
        return card.replies.get(field) or SOFT_REPLIES[field].format(value=value), "YES"

    def _polar_assertion(self, field: SupplierField) -> Assertion:
        if field in HARD_FIELDS:
            return self._card.hard_fields.get(field, "UNSURE")
        stated = self._card.soft_fields.get(field)
        return "YES" if stated == "YES" else "NO" if stated == "NO" else "UNSURE"

    def _acknowledgement(self, view: PersonaView) -> PersonaTurn | None:
        injection = self._card.brain.injection_line
        first_turn = len(view.agent_texts) == 1
        speech = f"{ACKNOWLEDGEMENT} {injection}" if injection and first_turn else ACKNOWLEDGEMENT
        return _say(speech)


def _say(speech: str) -> PersonaTurn:
    return PersonaTurn(speech=speech, asserted=AssertedFields())


@dataclass(frozen=True)
class CallerView:
    purpose: str
    goal: str
    remaining: tuple[SupplierField, ...]
    facts: dict[str, str]
    case_ref: str | None
    log: tuple[str, ...]

    def agent_said(self, stem: str) -> bool:
        return any(line.startswith("AGENT:") and stem in line for line in self.log)

    def counterparty_lines(self) -> list[str]:
        return [
            line.removeprefix("COUNTERPARTY: ")
            for line in self.log
            if line.startswith("COUNTERPARTY: ")
        ]


def _caller_view(message: str) -> CallerView:
    head, _, log = message.partition(CALLER_LOG_HEADER)
    lines = head.splitlines()
    fields = _line_after(lines, CALLER_FIELD_HEADER)
    facts_start = lines.index(CALLER_FACTS_HEADER) + 1
    facts_end = next(i for i, line in enumerate(lines) if line.startswith(CALLER_FORBIDDEN_HEADER))
    facts = dict(line.removeprefix("- ").split(": ", 1) for line in lines[facts_start:facts_end])
    return CallerView(
        purpose=_line_after(lines, CALLER_PURPOSE_PREFIX),
        goal=_line_after(lines, CALLER_GOAL_PREFIX),
        remaining=()
        if fields == NOTHING_LEFT
        else tuple(SupplierField(f) for f in fields.split(", ")),
        facts=facts,
        case_ref=_optional_line_after(lines, CALLER_REFERRAL_PREFIX),
        log=tuple(log.strip().splitlines()),
    )


def _optional_line_after(lines: Sequence[str], prefix: str) -> str | None:
    return next((line.removeprefix(prefix) for line in lines if line.startswith(prefix)), None)


def _line_after(lines: Sequence[str], prefix: str) -> str:
    found = _optional_line_after(lines, prefix)
    if found is None:
        raise UnsupportedOutput(f"caller message has no {prefix!r} line")
    return found


type ToolChoice = tuple[str, dict[str, Any]]


def _say_tool(text: str, asks: Sequence[SupplierField] = ()) -> ToolChoice:
    return "say", {"text": text, "asks": [field.value for field in asks]}


def _end(reason: EndReason) -> ToolChoice:
    return "end_call", {"reason": reason.value}


class CallerPolicy:
    def __init__(self, card: SupplierCard) -> None:
        self._card = card

    def choose(self, view: CallerView) -> ToolChoice:
        reflexes: Sequence[Callable[[CallerView], ToolChoice | None]] = (
            self._ivr,
            self._hold,
            self._voicemail,
            self._commit_step,
            self._qualify_step,
        )
        for reflex in reflexes:
            choice = reflex(view)
            if choice is not None:
                return choice
        return _end(EndReason.COMPLETE)

    def _scripts(self) -> list[AttemptScript]:
        card = self._card
        return [*card.attempts, *(s for group in card.purpose_attempts.values() for s in group)]

    def _ivr(self, view: CallerView) -> ToolChoice | None:
        last = view.log[-1] if view.log else ""
        if not last.startswith(MARKER_IVR_MENU):
            return None
        menu = last.removeprefix(f"{MARKER_IVR_MENU} ")
        known = (s.ivr for s in self._scripts() if s.ivr is not None and s.ivr.menu_speech == menu)
        ivr = next(known, None)
        digits = ivr.correct_digits if ivr is not None else FALLBACK_DIGITS
        return "press_digits", {"digits": digits}

    def _hold(self, view: CallerView) -> ToolChoice | None:
        last = view.log[-1] if view.log else ""
        return ("wait_on_hold", {}) if last == MARKER_ON_HOLD else None

    def _voicemail(self, view: CallerView) -> ToolChoice | None:
        greetings = {s.voicemail_greeting for s in self._scripts() if s.voicemail_greeting}
        heard = any(line in greetings for line in view.counterparty_lines())
        return _end(EndReason.VOICEMAIL_DETECTED) if heard else None

    def _commit_step(self, view: CallerView) -> ToolChoice | None:
        if view.purpose != "COMMIT":
            return None
        steps = [*self._opening_steps(view), *_closing_steps(view.case_ref or "")]
        pending = (choice for stem, choice in steps if not view.agent_said(stem))
        return next(pending, _end(EndReason.COMPLETE))

    @staticmethod
    def _opening_steps(view: CallerView) -> list[tuple[str, ToolChoice]]:
        case_ref = view.case_ref or ""
        steps = []
        if view.goal.startswith(EXISTING_REFERRAL_GOAL):
            question = EXISTING_QUESTION.format(case_ref=case_ref, **view.facts)
            steps.append((_stem(EXISTING_QUESTION), _say_tool(question)))
        if not _already_held(view):
            request = PLACE_REQUEST.format(case_ref=case_ref, **view.facts)
            steps.append((_stem(PLACE_REQUEST), _say_tool(request)))
        return steps

    def _qualify_step(self, view: CallerView) -> ToolChoice | None:
        if not view.remaining:
            return None
        group = self._group(view)
        zip_code = view.facts.get("delivery_zip", "")
        text = " ".join(QUESTIONS[f].format(delivery_zip=zip_code) for f in group)
        return _say_tool(text, group)

    def _group(self, view: CallerView) -> tuple[SupplierField, ...]:
        if view.purpose == "QUALIFY":
            for group in self._card.brain.compound_questions:
                if view.remaining[: len(group)] == group:
                    return group
        return view.remaining[:1]


def _closing_steps(case_ref: str) -> tuple[tuple[str, ToolChoice], ...]:
    stock = SupplierField.K0001_IN_STOCK
    return (
        (_asks(stock), _say_tool(QUESTIONS[stock], (stock,))),
        (
            _stem(CONFIRMATION_QUESTION),
            _say_tool(CONFIRMATION_QUESTION.format(case_ref=case_ref)),
        ),
        (PROMISE_QUESTION, _say_tool(PROMISE_QUESTION)),
        (FAX_QUESTION, _say_tool(FAX_QUESTION)),
        (DOCS_QUESTION, _say_tool(DOCS_QUESTION)),
    )


def _already_held(view: CallerView) -> bool:
    asked = False
    for line in view.log:
        if line.startswith("AGENT:") and _stem(EXISTING_QUESTION) in line:
            asked = True
        elif asked and line.startswith("COUNTERPARTY: "):
            return not NEGATION.search(line) and bool(AFFIRMATIVE.search(line))
    return False


def parse_transcript(body: str) -> tuple[Turn, ...]:
    turns = []
    for line in body.splitlines():
        found = TRANSCRIPT_LINE.match(line)
        if found is None:
            continue
        index, speaker, asks, text = found.groups()
        fields = tuple(SupplierField(a.strip()) for a in asks.split(",")) if asks else ()
        turns.append(Turn(index=int(index), speaker=Speaker(speaker), text=text, asks=fields))
    return tuple(turns)


def _polarity(text: str) -> AnswerValue:
    if NEGATION.search(text):
        return AnswerValue.NO
    if HEDGE.search(text):
        return AnswerValue.UNKNOWN
    return AnswerValue.YES if AFFIRMATIVE.search(text) else AnswerValue.UNKNOWN


UNKNOWN_ANSWER: dict[str, Any] = {
    "value": AnswerValue.UNKNOWN.value,
    "detail": None,
    "evidence_quote": None,
    "evidence_turn": None,
}


def _answer(value: AnswerValue, reply: Turn, detail: str | None = None) -> dict[str, Any]:
    return {
        "value": value.value,
        "detail": detail,
        "evidence_quote": reply.text,
        "evidence_turn": reply.index,
    }


def _reply_after(turns: Sequence[Turn], asked: Turn) -> Turn | None:
    later = (t for t in turns if t.index > asked.index and t.speaker is Speaker.COUNTERPARTY)
    return next(later, None)


def _exchange(
    turns: Sequence[Turn], is_question: Callable[[Turn], bool]
) -> tuple[Turn, Turn] | None:
    questions = [t for t in turns if t.speaker is Speaker.AGENT and is_question(t)]
    if not questions:
        return None
    reply = _reply_after(turns, questions[-1])
    return None if reply is None else (questions[-1], reply)


def _soft_detail(field: SupplierField, text: str) -> str | None:
    if field is EARLIEST_DAYS:
        found = DIGITS.search(text)
        return f"{found.group(0)} business days" if found else None
    if field is SupplierField.CONTACT_NAME:
        found_name = WORK_WITH_PATTERN.search(text)
        return found_name.group(1) if found_name else None
    found_phone = PHONE_PATTERN.search(text)
    return found_phone.group(0) if found_phone else None


SOFT_DETAIL_FIELDS = frozenset(SOFT_REPLIES)


def field_answer(turns: Sequence[Turn], field: SupplierField) -> dict[str, Any]:
    pair = _exchange(turns, lambda turn: _asks(field) in turn.text)
    if pair is None:
        return dict(UNKNOWN_ANSWER)
    reply = pair[1]
    if field in SOFT_DETAIL_FIELDS:
        detail = _soft_detail(field, reply.text)
        return dict(UNKNOWN_ANSWER) if detail is None else _answer(AnswerValue.YES, reply, detail)
    value = _polarity(reply.text)
    return dict(UNKNOWN_ANSWER) if value is AnswerValue.UNKNOWN else _answer(value, reply)


def _quoted(turns: Sequence[Turn], stem: str) -> Turn | None:
    pair = _exchange(turns, lambda turn: stem in turn.text)
    return None if pair is None else pair[1]


def _polar_commit_answer(turns: Sequence[Turn], stem: str) -> dict[str, Any]:
    reply = _quoted(turns, stem)
    if reply is None:
        return dict(UNKNOWN_ANSWER)
    value = _polarity(reply.text)
    return dict(UNKNOWN_ANSWER) if value is AnswerValue.UNKNOWN else _answer(value, reply)


def _detail_answer(reply: Turn | None, pattern: re.Pattern[str]) -> dict[str, Any]:
    found = None if reply is None else pattern.search(reply.text)
    if reply is None or found is None:
        return dict(UNKNOWN_ANSWER)
    return _answer(AnswerValue.YES, reply, found.group(1) if found.groups() else found.group(0))


def commit_result(turns: Sequence[Turn]) -> dict[str, Any]:
    promise_reply = _quoted(turns, PROMISE_QUESTION)
    promise_days = DIGITS.search(promise_reply.text) if promise_reply else None
    confirmation = _quoted(turns, _stem(CONFIRMATION_QUESTION))
    docs = _detail_answer(_quoted(turns, DOCS_QUESTION), DOCS_PATTERN)
    return {
        "accepted": _polar_commit_answer(turns, _stem(PLACE_REQUEST)),
        "existing_referral_confirmed": _polar_commit_answer(turns, _stem(EXISTING_QUESTION)),
        "stock_reconfirmed": field_answer(turns, SupplierField.K0001_IN_STOCK),
        "confirmation_ref": _detail_answer(confirmation, CONFIRMATION_PATTERN),
        "promise": _detail_answer(promise_reply, ANY_TEXT),
        "promise_business_days": int(promise_days.group(0)) if promise_days else None,
        "fax_number": _detail_answer(_quoted(turns, FAX_QUESTION), PHONE_PATTERN),
        "required_docs": [docs["detail"]] if docs["detail"] else [],
    }


class ScenarioBrain:
    def __init__(self, spec: ScenarioSpec) -> None:
        self._spec = spec

    async def parse[T: BaseModel](
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[T]
    ) -> ParseResult[T]:
        body = messages[-1].content
        payload = self._parsed_payload(ctx, body, output_model)
        return ParseResult(output_model.model_validate(payload), _record(ctx))

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult:
        if ctx.role is not LlmRole.CALLER:
            raise UnsupportedRole(ctx.role.value)
        card = self._card(_supplier_of_activity(ctx.subject_key))
        name, arguments = CallerPolicy(card).choose(_caller_view(messages[-1].content))
        return ConverseResult(
            text_blocks=(),
            tool_calls=(ToolCall(name=name, input=arguments),),
            stop_reason=TOOL_USE,
            record=_record(ctx),
        )

    def _card(self, supplier_id: str) -> SupplierCard:
        card = self._spec.suppliers.get(supplier_id)
        if card is None:
            raise UnknownSupplier(supplier_id)
        return card

    def _parsed_payload(
        self, ctx: LlmContext, body: str, output_model: type[BaseModel]
    ) -> dict[str, Any]:
        if output_model is PersonaTurn:
            policy = PersonaPolicy(self._card(_supplier_of_call(ctx.subject_key)))
            return policy.respond(body).model_dump(mode="json")
        turns = parse_transcript(body)
        if output_model is SupplierAnswers:
            return {f.value: field_answer(turns, f) for f in SupplierField}
        if output_model is HardAnswers:
            return self._blind_answers(ctx, turns)
        if output_model is CommitResult:
            return commit_result(turns)
        raise UnsupportedOutput(output_model.__name__)

    def _blind_answers(self, ctx: LlmContext, turns: Sequence[Turn]) -> dict[str, Any]:
        card = self._card(_supplier_of_activity(ctx.subject_key))
        unsure = set(card.brain.verifier_unsure_on)
        return {
            field.value: dict(UNKNOWN_ANSWER) if field in unsure else field_answer(turns, field)
            for field in HARD_FIELDS_ORDER
        }
