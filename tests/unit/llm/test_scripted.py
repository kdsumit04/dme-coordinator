import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel
from structlog.testing import capture_logs

from dme.errors import ProviderError, ProviderErrorKind
from dme.llm.client import SCRIPTED_MODEL, ToolCall, ToolSpec
from dme.llm.roles import LlmRole
from dme.llm.scripted import (
    ScriptedConverse,
    ScriptedFailure,
    ScriptedLlm,
    ScriptedResponseMismatch,
    ScriptKey,
    UnscriptedCall,
)
from tests.unit.llm.support import Extraction, LookupArgs, make_ctx, user_message, write_templates

SUBJECTS = ("call-a", "call-b", "call-c")
TURNS = (1, 2)
LOOKUP_TOOL = ToolSpec("lookup", "Look a thing up.", LookupArgs)


def _interleaved_script() -> dict[ScriptKey, Extraction | ScriptedConverse]:
    script: dict[ScriptKey, Extraction | ScriptedConverse] = {}
    for subject in SUBJECTS:
        for turn in TURNS:
            script[ScriptKey(subject, LlmRole.EXTRACTOR, turn)] = Extraction(
                answer=f"{subject}/extract/{turn}"
            )
            script[ScriptKey(subject, LlmRole.CALLER, turn)] = ScriptedConverse(
                text_blocks=(f"{subject}/say/{turn}",),
                tool_calls=(ToolCall(name="lookup", input={"query": subject}),),
            )
    return script


async def _conversation(llm: ScriptedLlm, subject: str) -> list[str]:
    seen: list[str] = []
    for turn in TURNS:
        extracted = await llm.parse(
            make_ctx(LlmRole.EXTRACTOR, subject_key=subject, turn=turn),
            user_message(subject),
            Extraction,
        )
        spoken = await llm.converse(
            make_ctx(LlmRole.CALLER, subject_key=subject, turn=turn),
            user_message(subject),
            (LOOKUP_TOOL,),
        )
        seen += [
            extracted.output.answer,
            spoken.text_blocks[0],
            spoken.tool_calls[0].input["query"],
        ]
    return seen


async def test_t3_7_interleaved_conversations_each_get_their_own_responses() -> None:
    llm = ScriptedLlm(_interleaved_script())

    results = await asyncio.gather(*(_conversation(llm, subject) for subject in SUBJECTS))

    for subject, seen in zip(SUBJECTS, results, strict=True):
        assert seen == [
            f"{subject}/extract/1",
            f"{subject}/say/1",
            subject,
            f"{subject}/extract/2",
            f"{subject}/say/2",
            subject,
        ]


async def test_t3_7_unscripted_call_raises_naming_the_key() -> None:
    llm = ScriptedLlm(_interleaved_script())

    with pytest.raises(UnscriptedCall, match=r"subject_key='call-z', role=EXTRACTOR, turn=1"):
        await llm.parse(make_ctx(subject_key="call-z"), user_message("x"), Extraction)


async def test_a_turn_beyond_the_script_raises() -> None:
    llm = ScriptedLlm(_interleaved_script())

    with pytest.raises(UnscriptedCall):
        await llm.parse(make_ctx(subject_key="call-a", turn=3), user_message("x"), Extraction)


async def test_scripted_record_is_zero_cost_and_labelled() -> None:
    llm = ScriptedLlm(_interleaved_script())

    result = await llm.parse(make_ctx(subject_key="call-a"), user_message("x"), Extraction)

    assert result.record.model == SCRIPTED_MODEL
    assert result.record.prompt_version == "scripted"
    assert (result.record.input_tokens, result.record.output_tokens, result.record.cost_usd) == (
        0,
        0,
        0.0,
    )


async def test_scripted_record_uses_the_registry_prompt_version_when_given(
    tmp_path: Path,
) -> None:
    registry = write_templates(tmp_path)
    llm = ScriptedLlm(_interleaved_script(), registry)

    result = await llm.parse(make_ctx(subject_key="call-a"), user_message("x"), Extraction)

    assert result.record.prompt_version == registry.template(LlmRole.EXTRACTOR).version


async def test_requests_are_recorded_for_later_assertions() -> None:
    llm = ScriptedLlm(_interleaved_script())

    await llm.parse(make_ctx(subject_key="call-a"), user_message("hello"), Extraction)
    await llm.converse(
        make_ctx(LlmRole.CALLER, subject_key="call-a"), user_message("hi"), (LOOKUP_TOOL,)
    )

    parse_request, converse_request = llm.requests
    assert parse_request.messages == user_message("hello")
    assert converse_request.tools == (LOOKUP_TOOL,)
    assert converse_request.ctx.role is LlmRole.CALLER


async def test_a_response_scripted_for_the_wrong_operation_is_rejected() -> None:
    llm = ScriptedLlm({ScriptKey("call-a", LlmRole.EXTRACTOR, 1): ScriptedConverse()})

    with pytest.raises(ScriptedResponseMismatch):
        await llm.parse(make_ctx(subject_key="call-a"), user_message("x"), Extraction)


class StrictAnswer(BaseModel):
    answer: str
    score: int


async def test_scripted_parse_revalidates_against_the_requested_output_model() -> None:
    key = ScriptKey("call-a", LlmRole.EXTRACTOR, 1)
    llm = ScriptedLlm({key: Extraction(answer="no score here")})

    with pytest.raises(ProviderError) as raised:
        await llm.parse(make_ctx(subject_key="call-a"), user_message("x"), StrictAnswer)

    assert (raised.value.provider, raised.value.operation, raised.value.kind) == (
        "scripted",
        "parse",
        ProviderErrorKind.INVALID_OUTPUT,
    )


@pytest.mark.parametrize(
    "bad_call",
    [
        ToolCall(name="unknown_tool", input={"query": "x"}),
        ToolCall(name="lookup", input={"query": 7}),
        ToolCall(name="lookup", input={}),
    ],
    ids=["unknown-tool", "wrong-type", "missing-field"],
)
async def test_scripted_converse_rejects_tool_calls_the_gateway_would_reject(
    bad_call: ToolCall,
) -> None:
    key = ScriptKey("call-a", LlmRole.CALLER, 1)
    llm = ScriptedLlm({key: ScriptedConverse(tool_calls=(bad_call,))})

    with pytest.raises(ProviderError) as raised:
        await llm.converse(
            make_ctx(LlmRole.CALLER, subject_key="call-a"), user_message("x"), (LOOKUP_TOOL,)
        )

    assert (raised.value.provider, raised.value.operation, raised.value.kind) == (
        "scripted",
        "converse",
        ProviderErrorKind.INVALID_OUTPUT,
    )


@pytest.mark.parametrize("kind", list(ProviderErrorKind))
async def test_scripted_failure_raises_a_provider_error_of_that_kind_and_logs_once(
    kind: ProviderErrorKind,
) -> None:
    ctx = make_ctx(LlmRole.CALLER, case_id="case-7", subject_key="call-a")
    llm = ScriptedLlm({ScriptKey("call-a", LlmRole.CALLER, 1): ScriptedFailure(kind)})

    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await llm.converse(ctx, user_message("x"), (LOOKUP_TOOL,))

    assert (raised.value.provider, raised.value.operation, raised.value.kind) == (
        "scripted",
        "converse",
        kind,
    )
    assert logs == [
        {
            "event": "external_provider_failure",
            "log_level": "error",
            "provider": "scripted",
            "operation": "converse",
            "kind": kind.value,
            "case_id": "case-7",
            "role": "CALLER",
        }
    ]


async def test_scripted_failure_applies_to_parse_too() -> None:
    key = ScriptKey("call-a", LlmRole.EXTRACTOR, 1)
    llm = ScriptedLlm({key: ScriptedFailure(ProviderErrorKind.REFUSAL)})

    with pytest.raises(ProviderError) as raised:
        await llm.parse(make_ctx(subject_key="call-a"), user_message("x"), Extraction)

    assert (raised.value.operation, raised.value.kind) == ("parse", ProviderErrorKind.REFUSAL)
