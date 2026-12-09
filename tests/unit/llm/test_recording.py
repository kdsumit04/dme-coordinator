import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from dme.errors import ProviderError, ProviderErrorKind
from dme.llm.client import LlmClient, ToolSpec
from dme.llm.recording import (
    DuplicateRecordingKey,
    RecordingLlm,
    ReplayLlm,
    ReplayMismatch,
    recorded_on,
)
from dme.llm.roles import LlmRole
from tests.unit.llm.support import (
    Extraction,
    LookupArgs,
    Wire,
    build_describer,
    build_gateway,
    make_ctx,
    message_body,
    ok,
    text_body,
    user_message,
    write_templates,
)

SUBJECTS = ("call-a", "call-b", "call-c")
LOOKUP_TOOL = ToolSpec("lookup", "Look a thing up.", LookupArgs)


def _echo_handler(request: httpx2.Request) -> httpx2.Response:
    body = json.loads(request.content)
    prompt = body["messages"][-1]["content"]
    if body.get("tools"):
        block = {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"query": prompt}}
        return ok(message_body([{"type": "text", "text": f"saying {prompt}"}, block], "tool_use"))
    return ok(text_body(json.dumps({"answer": f"echo:{prompt}"})))


async def _workflow_for(llm: LlmClient, subject: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    extracted = await llm.parse(
        make_ctx(LlmRole.EXTRACTOR, subject_key=subject, turn=1), user_message(subject), Extraction
    )
    events.append(
        {"type": "extracted", "subject": subject, **extracted.record.to_provenance().model_dump()}
        | {"answer": extracted.output.answer}
    )
    spoken = await llm.converse(
        make_ctx(LlmRole.CALLER, subject_key=subject, turn=1),
        user_message(extracted.output.answer),
        (LOOKUP_TOOL,),
    )
    events.append(
        {
            "type": "spoke",
            "subject": subject,
            "text": spoken.text_blocks,
            "tools": [call.model_dump() for call in spoken.tool_calls],
            "stop": spoken.stop_reason,
            "latency_ms": spoken.record.latency_ms,
        }
    )
    verified = await llm.parse(
        make_ctx(LlmRole.VERIFIER, subject_key=subject, turn=2),
        user_message(spoken.tool_calls[0].input["query"]),
        Extraction,
    )
    events.append({"type": "verified", "subject": subject, "answer": verified.output.answer})
    return events


async def _run_workflow(llm: LlmClient) -> list[dict[str, Any]]:
    per_subject = await asyncio.gather(*(_workflow_for(llm, subject) for subject in SUBJECTS))
    return [event for events in per_subject for event in events]


def _exchange_lines(recording: Path) -> list[dict[str, Any]]:
    lines = [json.loads(line) for line in recording.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line.get("kind") != "header"]


async def _record(tmp_path: Path, recording: Path) -> tuple[list[dict[str, Any]], Wire]:
    wire = Wire(_echo_handler)
    registry = write_templates(tmp_path / "prompts")
    recorder = RecordingLlm(build_gateway(wire, registry), recording, build_describer(registry))
    return await _run_workflow(recorder), wire


async def test_t3_9_record_then_replay_gives_identical_events_and_zero_network_calls(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "run.jsonl"
    live_events, wire = await _record(tmp_path, recording)
    live_request_count = len(wire.requests)

    replay = ReplayLlm(recording, build_describer(write_templates(tmp_path / "prompts")))
    replayed_events = await _run_workflow(replay)

    assert live_request_count == len(SUBJECTS) * 3
    assert len(wire.requests) == live_request_count
    assert replayed_events == live_events
    assert live_events[0]["answer"] == "echo:call-a"
    assert live_events[2]["answer"] == "echo:echo:call-a"


async def test_recording_lines_carry_key_model_versions_fingerprint_and_response(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "run.jsonl"
    await _record(tmp_path, recording)

    lines = _exchange_lines(recording)

    assert len(lines) == len(SUBJECTS) * 3
    first = next(line for line in lines if line["subject_key"] == "call-a" and line["turn"] == 1)
    assert first["role"] == "EXTRACTOR"
    assert first["model"] == "claude-opus-5-5"
    assert len(first["prompt_version"]) == 12
    assert len(first["request_fingerprint"]) == 64
    assert first["response"]["output"] == {"answer": "echo:call-a"}


async def test_t3_10_changed_template_byte_raises_replay_mismatch_naming_the_key(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "run.jsonl"
    await _record(tmp_path, recording)
    changed = write_templates(tmp_path / "changed", suffix="!")
    replay = ReplayLlm(recording, build_describer(changed))

    with pytest.raises(ReplayMismatch) as raised:
        await replay.parse(
            make_ctx(LlmRole.EXTRACTOR, subject_key="call-a", turn=1),
            user_message("call-a"),
            Extraction,
        )

    assert "subject_key='call-a', role=EXTRACTOR, turn=1" in str(raised.value)
    assert "fingerprint" in str(raised.value)


async def test_replay_of_a_changed_message_is_a_mismatch(tmp_path: Path) -> None:
    recording = tmp_path / "run.jsonl"
    await _record(tmp_path, recording)
    replay = ReplayLlm(recording, build_describer(write_templates(tmp_path / "prompts")))

    with pytest.raises(ReplayMismatch, match="fingerprint"):
        await replay.parse(
            make_ctx(LlmRole.EXTRACTOR, subject_key="call-a", turn=1),
            user_message("a different transcript"),
            Extraction,
        )


async def test_replay_of_an_unrecorded_key_is_a_mismatch(tmp_path: Path) -> None:
    recording = tmp_path / "run.jsonl"
    await _record(tmp_path, recording)
    replay = ReplayLlm(recording, build_describer(write_templates(tmp_path / "prompts")))

    with pytest.raises(ReplayMismatch, match=r"call-z.*no recorded exchange"):
        await replay.parse(
            make_ctx(LlmRole.EXTRACTOR, subject_key="call-z", turn=1),
            user_message("call-a"),
            Extraction,
        )


async def test_a_failed_live_call_is_recorded_and_replays_as_the_same_failure(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "run.jsonl"
    wire = Wire(
        lambda _: httpx2.Response(
            500, json={"type": "error", "error": {"type": "api_error", "message": "x"}}
        )
    )
    registry = write_templates(tmp_path / "prompts")
    recorder = RecordingLlm(build_gateway(wire, registry), recording, build_describer(registry))
    ctx = make_ctx(case_id="case-4")

    with pytest.raises(ProviderError) as live:
        await recorder.parse(ctx, user_message("hello"), Extraction)
    replay = ReplayLlm(recording, build_describer(registry))
    with capture_logs() as logs, pytest.raises(ProviderError) as replayed:
        await replay.parse(ctx, user_message("hello"), Extraction)

    [line] = _exchange_lines(recording)
    assert line["response"] == {"kind": "failure", "error_kind": "UPSTREAM_5XX"}
    assert (line["model"], len(line["prompt_version"])) == ("claude-opus-5-5", 12)
    assert live.value.kind is ProviderErrorKind.UPSTREAM_5XX
    assert (replayed.value.provider, replayed.value.operation, replayed.value.kind) == (
        "replay",
        "parse",
        ProviderErrorKind.UPSTREAM_5XX,
    )
    assert logs == [
        {
            "event": "external_provider_failure",
            "log_level": "error",
            "provider": "replay",
            "operation": "parse",
            "kind": "UPSTREAM_5XX",
            "case_id": "case-4",
            "role": "EXTRACTOR",
        }
    ]


async def test_a_redriven_request_with_the_same_fingerprint_keeps_the_last_exchange(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "run.jsonl"
    await _record(tmp_path, recording)
    lines = recording.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[1])
    redriven = {**first, "response": {**first["response"], "output": {"answer": "redriven"}}}
    recording.write_text("\n".join([*lines, json.dumps(redriven)]) + "\n", encoding="utf-8")
    replay = ReplayLlm(recording, build_describer(write_templates(tmp_path / "prompts")))

    result = await replay.parse(
        make_ctx(LlmRole.EXTRACTOR, subject_key=first["subject_key"], turn=first["turn"]),
        user_message(first["subject_key"]),
        Extraction,
    )

    assert result.output == Extraction(answer="redriven")


async def test_replay_rejects_duplicate_keys_with_different_fingerprints(tmp_path: Path) -> None:
    recording = tmp_path / "run.jsonl"
    await _record(tmp_path, recording)
    lines = recording.read_text(encoding="utf-8").splitlines()
    diverged = {**json.loads(lines[1]), "request_fingerprint": "0" * 64}
    recording.write_text("\n".join([*lines, json.dumps(diverged)]) + "\n", encoding="utf-8")

    with pytest.raises(DuplicateRecordingKey, match=r"subject_key='call-a', role=EXTRACTOR"):
        ReplayLlm(recording, build_describer(write_templates(tmp_path / "prompts")))


async def test_replay_of_a_parse_recording_called_as_converse_is_a_kind_mismatch(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "run.jsonl"
    registry = write_templates(tmp_path / "prompts")
    describer = build_describer(registry)
    ctx = make_ctx(LlmRole.CALLER, subject_key="call-a")
    request = describer.for_converse(ctx, user_message("hi"), (LOOKUP_TOOL,))
    parse_exchange = {
        "subject_key": "call-a",
        "role": "CALLER",
        "turn": 1,
        "model": "claude-opus-5-5",
        "prompt_version": "v",
        "request_fingerprint": request.fingerprint,
        "response": {"kind": "parse", "output": {"answer": "a"}},
    }
    recording.write_text(json.dumps(parse_exchange) + "\n", encoding="utf-8")

    with pytest.raises(ReplayMismatch, match="recorded as parse, called as converse"):
        await ReplayLlm(recording, describer).converse(ctx, user_message("hi"), (LOOKUP_TOOL,))


async def test_replay_ignores_and_logs_a_torn_final_line(tmp_path: Path) -> None:
    recording = tmp_path / "run.jsonl"
    live_events, _ = await _record(tmp_path, recording)
    with recording.open("a", encoding="utf-8") as handle:
        handle.write('{"subject_key": "call-a", "role": "EXTRA')

    with capture_logs() as logs:
        replay = ReplayLlm(recording, build_describer(write_templates(tmp_path / "prompts")))

    assert logs == [
        {
            "event": "replay_torn_final_line",
            "log_level": "warning",
            "recording": "run.jsonl",
            "line": len(SUBJECTS) * 3 + 2,
        }
    ]
    assert await _run_workflow(replay) == live_events


async def test_replay_rejects_a_corrupt_line_in_the_middle(tmp_path: Path) -> None:
    recording = tmp_path / "run.jsonl"
    await _record(tmp_path, recording)
    lines = recording.read_text(encoding="utf-8").splitlines()
    lines[2] = lines[2][:40]
    recording.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        ReplayLlm(recording, build_describer(write_templates(tmp_path / "prompts")))


async def test_a_new_recording_starts_with_a_header_carrying_the_utc_recorded_at(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "run.jsonl"
    registry = write_templates(tmp_path / "prompts")
    recorded_at = datetime(2026, 12, 9, 23, 30, tzinfo=UTC)
    recorder = RecordingLlm(
        build_gateway(Wire(_echo_handler), registry),
        recording,
        build_describer(registry),
        now=lambda: recorded_at,
    )
    await _run_workflow(recorder)

    first_line, *_ = recording.read_text(encoding="utf-8").splitlines()
    headers = [json.loads(line) for line in recording.read_text(encoding="utf-8").splitlines()]
    assert json.loads(first_line) == {"kind": "header", "recorded_at": "2026-12-09T23:30:00+00:00"}
    assert [line.get("kind") for line in headers].count("header") == 1
    assert recorded_on(recording) == date(2026, 12, 9)
    replay = ReplayLlm(recording, build_describer(registry))
    assert len(await _run_workflow(replay)) == len(SUBJECTS) * 3


def test_a_recording_without_a_header_has_no_recorded_date(tmp_path: Path) -> None:
    recording = tmp_path / "old.jsonl"
    recording.write_text('{"subject_key": "x"}\n', encoding="utf-8")

    assert recorded_on(recording) is None
