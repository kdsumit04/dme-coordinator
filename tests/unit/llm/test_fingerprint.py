from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel

from dme.llm.client import ChatMessage, RequestDescriber, RequestDescription, ToolSpec
from dme.llm.roles import LlmRole
from tests.unit.llm.support import (
    Extraction,
    LookupArgs,
    build_describer,
    llm_config,
    make_ctx,
    user_message,
    write_templates,
)

BASE = RequestDescription(
    model="claude-opus-5-5",
    system="You are the EXTRACTOR.",
    prompt_version="v1",
    messages=(ChatMessage("user", "hello"),),
    tools=({"name": "lookup", "description": "d", "input_schema": {"a": 1, "b": 2}},),
    output_schema={"type": "object", "properties": {"x": {"type": "string"}}},
)


class OtherOutput(BaseModel):
    answer: str
    extra: int


def test_fingerprint_is_stable_for_identical_descriptions() -> None:
    assert BASE.fingerprint == replace(BASE).fingerprint
    assert len(BASE.fingerprint) == 64


def test_fingerprint_ignores_dict_key_order() -> None:
    reordered = replace(
        BASE,
        tools=({"input_schema": {"b": 2, "a": 1}, "description": "d", "name": "lookup"},),
        output_schema={"properties": {"x": {"type": "string"}}, "type": "object"},
    )

    assert reordered.fingerprint == BASE.fingerprint


def test_fingerprint_changes_with_each_request_component() -> None:
    changed = [
        replace(BASE, model="claude-haiku-5-5"),
        replace(BASE, system="You are the VERIFIER."),
        replace(BASE, messages=(ChatMessage("assistant", "hello"),)),
        replace(BASE, messages=(ChatMessage("user", "hello!"),)),
        replace(BASE, tools=()),
        replace(BASE, output_schema=None),
        replace(BASE, output_schema={"type": "object", "properties": {"y": {"type": "string"}}}),
    ]

    fingerprints = {description.fingerprint for description in changed} | {BASE.fingerprint}

    assert len(fingerprints) == len(changed) + 1


def test_describer_fingerprint_follows_model_template_tools_and_output_schema(
    tmp_path: Path,
) -> None:
    registry = write_templates(tmp_path / "a")
    describer = build_describer(registry)
    ctx = make_ctx()
    messages = user_message("hello")
    base = describer.for_parse(ctx, messages, Extraction).fingerprint

    other_schema = describer.for_parse(ctx, messages, OtherOutput).fingerprint
    other_template = build_describer(write_templates(tmp_path / "b", suffix="!"))
    other_role = describer.for_parse(make_ctx(LlmRole.SIM_COUNTERPARTY), messages, Extraction)
    cfg = llm_config()
    swapped = cfg.model_copy(
        update={
            "roles": {**cfg.roles, "EXTRACTOR": cfg.roles["SIM_COUNTERPARTY"]},
        }
    )
    other_model = RequestDescriber(swapped, registry).for_parse(ctx, messages, Extraction)

    assert len({base, other_schema, other_role.fingerprint, other_model.fingerprint}) == 4
    assert other_template.for_parse(ctx, messages, Extraction).fingerprint != base


def test_converse_fingerprint_changes_with_tool_definition(tmp_path: Path) -> None:
    describer = build_describer(write_templates(tmp_path))
    ctx = make_ctx(LlmRole.CALLER)
    messages = user_message("hi")
    first = describer.for_converse(ctx, messages, (ToolSpec("lookup", "one", LookupArgs),))
    renamed = describer.for_converse(ctx, messages, (ToolSpec("find", "one", LookupArgs),))
    redescribed = describer.for_converse(ctx, messages, (ToolSpec("lookup", "two", LookupArgs),))
    reshaped = describer.for_converse(ctx, messages, (ToolSpec("lookup", "one", OtherOutput),))

    fingerprints = {d.fingerprint for d in (first, renamed, redescribed, reshaped)}

    assert len(fingerprints) == 4
