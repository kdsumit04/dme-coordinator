from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from dme.config import ConfigError, PolicyConfig, Settings, load_policy
from dme.llm.gateway import build_sdk_client

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_RELATIVE_PATH = Path("config/policy.yaml")
UNKNOWN_KEY = "unknown_key_probe"
PolicyMutation = Callable[[dict[str, Any]], None]


def _write_mutated_policy(repo_root: Path, tmp_path: Path, mutate: PolicyMutation) -> Path:
    raw_policy = yaml.safe_load((repo_root / POLICY_RELATIVE_PATH).read_text(encoding="utf-8"))
    mutate(raw_policy)
    target = tmp_path / "policy.yaml"
    target.write_text(yaml.safe_dump(raw_policy), encoding="utf-8")
    return target


def _validation_error_for(repo_root: Path, tmp_path: Path, mutate: PolicyMutation) -> str:
    policy_path = _write_mutated_policy(repo_root, tmp_path, mutate)
    with pytest.raises(ValidationError) as error:
        load_policy(policy_path)
    return str(error.value)


def test_policy_loads(repo_root: Path) -> None:
    policy = load_policy(repo_root / POLICY_RELATIVE_PATH)

    assert policy.sourcing.wave_size == 3
    assert policy.retry.no_answer.delays_business_hours == (2, 8)
    assert policy.llm.roles["SIM_COUNTERPARTY"].model == "claude-haiku-5-5"
    assert policy.medicare.coinsurance_pct == 20


def test_missing_key_is_rejected(repo_root: Path, tmp_path: Path) -> None:
    def drop_wave_size(raw: dict[str, Any]) -> None:
        del raw["sourcing"]["wave_size"]

    message = _validation_error_for(repo_root, tmp_path, drop_wave_size)

    assert "sourcing.wave_size" in message


def test_out_of_range_value_is_rejected(repo_root: Path, tmp_path: Path) -> None:
    def raise_confidence_above_one(raw: dict[str, Any]) -> None:
        raw["evals"]["thresholds"]["false_yes_rate"] = 1.5

    message = _validation_error_for(repo_root, tmp_path, raise_confidence_above_one)

    assert "evals.thresholds.false_yes_rate" in message


def _nested_model(annotation: object) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for argument in get_args(annotation):
        found = _nested_model(argument)
        if found is not None:
            return found
    return None


def _section_paths(
    model: type[BaseModel], raw_section: dict[str, Any], path: tuple[str | int, ...]
) -> Iterator[tuple[str | int, ...]]:
    yield path
    for name, field in model.model_fields.items():
        nested = _nested_model(field.annotation)
        if nested is None:
            continue
        raw_value = raw_section[name]
        if field.annotation is nested:
            yield from _section_paths(nested, raw_value, (*path, name))
            continue
        children = raw_value.items() if isinstance(raw_value, dict) else enumerate(raw_value)
        for key, child in children:
            yield from _section_paths(nested, child, (*path, name, key))


def _policy_section_paths() -> list[tuple[str | int, ...]]:
    raw_policy = yaml.safe_load((REPO_ROOT / POLICY_RELATIVE_PATH).read_text(encoding="utf-8"))
    return list(_section_paths(PolicyConfig, raw_policy, ()))


def _dotted(path: tuple[str | int, ...]) -> str:
    return ".".join(str(part) for part in path)


def _section_at(raw: dict[str, Any], path: tuple[str | int, ...]) -> dict[str, Any]:
    section: Any = raw
    for part in path:
        section = section[part]
    return section


@pytest.mark.parametrize("path", _policy_section_paths(), ids=lambda path: _dotted(path) or "root")
def test_unknown_key_is_rejected_in_every_section(
    repo_root: Path, tmp_path: Path, path: tuple[str | int, ...]
) -> None:
    def add_unknown_key(raw: dict[str, Any]) -> None:
        _section_at(raw, path)[UNKNOWN_KEY] = 1

    message = _validation_error_for(repo_root, tmp_path, add_unknown_key)

    assert _dotted((*path, UNKNOWN_KEY)) in message


def test_policy_section_walk_reaches_known_sections() -> None:
    dotted_paths = {_dotted(path) for path in _policy_section_paths()}

    assert {
        "",
        "scheduler",
        "business_hours",
        "retry.no_answer",
        "patient.sms_templates",
        "llm.roles.CALLER",
        "llm.pricing_usd_per_mtok.claude-opus-5-5",
        "evals.thresholds",
    } <= dotted_paths


def _set_disclosure_without_placeholder(raw: dict[str, Any]) -> None:
    raw["call"]["disclosure"] = "Hello, this is an assistant."


def _reverse_supplier_window(raw: dict[str, Any]) -> None:
    raw["business_hours"]["supplier"] = ["17:00", "09:00"]


def _drop_caller_role(raw: dict[str, Any]) -> None:
    del raw["llm"]["roles"]["CALLER"]


def _point_caller_at_unpriced_model(raw: dict[str, Any]) -> None:
    raw["llm"]["roles"]["CALLER"]["model"] = "claude-unpriced"


def _exceed_run_budget_with_case_budget(raw: dict[str, Any]) -> None:
    raw["llm"]["budget_usd_per_case"] = 200


def _make_follow_up_schedule_decrease(raw: dict[str, Any]) -> None:
    raw["order"]["follow_up_schedule_business_days"] = [4, 2]


def _repeat_follow_up_day(raw: dict[str, Any]) -> None:
    raw["order"]["follow_up_schedule_business_days"] = [2, 2]


def _drop_a_keyword_topic(raw: dict[str, Any]) -> None:
    del raw["evidence"]["field_keywords"]["fax_number"]


CUSTOM_VALIDATOR_CASES = [
    (
        "disclosure-placeholder",
        _set_disclosure_without_placeholder,
        "call.disclosure",
        "{org_name}",
    ),
    (
        "business-window-order",
        _reverse_supplier_window,
        "business_hours.supplier",
        "must be before",
    ),
    (
        "missing-keyword-topic",
        _drop_a_keyword_topic,
        "evidence.field_keywords",
        "must cover exactly",
    ),
    ("missing-role", _drop_caller_role, "llm.roles", "missing roles: ['CALLER']"),
    ("role-without-pricing", _point_caller_at_unpriced_model, "llm", "has no pricing entry"),
    ("case-budget-within-run", _exceed_run_budget_with_case_budget, "llm", "must not exceed"),
    (
        "follow-up-decreasing",
        _make_follow_up_schedule_decrease,
        "order.follow_up_schedule_business_days",
        "strictly increasing",
    ),
    (
        "follow-up-repeated",
        _repeat_follow_up_day,
        "order.follow_up_schedule_business_days",
        "strictly increasing",
    ),
]


@pytest.mark.parametrize(
    ("mutation", "field_path", "fragment"),
    [case[1:] for case in CUSTOM_VALIDATOR_CASES],
    ids=[case[0] for case in CUSTOM_VALIDATOR_CASES],
)
def test_custom_validator_rejects_invalid_policy(
    repo_root: Path, tmp_path: Path, mutation: PolicyMutation, field_path: str, fragment: str
) -> None:
    message = _validation_error_for(repo_root, tmp_path, mutation)

    assert field_path in message
    assert fragment in message


NON_EMPTY_FIELD_PATHS = [
    ("evidence", "negation_tokens"),
    ("retry", "no_answer", "delays_business_hours"),
    ("order", "follow_up_schedule_business_days"),
    ("llm", "retry_schedule_minutes"),
    ("evals", "suites", "smoke"),
]


@pytest.mark.parametrize("path", NON_EMPTY_FIELD_PATHS, ids=_dotted)
def test_empty_collection_is_rejected(
    repo_root: Path, tmp_path: Path, path: tuple[str, ...]
) -> None:
    def empty_field(raw: dict[str, Any]) -> None:
        container = _section_at(raw, path[:-1])
        container[path[-1]] = {} if isinstance(container[path[-1]], dict) else []

    message = _validation_error_for(repo_root, tmp_path, empty_field)

    assert _dotted(path) in message
    assert "at least 1 item" in message


def test_empty_policy_file_is_rejected(tmp_path: Path) -> None:
    empty_file = tmp_path / "policy.yaml"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(ConfigError, match="policy file is empty") as error:
        load_policy(empty_file)

    assert str(empty_file) in str(error.value)


def test_duplicate_yaml_key_is_rejected(repo_root: Path, tmp_path: Path) -> None:
    duplicated = tmp_path / "policy.yaml"
    policy_text = (repo_root / POLICY_RELATIVE_PATH).read_text(encoding="utf-8")
    duplicated.write_text(policy_text + "timezone: UTC\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="duplicate key 'timezone'"):
        load_policy(duplicated)


def test_blank_data_dir_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DME_DATA_DIR", "")

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)  # type: ignore[call-arg]

    assert "data_dir" in str(error.value)


def test_settings_reads_the_plain_anthropic_api_key_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-from-env")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-test-from-env"
    assert "sk-test-from-env" not in repr(settings)


def test_settings_reads_the_key_from_dotenv_and_ignores_unknown_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text("ANTHROPIC_API_KEY=sk-test-from-dotenv\nUNRELATED_KEY=1\n", encoding="utf-8")

    settings = Settings(_env_file=dotenv)  # type: ignore[call-arg]

    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-test-from-dotenv"


def test_blank_anthropic_key_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")

    assert Settings(_env_file=None).anthropic_api_key is None  # type: ignore[call-arg]


def test_absent_anthropic_key_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert Settings(_env_file=None).anthropic_api_key is None  # type: ignore[call-arg]


def test_sdk_client_gets_the_configured_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-configured")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-other-process-env")

    assert build_sdk_client(settings).api_key == "sk-test-configured"


def test_sdk_client_without_a_configured_key_falls_back_to_the_sdk_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.anthropic_api_key is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-sdk-chain")

    assert build_sdk_client(settings).api_key == "sk-test-sdk-chain"


def test_unknown_dme_environment_key_is_a_startup_error_naming_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DME_CLOKC", "system")

    with pytest.raises(ConfigError, match="DME_CLOKC"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_unknown_dme_dotenv_key_is_a_startup_error_naming_the_key(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("DME_LLM_MODDE=live\nUNRELATED=1\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="DME_LLM_MODDE"):
        Settings(_env_file=dotenv)  # type: ignore[call-arg]


def test_known_dme_keys_and_unrelated_variables_are_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DME_DATA_DIR", "elsewhere")
    monkeypatch.setenv("SOMETHING_ELSE", "1")
    dotenv = tmp_path / ".env"
    dotenv.write_text("DME_POLICY_PATH=other.yaml\nUNRELATED=1\n", encoding="utf-8")

    settings = Settings(_env_file=dotenv)  # type: ignore[call-arg]

    assert (settings.data_dir, settings.policy_path) == (Path("elsewhere"), Path("other.yaml"))


def test_prefixed_anthropic_key_is_unknown_because_the_real_name_is_the_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DME_ANTHROPIC_API_KEY", "sk-test-wrong-name")

    with pytest.raises(ConfigError, match="DME_ANTHROPIC_API_KEY"):
        Settings(_env_file=None)  # type: ignore[call-arg]
