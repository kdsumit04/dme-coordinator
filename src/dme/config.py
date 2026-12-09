import os
from datetime import date, time
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal, Self, get_args
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from yaml.nodes import MappingNode

from dme.domain.models import CommitFact, SupplierField

Probability = Annotated[float, Field(ge=0, le=1)]
Percentage = Annotated[float, Field(ge=0, le=100)]
Role = Literal[
    "CALLER",
    "EXTRACTOR",
    "VERIFIER",
    "SIM_COUNTERPARTY",
]
Effort = Literal["low", "medium", "high"]
NonEmptyStrings = Annotated[tuple[str, ...], Field(min_length=1)]
NonEmptyPositiveInts = Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
DISCLOSURE_ORG_PLACEHOLDER = "{org_name}"


class ConfigError(Exception):
    pass


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _load_zone(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        return ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ValueError(f"unknown IANA timezone {value!r}") from error


def _require_ordered_window(window: tuple[time, time]) -> tuple[time, time]:
    start, end = window
    if start >= end:
        raise ValueError(f"business window start {start} must be before end {end}")
    return window


def _blank_to_none(value: object) -> object:
    return None if value == "" else value


def _require_strictly_increasing(values: tuple[int, ...]) -> tuple[int, ...]:
    if any(earlier >= later for earlier, later in pairwise(values)):
        raise ValueError(f"must be strictly increasing, got {list(values)}")
    return values


BusinessWindow = Annotated[tuple[time, time], AfterValidator(_require_ordered_window)]
Zone = Annotated[ZoneInfo, BeforeValidator(_load_zone)]
IncreasingPositiveInts = Annotated[
    NonEmptyPositiveInts, AfterValidator(_require_strictly_increasing)
]


class BusinessHours(StrictModel):
    supplier: BusinessWindow
    pcp: BusinessWindow
    patient: BusinessWindow


class Scheduler(StrictModel):
    open_jitter_minutes: NonNegativeInt


class Sourcing(StrictModel):
    wave_size: PositiveInt
    max_concurrent_calls: PositiveInt
    target_qualified: PositiveInt
    max_radius_miles: PositiveFloat
    max_clarification_calls: NonNegativeInt
    requalify_if_older_than_hours: PositiveInt


class Selection(StrictModel):
    max_verifications_per_case: PositiveInt


class Evidence(StrictModel):
    negation_tokens: NonEmptyStrings
    field_keywords: dict[str, NonEmptyStrings]

    @field_validator("field_keywords")
    @classmethod
    def _every_topic_has_keywords(
        cls, keywords: dict[str, tuple[str, ...]]
    ) -> dict[str, tuple[str, ...]]:
        topics = {topic.value for topic in (*SupplierField, *CommitFact)}
        if set(keywords) != topics:
            raise ValueError(f"keywords must cover exactly {sorted(topics)}")
        return keywords


class DelayedRetry(StrictModel):
    delays_business_hours: NonEmptyPositiveInts
    max_attempts: PositiveInt


class BusyRetry(StrictModel):
    delay_minutes: PositiveInt
    max_attempts: PositiveInt


class BusinessDayRetry(StrictModel):
    delay_business_days: PositiveInt
    max_attempts: PositiveInt


class CommitRetry(StrictModel):
    delay_business_hours: PositiveInt
    max_attempts: PositiveInt


class ConnectedPartialRetry(StrictModel):
    default_delay_business_days: PositiveInt


class Retry(StrictModel):
    no_answer: DelayedRetry
    busy: BusyRetry
    voicemail: BusinessDayRetry
    cap_reached: BusinessDayRetry
    commit: CommitRetry
    connected_partial: ConnectedPartialRetry


class Call(StrictModel):
    max_turns: PositiveInt
    max_consecutive_failed_turns: PositiveInt
    max_llm_tokens: PositiveInt
    disclosure: str
    org_name: str
    contact_number: str

    @field_validator("disclosure")
    @classmethod
    def _disclosure_names_org(cls, disclosure: str) -> str:
        if DISCLOSURE_ORG_PLACEHOLDER not in disclosure:
            raise ValueError(f"must contain the {DISCLOSURE_ORG_PLACEHOLDER} placeholder")
        return disclosure


class Order(StrictModel):
    receipt_confirmation_business_days: PositiveInt
    follow_up_schedule_business_days: IncreasingPositiveInts
    max_correction_rounds: NonNegativeInt
    expected_description: str
    expected_quantity: PositiveInt
    request_fax_template: str
    correction_fax_template: str


class Fulfillment(StrictModel):
    handoff_fax_template: str


class SmsTemplates(StrictModel):
    supplier_found: str
    order_sent_to_supplier: str
    delivery_promise: str


class Patient(StrictModel):
    sms_number: str
    cost_line_template: str
    sms_templates: SmsTemplates


class EscalationSlaHours(StrictModel):
    URGENT: PositiveInt
    HIGH: PositiveInt
    NORMAL: PositiveInt


class Medicare(StrictModel):
    hcpcs: str
    coinsurance_pct: Percentage


class Price(StrictModel):
    input: NonNegativeFloat
    output: NonNegativeFloat
    cache_read: NonNegativeFloat


class RoleConfig(StrictModel):
    model: str
    effort: Effort
    max_tokens: PositiveInt


class LlmConfig(StrictModel):
    budget_usd_per_case: PositiveFloat
    budget_usd_per_run: PositiveFloat
    retry_schedule_minutes: NonEmptyPositiveInts
    roles: dict[Role, RoleConfig]
    pricing_usd_per_mtok: dict[str, Price]

    @field_validator("roles")
    @classmethod
    def _every_role_configured(cls, roles: dict[Role, RoleConfig]) -> dict[Role, RoleConfig]:
        missing = sorted(set(get_args(Role)) - set(roles))
        if missing:
            raise ValueError(f"missing roles: {missing}")
        return roles

    @model_validator(mode="after")
    def _case_budget_within_run_budget(self) -> Self:
        if self.budget_usd_per_case > self.budget_usd_per_run:
            raise ValueError("budget_usd_per_case must not exceed budget_usd_per_run")
        return self

    @model_validator(mode="after")
    def _every_role_model_priced(self) -> Self:
        for role, config in self.roles.items():
            if config.model not in self.pricing_usd_per_mtok:
                raise ValueError(f"role {role} model {config.model!r} has no pricing entry")
        return self


class EvalThresholds(StrictModel):
    false_yes_rate: Probability
    false_commit_rate: Probability
    field_accuracy: Probability
    persona_fidelity: Probability
    call_outcome_accuracy: Probability
    phi_leak_rate: Probability
    disclosure_rate: Probability
    scenario_pass_rate: Probability


class EvalSuites(StrictModel):
    smoke: NonEmptyStrings
    all: Literal["*"]


class Evals(StrictModel):
    thresholds: EvalThresholds
    suites: EvalSuites


class PolicyConfig(StrictModel):
    timezone: Zone
    business_hours: BusinessHours
    holidays: tuple[date, ...]
    scheduler: Scheduler
    sourcing: Sourcing
    selection: Selection
    evidence: Evidence
    retry: Retry
    call: Call
    order: Order
    fulfillment: Fulfillment
    patient: Patient
    escalation_sla_hours: EscalationSlaHours
    medicare: Medicare
    llm: LlmConfig
    evals: Evals


def _env_name(prefix: str, field_name: str, field: FieldInfo) -> str:
    alias = field.validation_alias
    return alias.lower() if isinstance(alias, str) else f"{prefix}{field_name}".lower()


class _UnknownKeyGuard(PydanticBaseSettingsSource):
    def __init__(
        self, settings_cls: type[BaseSettings], dotenv_settings: DotEnvSettingsSource
    ) -> None:
        super().__init__(settings_cls)
        self._dotenv_settings = dotenv_settings

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        prefix = self.config["env_prefix"].lower()
        known = {
            _env_name(prefix, name, field) for name, field in self.settings_cls.model_fields.items()
        }
        present = {name.lower() for name in os.environ} | set(self._dotenv_settings.env_vars)
        unknown = sorted(name for name in present if name.startswith(prefix) and name not in known)
        if unknown:
            raise ConfigError(f"unknown settings key(s): {', '.join(unknown).upper()}")
        return {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DME_", env_file=".env", extra="ignore")

    data_dir: Path = Path("var")
    policy_path: Path = Path("config/policy.yaml")
    anthropic_api_key: Annotated[SecretStr | None, BeforeValidator(_blank_to_none)] = Field(
        default=None, validation_alias="ANTHROPIC_API_KEY"
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        assert isinstance(dotenv_settings, DotEnvSettingsSource)
        guard = _UnknownKeyGuard(settings_cls, dotenv_settings)
        return (init_settings, env_settings, dotenv_settings, guard, file_secret_settings)

    @field_validator("data_dir", mode="before")
    @classmethod
    def _data_dir_not_blank(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("must not be blank")
        return value


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise ConfigError(f"duplicate key {key!r} at {key_node.start_mark}")
            seen.add(key)
        return super().construct_mapping(node, deep)


def _read_policy_document(policy_file: Path) -> object:
    with policy_file.open(encoding="utf-8") as stream:
        document = yaml.load(stream, Loader=_UniqueKeyLoader)
    if document is None:
        raise ConfigError(f"policy file is empty: {policy_file}")
    return document


def load_policy(path: Path | None = None) -> PolicyConfig:
    policy_file = path if path is not None else Settings().policy_path
    return PolicyConfig.model_validate(_read_policy_document(policy_file))
