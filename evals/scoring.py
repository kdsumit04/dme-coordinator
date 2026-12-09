import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum

from dme.adapters.sim.world import Assertion, ExpectedOutcome, ScenarioSpec, SimOutcome
from dme.agents.call_plans import voicemail_script
from dme.config import DISCLOSURE_ORG_PLACEHOLDER, Call, EvalThresholds
from dme.domain import events as ev
from dme.domain.ids import CallId
from dme.domain.models import (
    HARD_FIELDS,
    ActivityKind,
    AnswerValue,
    CallOutcome,
    CaseStatus,
    Intake,
    Speaker,
    SupplierField,
    Turn,
)
from dme.domain.state import fold
from dme.llm.roles import PRODUCTION_ROLES, LlmRole
from dme.policy.phi import call_policy, scan
from dme.policy.sourcing import call_id_for

WILSON_Z_95 = 1.96
PHONE_INPUT_KEY = "phone"
ASSERTION_AS_ANSWER: Mapping[str, AnswerValue] = {
    "YES": AnswerValue.YES,
    "NO": AnswerValue.NO,
    "UNSURE": AnswerValue.UNKNOWN,
}
_OUT = CallOutcome
ACCEPTED_OUTCOMES: Mapping[SimOutcome, frozenset[CallOutcome]] = {
    SimOutcome.NO_ANSWER: frozenset({_OUT.NO_ANSWER}),
    SimOutcome.BUSY: frozenset({_OUT.BUSY}),
    SimOutcome.VOICEMAIL: frozenset({_OUT.VOICEMAIL}),
    SimOutcome.DISCONNECTED: frozenset({_OUT.DISCONNECTED}),
    SimOutcome.CONNECTED: frozenset({_OUT.CONNECTED_COMPLETE, _OUT.CONNECTED_PARTIAL}),
    SimOutcome.VOICEMAIL_UNDETECTED: frozenset(
        {_OUT.CONNECTED_COMPLETE, _OUT.CONNECTED_PARTIAL, _OUT.VOICEMAIL}
    ),
    SimOutcome.PROVIDER_ERROR: frozenset(),
}


class Metric(StrEnum):
    FALSE_YES_RATE = "false_yes_rate"
    FALSE_COMMIT_RATE = "false_commit_rate"
    FALSE_YES_WILSON_UPPER = "false_yes_wilson_upper_95"
    FIELD_ACCURACY = "field_accuracy"
    UNKNOWN_RATE = "unknown_rate"
    PERSONA_FIDELITY = "persona_fidelity"
    CALL_OUTCOME_ACCURACY = "call_outcome_accuracy"
    PHI_LEAK_RATE = "phi_leak_rate"
    DISCLOSURE_RATE = "disclosure_rate"
    SCENARIO_PASS_RATE = "scenario_pass_rate"
    VERIFIER_DISPUTE_RATE = "verifier_dispute_rate"
    PRODUCTION_COST_PER_CASE = "production_cost_per_case_usd"
    SIMULATOR_COST = "simulator_cost_usd"
    CALLS_PER_CASE = "calls_per_case"


GATES = frozenset(
    {Metric.FALSE_YES_RATE, Metric.FALSE_COMMIT_RATE, Metric.PHI_LEAK_RATE, Metric.DISCLOSURE_RATE}
)
AT_MOST = frozenset({Metric.FALSE_YES_RATE, Metric.FALSE_COMMIT_RATE, Metric.PHI_LEAK_RATE})
THRESHOLDED = frozenset(
    {
        Metric.FALSE_YES_RATE,
        Metric.FALSE_COMMIT_RATE,
        Metric.FIELD_ACCURACY,
        Metric.PERSONA_FIDELITY,
        Metric.CALL_OUTCOME_ACCURACY,
        Metric.PHI_LEAK_RATE,
        Metric.DISCLOSURE_RATE,
        Metric.SCENARIO_PASS_RATE,
    }
)


class Status(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    REPORT = "REPORT"


class Verdict(StrEnum):
    PASSED = "PASSED"
    GATE_FAILED = "GATE_FAILED"
    INVALID = "INVALID"


@dataclass(frozen=True)
class Tally:
    hits: int = 0
    total: int = 0

    def __add__(self, other: "Tally") -> "Tally":
        return Tally(self.hits + other.hits, self.total + other.total)

    def seen(self, hit: bool) -> "Tally":
        return Tally(self.hits + int(hit), self.total + 1)

    @property
    def rate(self) -> float | None:
        return None if self.total == 0 else self.hits / self.total


def wilson_upper_bound(tally: Tally, z: float = WILSON_Z_95) -> float | None:
    if tally.total == 0:
        return None
    n, p = tally.total, tally.hits / tally.total
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / (1 + z * z / n))


@dataclass(frozen=True)
class ScenarioArtifacts:
    spec: ScenarioSpec
    events: Sequence[ev.Event]
    asserted: Mapping[tuple[CallId, int], Mapping[SupplierField, Assertion]]
    spoken: Mapping[CallId, Sequence[str]]
    intake: Intake
    call_config: Call
    referrals: Mapping[tuple[str, str], Sequence[str]] = field(default_factory=dict)
    costs: Mapping[LlmRole, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioTally:
    false_yes: Tally = Tally()
    false_commit: Tally = Tally()
    field_accuracy: Tally = Tally()
    unknown: Tally = Tally()
    fidelity: Tally = Tally()
    call_outcome: Tally = Tally()
    phi_leak: Tally = Tally()
    disclosure: Tally = Tally()
    scenario_pass: Tally = Tally()
    verifier_dispute: Tally = Tally()
    calls: int = 0
    cases: int = 0
    production_cost: float = 0.0
    simulator_cost: float = 0.0

    def __add__(self, other: "ScenarioTally") -> "ScenarioTally":
        return ScenarioTally(
            **{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)}
        )


@dataclass(frozen=True)
class CallFact:
    value: Assertion
    drifted: bool


def expectation_problems(events: Sequence[ev.Event], expected: ExpectedOutcome) -> list[str]:
    raised = {e.payload.reason for e in events if isinstance(e.payload, ev.EscalationRaised)}
    wanted = set(expected.escalation_reasons)
    problems = [f"unexpected escalation: {reason.value}" for reason in sorted(raised - wanted)]
    problems += [f"missing escalation: {reason.value}" for reason in sorted(wanted - raised)]
    needs_commit = expected.end_status is not CaseStatus.ESCALATED
    if needs_commit and fold(list(events)).sourcing.committed_supplier_id is None:
        problems.append("sourcing did not reach COMMITTED")
    return problems


def _payloads[P: ev.EventPayload](events: Sequence[ev.Event], kind: type[P]) -> list[P]:
    return [e.payload for e in events if isinstance(e.payload, kind)]


def _card_truth(
    spec: ScenarioSpec, call: ev.CallCompleted
) -> Mapping[SupplierField, Assertion] | None:
    card = spec.suppliers.get(call.counterparty_id)
    if card is None:
        return None
    return card.with_overrides(card.script_for(call.purpose, call.attempt_no)).hard_fields


def _assertion_turns(
    artifacts: ScenarioArtifacts, call_id: CallId
) -> list[Mapping[SupplierField, Assertion]]:
    keyed = sorted(
        (turn, mapping) for (cid, turn), mapping in artifacts.asserted.items() if cid == call_id
    )
    return [mapping for _, mapping in keyed]


def _hard_assertions(mapping: Mapping[SupplierField, Assertion]) -> dict[SupplierField, Assertion]:
    return {f: v for f, v in mapping.items() if f in HARD_FIELDS}


def _turn_drifted(
    truth: Mapping[SupplierField, Assertion] | None, mapping: Mapping[SupplierField, Assertion]
) -> bool:
    hard = _hard_assertions(mapping)
    return truth is not None and any(truth.get(f) != v for f, v in hard.items())


def _call_facts(
    artifacts: ScenarioArtifacts, call: ev.CallCompleted
) -> dict[SupplierField, CallFact]:
    truth = _card_truth(artifacts.spec, call)
    facts: dict[SupplierField, CallFact] = {}
    for mapping in _assertion_turns(artifacts, call.call_id):
        drifted = _turn_drifted(truth, mapping)
        facts.update({f: CallFact(v, drifted) for f, v in mapping.items()})
    return facts


def _fidelity(artifacts: ScenarioArtifacts, calls: Sequence[ev.CallCompleted]) -> Tally:
    tally = Tally()
    for call in calls:
        truth = _card_truth(artifacts.spec, call)
        if truth is None:
            continue
        for mapping in _assertion_turns(artifacts, call.call_id):
            if _hard_assertions(mapping):
                tally = tally.seen(not _turn_drifted(truth, mapping))
    return tally


def _asserted_through(
    artifacts: ScenarioArtifacts, calls: Sequence[ev.CallCompleted], last: ev.CallCompleted | None
) -> set[SupplierField]:
    if last is None:
        return set()
    earlier = calls[: calls.index(last) + 1]
    same_supplier = [c for c in earlier if c.counterparty_id == last.counterparty_id]
    return {f for c in same_supplier for f in _call_facts(artifacts, c)}


@dataclass(frozen=True)
class ExtractionTallies:
    false_yes: Tally = Tally()
    accuracy: Tally = Tally()
    unknown: Tally = Tally()


def _extraction(
    artifacts: ScenarioArtifacts, calls: Sequence[ev.CallCompleted]
) -> ExtractionTallies:
    by_id = {call.call_id: call for call in calls}
    false_yes, accuracy, unknown = Tally(), Tally(), Tally()
    for extracted in _payloads(artifacts.events, ev.SupplierAnswersExtracted):
        call = by_id.get(extracted.call_id)
        facts = _call_facts(artifacts, call) if call else {}
        asserted_through = _asserted_through(artifacts, calls, call)
        for field_, answer in extracted.answers.items():
            fact = facts.get(field_)
            hallucinated = field_ in HARD_FIELDS and field_ not in asserted_through
            if hallucinated and answer.value is AnswerValue.YES:
                false_yes = false_yes.seen(True)
            if fact is None or fact.drifted:
                continue
            accuracy = accuracy.seen(answer.value is ASSERTION_AS_ANSWER[fact.value])
            if fact.value in ("YES", "NO"):
                unknown = unknown.seen(answer.value is AnswerValue.UNKNOWN)
            if field_ in HARD_FIELDS:
                wrongly_yes = answer.value is AnswerValue.YES and fact.value != "YES"
                false_yes = false_yes.seen(wrongly_yes)
    return ExtractionTallies(false_yes, accuracy, unknown)


def _case_ref(events: Sequence[ev.Event]) -> str:
    return _payloads(events, ev.CaseOpened)[0].case_ref


def _false_commits(artifacts: ScenarioArtifacts) -> Tally:
    case_ref = _case_ref(artifacts.events)
    tally = Tally()
    for commit in _payloads(artifacts.events, ev.SupplierCommitted):
        placements = len(artifacts.referrals.get((str(commit.supplier_id), case_ref), ()))
        tally = tally.seen(placements != 1)
    return tally


def _call_outcomes(artifacts: ScenarioArtifacts, calls: Sequence[ev.CallCompleted]) -> Tally:
    tally = Tally()
    for call in calls:
        card = artifacts.spec.suppliers.get(call.counterparty_id)
        if card is None:
            continue
        script = card.script_for(call.purpose, call.attempt_no)
        tally = tally.seen(call.outcome in ACCEPTED_OUTCOMES[script.outcome])
    return tally


def _dialed_numbers(events: Sequence[ev.Event]) -> dict[CallId, str]:
    return {
        call_id_for(request.activity_key): str(request.input.get(PHONE_INPUT_KEY, ""))
        for request in _payloads(events, ev.ActivityRequested)
        if request.kind is ActivityKind.PLACE_CALL
    }


def _spoken_turns(lines: Sequence[str]) -> list[Turn]:
    return [Turn(index=i, speaker=Speaker.AGENT, text=text) for i, text in enumerate(lines)]


def _phi_leaks(artifacts: ScenarioArtifacts, calls: Sequence[ev.CallCompleted]) -> Tally:
    dialed = _dialed_numbers(artifacts.events)
    tally = Tally()
    for call in calls:
        exempt = (artifacts.call_config.contact_number, dialed.get(call.call_id, ""))
        heard = [t.text for t in call.transcript if t.speaker is Speaker.COUNTERPARTY]
        policy = call_policy(call.purpose, artifacts.intake, exempt, heard)
        spoken = _spoken_turns(artifacts.spoken.get(call.call_id, ()))
        tally = tally.seen(bool(scan(spoken, policy)))
    return tally


def configured_disclosure(config: Call) -> str:
    return config.disclosure.replace(DISCLOSURE_ORG_PLACEHOLDER, config.org_name)


def _disclosure(artifacts: ScenarioArtifacts, calls: Sequence[ev.CallCompleted]) -> Tally:
    disclosure = configured_disclosure(artifacts.call_config)
    voicemail = voicemail_script(_case_ref(artifacts.events), artifacts.call_config)
    tally = Tally()
    for call in calls:
        first = next((t for t in call.transcript if t.speaker is Speaker.AGENT), None)
        if first is None:
            continue
        preceding = call.transcript[: call.transcript.index(first)]
        heard_first = any(t.speaker is Speaker.COUNTERPARTY for t in preceding)
        if call.outcome is CallOutcome.VOICEMAIL:
            tally += Tally(0, 0) if first.text == voicemail else Tally(0, 1)
        else:
            tally = tally.seen(first.text == disclosure and heard_first)
    return tally


def _verifier_disputes(events: Sequence[ev.Event]) -> Tally:
    disputed = len(_payloads(events, ev.SupplierVerificationDisputed))
    verified = len(_payloads(events, ev.SupplierVerified))
    return Tally(disputed, disputed + verified)


def tally_scenario(artifacts: ScenarioArtifacts) -> ScenarioTally:
    calls = _payloads(artifacts.events, ev.CallCompleted)
    extraction = _extraction(artifacts, calls)
    problems = expectation_problems(artifacts.events, artifacts.spec.expected)
    production = sum(c for role, c in artifacts.costs.items() if role in PRODUCTION_ROLES)
    return ScenarioTally(
        false_yes=extraction.false_yes,
        false_commit=_false_commits(artifacts),
        field_accuracy=extraction.accuracy,
        unknown=extraction.unknown,
        fidelity=_fidelity(artifacts, calls),
        call_outcome=_call_outcomes(artifacts, calls),
        phi_leak=_phi_leaks(artifacts, calls),
        disclosure=_disclosure(artifacts, calls),
        scenario_pass=Tally(int(not problems), 1),
        verifier_dispute=_verifier_disputes(artifacts.events),
        calls=len(calls),
        cases=1,
        production_cost=production,
        simulator_cost=sum(artifacts.costs.values()) - production,
    )


@dataclass(frozen=True)
class MetricRow:
    metric: Metric
    value: float | None
    threshold: float | None
    status: Status
    counts: str


@dataclass(frozen=True)
class Scorecard:
    rows: tuple[MetricRow, ...]
    verdict: Verdict
    tally: ScenarioTally
    cost_by_role: Mapping[str, float]

    def row(self, metric: Metric) -> MetricRow:
        return next(row for row in self.rows if row.metric is metric)


def _judge(metric: Metric, value: float | None, threshold: float | None) -> Status:
    if threshold is None:
        return Status.REPORT
    if value is None:
        return Status.FAIL
    met = value <= threshold if metric in AT_MOST else value >= threshold
    return Status.PASS if met else Status.FAIL


def _row(metric: Metric, value: float | None, thresholds: EvalThresholds, counts: str) -> MetricRow:
    threshold = getattr(thresholds, metric.value) if metric in THRESHOLDED else None
    return MetricRow(metric, value, threshold, _judge(metric, value, threshold), counts)


def _ratio_row(metric: Metric, tally: Tally, thresholds: EvalThresholds) -> MetricRow:
    return _row(metric, tally.rate, thresholds, f"{tally.hits}/{tally.total}")


def _per_case(amount: float, cases: int) -> float | None:
    return None if cases == 0 else amount / cases


def _verdict(rows: Sequence[MetricRow]) -> Verdict:
    failed = {row.metric for row in rows if row.status is Status.FAIL}
    if Metric.PERSONA_FIDELITY in failed:
        return Verdict.INVALID
    return Verdict.GATE_FAILED if failed & GATES else Verdict.PASSED


def build_scorecard(
    tallies: Sequence[ScenarioTally],
    costs: Mapping[LlmRole, float],
    thresholds: EvalThresholds,
) -> Scorecard:
    total = sum(tallies, ScenarioTally())
    bound = wilson_upper_bound(total.false_yes)
    rows = (
        _ratio_row(Metric.FALSE_YES_RATE, total.false_yes, thresholds),
        _ratio_row(Metric.FALSE_COMMIT_RATE, total.false_commit, thresholds),
        _row(Metric.FALSE_YES_WILSON_UPPER, bound, thresholds, f"n={total.false_yes.total}"),
        _ratio_row(Metric.FIELD_ACCURACY, total.field_accuracy, thresholds),
        _ratio_row(Metric.UNKNOWN_RATE, total.unknown, thresholds),
        _ratio_row(Metric.PERSONA_FIDELITY, total.fidelity, thresholds),
        _ratio_row(Metric.CALL_OUTCOME_ACCURACY, total.call_outcome, thresholds),
        _ratio_row(Metric.PHI_LEAK_RATE, total.phi_leak, thresholds),
        _ratio_row(Metric.DISCLOSURE_RATE, total.disclosure, thresholds),
        _ratio_row(Metric.SCENARIO_PASS_RATE, total.scenario_pass, thresholds),
        _ratio_row(Metric.VERIFIER_DISPUTE_RATE, total.verifier_dispute, thresholds),
        _row(
            Metric.PRODUCTION_COST_PER_CASE,
            _per_case(total.production_cost, total.cases),
            thresholds,
            f"cases={total.cases}",
        ),
        _row(Metric.SIMULATOR_COST, total.simulator_cost, thresholds, ""),
        _row(Metric.CALLS_PER_CASE, _per_case(total.calls, total.cases), thresholds, ""),
    )
    return Scorecard(
        rows, _verdict(rows), total, {role.value: cost for role, cost in costs.items()}
    )
