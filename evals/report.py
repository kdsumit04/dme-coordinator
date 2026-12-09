import json
from pathlib import Path
from typing import Any

from evals.runner import EvalOutcome
from evals.scoring import Metric, MetricRow, Verdict

COST_METRICS = frozenset({Metric.PRODUCTION_COST_PER_CASE, Metric.SIMULATOR_COST})
INVALID_NOTE = (
    "INVALID RUN: persona fidelity is below its threshold; fix the simulator, not the extractor."
)
EMPTY_CELL = "n/a"


def _value_text(row: MetricRow) -> str:
    if row.value is None:
        return EMPTY_CELL
    if row.metric in COST_METRICS:
        return f"${row.value:.4f}"
    if row.metric is Metric.CALLS_PER_CASE:
        return f"{row.value:.2f}"
    return f"{row.value:.4f}"


def _threshold_text(row: MetricRow) -> str:
    return EMPTY_CELL if row.threshold is None else f"{row.threshold:.2f}"


def _scorecard_lines(outcome: EvalOutcome) -> list[str]:
    lines = ["| metric | value | threshold | status | counts |", "|---|---|---|---|---|"]
    for row in outcome.scorecard.rows:
        cells = (row.metric.value, _value_text(row), _threshold_text(row), row.status.value)
        lines.append("| " + " | ".join((*cells, row.counts)) + " |")
    return lines


def _cost_lines(outcome: EvalOutcome) -> list[str]:
    lines = ["| role | cost (USD) |", "|---|---|"]
    costs = outcome.scorecard.cost_by_role
    lines += [f"| {role} | ${cost:.4f} |" for role, cost in sorted(costs.items())]
    lines.append(f"| total | ${sum(costs.values()):.4f} |")
    return lines


def _scenario_lines(outcome: EvalOutcome) -> list[str]:
    lines = []
    for scenario in outcome.scenarios:
        verdict = "PASS" if not scenario.problems else "FAIL: " + "; ".join(scenario.problems)
        lines.append(f"- {scenario.name}: {verdict} (spend ${scenario.spend_usd:.4f})")
    lines += [f"- SKIPPED {entry}" for entry in outcome.skipped]
    return lines


def render_markdown(outcome: EvalOutcome) -> str:
    request = outcome.request
    heading = (
        f"# Eval scorecard {request.stamp}: suite {request.suite.value}, llm {request.mode.value}"
    )
    budget = f"Budget ${outcome.run_budget_usd:.2f}, spent ${outcome.spent_usd:.4f}."
    parts = [heading, f"Verdict: {outcome.scorecard.verdict.value}. {budget}"]
    if outcome.scorecard.verdict is Verdict.INVALID:
        parts.append(INVALID_NOTE)
    parts += [
        "",
        *_scorecard_lines(outcome),
        "",
        *_cost_lines(outcome),
        "",
        *_scenario_lines(outcome),
    ]
    return "\n".join(parts) + "\n"


def _row_json(row: MetricRow) -> dict[str, Any]:
    return {
        "metric": row.metric.value,
        "value": row.value,
        "threshold": row.threshold,
        "status": row.status.value,
        "counts": row.counts,
    }


def render_json(outcome: EvalOutcome) -> str:
    request = outcome.request
    payload = {
        "started_at": request.started_at.isoformat(),
        "suite": request.suite.value,
        "llm": request.mode.value,
        "verdict": outcome.scorecard.verdict.value,
        "run_budget_usd": outcome.run_budget_usd,
        "spent_usd": outcome.spent_usd,
        "metrics": [_row_json(row) for row in outcome.scorecard.rows],
        "cost_by_role": dict(outcome.scorecard.cost_by_role),
        "scenarios": [
            {"name": s.name, "problems": list(s.problems), "spend_usd": s.spend_usd}
            for s in outcome.scenarios
        ],
        "skipped": list(outcome.skipped),
    }
    return json.dumps(payload, indent=2) + "\n"


def write_reports(outcome: EvalOutcome) -> tuple[Path, Path]:
    directory = outcome.request.reports_dir
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{outcome.request.stamp}.json"
    markdown_path = directory / f"{outcome.request.stamp}.md"
    json_path.write_text(render_json(outcome), encoding="utf-8")
    markdown_path.write_text(render_markdown(outcome), encoding="utf-8")
    return json_path, markdown_path
