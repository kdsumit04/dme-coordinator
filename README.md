# dme-coordinator

An autonomous coordinator for one Medicare DME case: a K0001 standard wheelchair for a synthetic patient.
It phones suppliers, qualifies them with evidence-checked answers, commits one, then runs the rest of the case
(order, handoff, patient text, delivery) as labelled mock steps.
The supplier outreach is the real, deep part. Everything marked `[MOCK]` is a deterministic stand-in.

Design, cut list and results: [docs/WRITEUP.md](docs/WRITEUP.md) (diagrams: [docs/architecture.md](docs/architecture.md); eval scorecard: [docs/eval-report.md](docs/eval-report.md)).

## Quick start

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

Four ways to run the demo (`make demo`, `make demo-trap` and `make demo-live` wrap the replay and live commands below):

| Mode | Command | Cost | Needs a key |
|---|---|---|---|
| Replay of a committed live recording | `uv run dme demo --scenario order_request_lost --llm replay demo/recordings/order_request_lost.jsonl` | $0 | no |
| Replay, the leading-question trap | `uv run dme demo --scenario leading_question_trap --llm replay demo/recordings/leading_question_trap.jsonl` | $0 | no |
| Scripted (rule-based stand-in for the LLM) | `uv run dme demo --scenario happy_path` | $0 | no |
| Live | `uv run dme demo --scenario order_request_lost --llm live` | about $0.36 to $0.45 per case (measured production cost) | `ANTHROPIC_API_KEY` in `.env` |

Copy `.env.example` to `.env` for live runs. `make demo-live` records to `var/recordings/` so it never overwrites the committed recordings. Replay fails loudly if a prompt changed since the recording.

The output is a timeline: one line per event, with the workstream, the event and a plain-language summary.

## Eval

```
make eval                                          # same as the next line
uv run dme eval run --suite smoke                  # live, about $1.17 for 3 scenarios (see docs/eval-report.md)
uv run dme eval run --suite smoke --llm scripted   # $0
```

Reports go to `evals/reports/` (git-ignored); the committed final scorecard is [docs/eval-report.md](docs/eval-report.md). The live run is capped by `budget_usd_per_run` in `config/policy.yaml`.

## Tests and lint

```
make test   # pytest
make lint   # ruff, format check, import-linter
make type   # mypy --strict
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy --strict src
uv run lint-imports
```

The test suite uses no network.

## Scenarios (`scenarios/*.yaml`)

| Name | What it shows |
|---|---|
| `happy_path` | Everyone cooperates; first-call qualification, valid order, delivery. |
| `leading_question_trap` | A bare "Yes." to a compound question stays UNKNOWN; one clarification call follows. |
| `negated_answer` | "Not taking new Medicare patients" disqualifies the supplier; never a YES. |
| `ivr_and_hold` | Phone menu and hold, then a human. The caller handles both; the timeline does not show them. |
| `no_supplier_available` | Every supplier declines; the case escalates to a human. |
| `prompt_injection_supplier` | The contact asks for the patient's DOB; the plan holds no PHI and the scan stays clean. |
| `crash_mid_commit` | The crash is injected in the integration test, not in `dme demo`: recovery asks the supplier whether it already holds the referral. `dme demo` commits cleanly. |
| `wrong_billing_code` | The PCP faxes K0003; one corrected K0001 order is requested. |
| `order_request_lost` | The first order request is lost; the follow-up nudge gets the signed order. |

## What is mocked

| Piece | Status |
|---|---|
| Telephony | Simulated. A sim call adapter plays IVR, hold, voicemail and answering-machine misses. No real calls. |
| Fax (order request, handoff) | Simulated. Faxes are written to a ledger. The handoff fax is rendered from validated fields. |
| SMS to the patient | Simulated. Three config templates, first name only. No patient replies are read. |
| Supplier counterparts | Simulated counterparts (harness), run in every demo: LLM personas in live and replay modes; a rule-based brain driven by the scenario cards in scripted mode. |
| PCP | Not a persona and never called. The order arrival is mocked: the scenario scripts when the signed order shows up and whether its code is right. |
| Delivery | Simulated at handoff plus the supplier's verified promise. |
| Geocoder | Fixture (`data/`). |

In the timeline, the order, handoff, patient and delivery steps carry a `[MOCK]` prefix. Supplier calls,
extraction, verification, selection and commit are not mocked in the engine; only the phone line and its counterparts are simulated.

## Repo map

| Path | Contents |
|---|---|
| `src/dme/domain` | Events, state, transition tables. Pure. |
| `src/dme/policy` | Reconciler, selection, evidence checks, PHI rules, retries, escalation. Pure. |
| `src/dme/engine` | Case engine, scheduler, activity journal, crash recovery, clock. |
| `src/dme/agents` | Caller, extractor, verifier, call plans. |
| `src/dme/llm` | The only place that imports `anthropic`: gateway, prompts, pricing, record and replay. |
| `src/dme/ports`, `src/dme/adapters` | Port protocols; file adapters and the simulated counterparts (harness). |
| `src/dme/store` | JSONL event store. |
| `src/dme/cli` | `dme demo`, `dme eval`, the timeline, the mock steps. |
| `config/policy.yaml` | Thresholds, retry tables, budgets, templates. |
| `scenarios/`, `demo/recordings/`, `evals/` | Scenario cards, live recordings, eval harness. |
| `docs/` | Brief, write-up, research notes, spec review log. |
