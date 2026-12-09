# DME coordinator: write-up

## Sequencing

The brief offers two paths: automate everything shallowly, or automate one piece genuinely and sketch the rest. I took the second. The deep piece is **supplier outreach**. It is voice-only, high-volume, and where false information does the most damage. One wrong "yes, we deliver to that ZIP" sends a patient to a supplier that cannot serve them.

Order of work:

1. **Engine first.** Events, transition tables, a pure reconciler, a journaled activity runner, crash recovery. Everything depends on it, and it needs no LLM.
2. **The deep piece.** LLM gateway, ports and a simulated world, then caller, extractor, blind verifier, selection and the commit call.
3. **The mock loop.** Order, handoff, patient text and delivery as deterministic steps labelled `[MOCK]`, so the demo runs the whole case. The PCP never converses; the signed order's arrival is scripted. Assumption: Eleanor consented at intake to us contacting suppliers and her PCP for her.

Each phase is one commit with a red-team pass. The build was AI-assisted (Claude Code, with a fresh-context agent attacking each phase). The invitation asked for at least three hours with no hard limit; I spent the extra time on depth in one piece rather than breadth.

## Technology and architecture

Python 3.12, Pydantic v2, the Anthropic SDK with structured outputs. A CLI, no web service.

- **Event-sourced case.** State is a fold over an append-only JSONL log. The reconciler is a pure function from state to commands. Time comes from an injected clock.
- **Journaled side effects.** Every call, fax and SMS is journaled with a deterministic idempotency key before it runs. Faxes and SMS cannot send twice on a re-drive. Calls are retried by design, and a commit retry first asks whether the referral already exists.
- **Fences.** import-linter: only `dme.llm` imports `anthropic`; domain and policy are pure.

Diagrams: [architecture.md](architecture.md).

**Where AI sits, and the guard on each use:**

| AI does | Guard that catches its mistakes |
|---|---|
| Converses on calls (caller) | Closed tool set, per-call plan, turn caps, disclosure spoken by code to the human (never into the IVR), PHI by construction plus post-call scan |
| Transcript to supplier answers (extractor) | Verbatim counterparty quote, cited turn, no negation, one question per answer; otherwise UNKNOWN |
| Blind second read (verifier) | Answers compared by code; disagreement means clarification, then skip |
| Commit facts (confirmation, fax number) | Verified quote in a single-question turn; fax digit-matched; an attempt that may have connected marks the referral possibly placed; unconfirmed means retry the same supplier, never a second referral |
| Simulated counterparts (harness) | Run in every demo, never visible to the engine; persona fidelity 48 of 48 |

**Where AI is kept out, and why:**

| Decision | Done by | Reason |
|---|---|---|
| Eligibility, qualification | Code over verified answers | A model must not decide who qualifies. |
| Evidence verification | Code: verbatim quote, counterparty turn, no negation, one question per answer | A bare "Yes." to a compound question is not evidence. |
| Supplier selection | Code: delivery time, participation, distance | Explainable and testable. |
| PHI disclosure | Plan construction plus post-call scan | Prompts can be talked around. |
| Order code check | Code | Billing is exact-match. |
| Patient messages | Config templates | No invented cost or dates. |
| Retries, timing | Config retry table | Auditable. |
| Escalation | Code rules | Safety paths must be deterministic. |

## The cut list

- **Operator UI to resolve escalations:** the case waits for a human; "comes back to a human" is the hand-off point.
- **LLM order extraction from fax:** the code check on a mock order proves the gate; OCR is a separate risk.
- **Patient reply handling:** needs a classifier and a clinical screen; patients only get outbound templates.
- **HTTP API and auth:** the brief needs a demo, not a service.
- **Persistence beyond JSONL:** local prototype.
- **Real telephony and fax:** simulated ports.
- **Full live eval:** nine scenarios exist; the live smoke covers three.
- **Post-handoff watchdog:** the mock assumes confirmation.

## What's next

**One more day:** the post-handoff watchdog, then a larger live eval over all nine scenarios. These close the two honest gaps: the mock assumes confirmation, and the sample is small.

**Two weeks:** real telephony and fax behind the existing ports, then LLM order extraction under the same evidence rule, patient replies, a durable store and an API with auth. Risk sets the order: real audio first.

## Measured results

Live smoke, 3 scenarios ([eval-report.md](eval-report.md)), passed, $1.1741:

- False YES: 0 of 37 hard-field answers (95% upper bound 9.4%); false commits 0 of 3.
- PHI leak: 0 of 16 calls. Disclosure: 16 of 16. Persona fidelity: 48 of 48.
- Field accuracy: 69 of 73.
- Production cost per case: $0.3739 in smoke. Recorded demos: $0.4510 (`leading_question_trap`) and $0.3592 (`order_request_lost`). Simulator spend is reported separately. Total live spend for the whole build: $11.38.

**Red team.** Fresh-context agents attacked every phase. The final whole-repo pass found three remaining double-referral paths: a failed or abandoned commit, `WRONG_NUMBER` after speech, and an existing-referral check by reference only. All are closed: a commit attempt that may have connected marks the referral possibly placed, and exhausted attempts escalate. One question per answer is now enforced in code with per-field keywords.

**Live-run failures caught.** All were simulator-fidelity gaps; the product rules held, and each time the case escalated rather than double-booking.
- Sim suppliers lacked a fax number, so no commit could verify.
- Sim suppliers lacked a confirmation reference.
- The sim ledger over-counted re-confirmations.
