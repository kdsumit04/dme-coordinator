# Industry practice notes (researched 2026-12-09)

These are the practices the design borrows from, and where each one lands in the design. Vendor claims are
self-reported, so the design uses each source's *pattern* and none of its numbers.

## Company context: Mira Mace

- Company stack (public job postings): FastAPI, Next.js, and Postgres.

## Patterns adopted

| Pattern | Who does it publicly | Where it lands |
|---|---|---|
| Constrained caller agent with a closed action set; out-of-scope requests go to a human | Infinitus ("discrete action space"), https://www.infinitus.ai/safety-first-ai/ | D9, D10 |
| Post-call pipeline: transcript → structured JSON → independent judge → auto-approve on agreement, otherwise redo or human | Infinitus, https://infinitus.ai/blog/guardians-of-healthcare-calls-ai-review-in-action | D11, D12 |
| The harness parses the agent's structured outputs, so control flow stays verifiable | Hippocratic AI Polaris, https://arxiv.org/abs/2403.13313 | D3 |
| Workflows (code-defined paths) over autonomous agents when the lifecycle is known | Anthropic, "Building effective agents", https://www.anthropic.com/research/building-effective-agents | D3 |
| Own your control flow; contact humans as a tool call | 12-factor agents (factors 7 and 8), https://humanlayer.dev/blog/12-factor-agents | D3, D20 |
| Durable execution: journaled steps, durable timers, signals for human input, idempotent side effects | Temporal, https://docs.temporal.io/ai/cookbook/human-in-the-loop-python; Restate, https://docs.restate.dev/use-cases/ai-agents | D5, D6, D7 |
| Simulated counterparties (persona + scenario) for logic-level voice-agent testing | Hamming, Coval | D22, D23 |
| IVR traps: answering too early, DTMF-only prompts, hold music ending in "hello?" | Sierra, https://sierra.ai/blog/navigating-ivr-systems | D8 scenario library |
| AMD false positives and negatives; async AMD | Twilio, https://www.twilio.com/docs/voice/answering-machine-detection-faq-best-practices | D8 (no PHI on voicemail) |

## Compliance notes (not legal advice; production items only)

- **FCC, February 2024 (CG Docket 23-362):** AI voices count as "artificial voice" under the TCPA, so
  the existing consent rules apply. Our outbound calls go to businesses (suppliers, the PCP office) and to
  the patient, who has an existing relationship and consent captured at intake (an assumption, §8). UNVERIFIED (no primary source read)
- Outbound AI-voice calls and SMS to the patient need prior express consent under TCPA; the prototype assumes intake captured it (owner item O1).
- **Illinois is an all-party-consent state for recording** (720 ILCS 5/14-2). The caller agent opens
  every call with an AI disclosure and a recording notice (D10). UNVERIFIED (no primary source read)
- **HIPAA minimum necessary.** Supplier qualification calls carry **no patient identifiers**. PHI is
  shared only on the commit call with the one chosen supplier (D10). UNVERIFIED (no primary source read)
- **BAAs are a production prerequisite.** Telephony (Twilio is HIPAA-eligible on its Security and
  Enterprise editions), the LLM vendor (Anthropic offers a conditional BAA), and every subprocessor that
  sees PHI each need one. The prototype uses synthetic data only. UNVERIFIED (no primary source read)

## Gaps not verified

- The specifics of Retell, Bland, LiveKit, and Pipecat.
- Whether the FCC adopted its proposed AI-disclosure rule.
- The healthcare TCPA exemptions.
- Primary sources for evidence-quoting and confidence calibration. This is our own design choice; we
  defend it on its own merits.
