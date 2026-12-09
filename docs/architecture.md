# Architecture

## Components

```mermaid
flowchart LR
  CLI[dme demo / eval] --> ENG[Case engine<br/>pure reconciler + activity journal]
  ENG --> STORE[(JSONL event store)]
  ENG --> SRC[Sourcing]
  ENG --> MOCK[Order, handoff, patient SMS,<br/>delivery: MOCK steps]
  SRC --> CAL[Caller LLM<br/>closed tool set]
  CAL --> TEL[Telephony port]
  TEL --> SIM[Sim world<br/>persona LLM or rules]
  SRC --> EXT[Extractor LLM]
  EXT --> EV[Evidence check: code]
  EV --> VER[Blind verifier LLM]
  VER --> SEL[Selection: code]
  CAL & EXT & VER & SIM --> GW[LLM gateway<br/>budget, record, replay]
```

## Event flow

```mermaid
flowchart TD
  A[Case opened] --> B[Sourcing waves by distance]
  A --> O[MOCK: order request faxed to PCP]
  B --> C[Qualify call]
  C --> D[Extract answers]
  D --> E[Blind verify]
  E --> F[Select supplier + standbys]
  F --> G[Commit call]
  G -->|unconfirmed| G
  G -->|verified decline| F
  G -->|exhausted, referral possibly placed| X[Escalate to human]
  B -->|no qualified supplier| X
  O -->|nudges exhausted| X
  O --> V[MOCK: code check of signed order]
  V -->|wrong code| O
  V -->|corrections exhausted| X
  G --> V
  V --> H[MOCK: handoff fax to verified fax number]
  H --> S[MOCK: patient SMS]
  H --> L[MOCK: delivery, case completed]
```

The engine folds the event log into state. The reconciler turns state into commands. The activity runner
journals each side effect with an idempotency key, then executes it through a port.
LLMs sit only at the call edges (caller, extractor, verifier); code accepts or rejects their output.
Selection, order checks, patient text, retries and escalation are code and config.
Only `dme.llm` imports the SDK. Adapters implement the ports. Domain and policy are pure.
The sim world and the mock steps stand in for telephony, fax, SMS, the PCP and delivery.
