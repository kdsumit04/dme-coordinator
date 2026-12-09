# Anthropic API contract notes

**Source:** bundled Anthropic SDK docs (cached 2026-11-03), not yet re-checked against live docs. Re-verify before P3.

| ID | Fact | Used by |
|---|---|---|
| A1 | `claude-opus-5-5` costs $4 per MTok input, $20 per MTok output, and $0.20 per MTok for cache reads. It has a 1M-token context and up to 128K output tokens. | D21 pricing config |
| A2 | On Opus 5.5 thinking is always on. Sending `thinking: {type: "disabled"}` or `budget_tokens` returns 400. Depth is controlled with `output_config: {effort: ...}`, whose default is `medium`, so set it explicitly. | D21 |
| A3 | On Opus 5.5, forced `tool_choice` (`any` or `tool`) returns 400. Use `auto` together with `strict: true` tools, which requires `additionalProperties: false` plus `required`. | D9 |
| A4 | Structured output: `client.messages.parse(model=..., output_format=PydanticModel)` returns `response.parsed_output`. The legacy `output_format` on `create` is deprecated in favour of `output_config.format`. | D11, D17, D21 |
| A5 | Refusals come back as `stop_reason == "refusal"` with `stop_details`, so check this before reading content. Server-side fallback is enabled with `betas=["server-side-fallback-2026-07-01"]` plus `fallbacks="default"`. | D21 |
| A6 | The SDK retries twice by default, and timeouts are retried. Its exceptions are typed (`RateLimitError`, `APIStatusError`, `APIConnectionError`, ...). Catch them most-specific-first. | D21 |
| A7 | Prompt caching is a prefix match. Mark the stable system prompt with `cache_control: {type: "ephemeral"}` and put volatile content after it. | D21 |
| A8 | Assistant prefill is rejected on Opus 5.5. | D21 |
| A9 | Credentials resolve in this order: `ANTHROPIC_API_KEY`, then the `ant auth login` profile. The zero-arg client picks up whichever is set. | O2 |
| A10 | Claude Haiku 5.5, `claude-haiku-5-5`: $0.10 per MTok input and $0.50 per MTok output for prompts ≤100K tokens; $0.50 / $2.50 above. Adaptive thinking on by default; `effort` supported. Source: bundled docs, re-verify before P3. Fallback if personas drift: Sonnet 5.5, `claude-sonnet-5-5`, $2 / $10 per MTok. | D21 SIM_COUNTERPARTY, O3 |
| A11 | In the installed SDK (`anthropic` 2.18.0), `fallbacks` and `betas` exist only on `client.beta.messages.{create,parse}`; `beta.messages.parse(output_format=Model)` merges into `output_config.format` and returns `parsed_output`, but raises on invalid output before the caller sees `usage`. So the gateway calls `beta.messages.create` with `output_config.format` (from the public `anthropic.transform_schema`) and validates the text itself, which keeps billed refusals and invalid outputs visible to the budget. Verified on disk 2026-12-09: `resources/beta/messages/messages.py`, `types/anthropic_beta_param.py:32`. | D21 |
| A12 | The SDK's HTTP layer is `httpx2`, not `httpx`; passing an `httpx.AsyncClient` raises TypeError. Mock transports in tests must be `httpx2.MockTransport`. Verified on disk 2026-12-09: `_base_client.py:42`. | T3.3, T3.9 |
