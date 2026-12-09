.PHONY: lint type test demo demo-trap demo-live eval

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run lint-imports

type:
	uv run mypy --strict src

test:
	uv run pytest -q

demo:
	uv run dme demo --scenario order_request_lost --llm replay demo/recordings/order_request_lost.jsonl

demo-trap:
	uv run dme demo --scenario leading_question_trap --llm replay demo/recordings/leading_question_trap.jsonl

demo-live:
	uv run dme demo --scenario order_request_lost --llm live --record var/recordings/order_request_lost-$$(date +%s).jsonl

eval:
	uv run dme eval run --suite smoke
