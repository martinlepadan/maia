.PHONY: serve test test-todo test-all lint typecheck format corpus index profile eval

PHILO ?= kant

serve:
	uv run uvicorn philodebat.api.app:app --reload

test:
	uv run pytest -m "not todo and not model"

test-todo:
	uv run pytest -m todo -q

test-all:
	uv run pytest -m ""

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run mypy src

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

corpus:
	uv run python -m philodebat.ingestion $(PHILO)

index:
	uv run python -m philodebat.retrieval.index $(PHILO)

profile:
	uv run python -m philodebat.debate.profile_draft $(PHILO)

eval:
	uv run python -m philodebat.eval
