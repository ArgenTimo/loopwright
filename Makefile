.PHONY: ci fast lint type test docs
fast:
	uv run pytest -m "not slow" -x -q
lint:
	uv run ruff check . && uv run ruff format --check .
type:
	uv run mypy
test:
	uv run pytest -q
docs:
	uv run lw effects doc
ci: lint type test
	uv run lw effects doc && git diff --exit-code docs/EFFECTS.md
