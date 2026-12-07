# Run every check that CI runs.
check: lint types complexity test

lint:
    uv run ruff format --check
    uv run ruff check

types:
    uv run pyright

complexity:
    uv run xenon --max-absolute A --max-modules A --max-average A src

test:
    uv run pytest

fmt:
    uv run ruff format
    uv run ruff check --fix
