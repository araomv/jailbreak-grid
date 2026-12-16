.PHONY: setup test lint smoke

setup:
	uv sync --all-extras

test:
	uv run --no-sync pytest

lint:
	uv run --no-sync ruff check src tests scripts
	uv run --no-sync ruff format --check src tests scripts
	uv run --no-sync mypy

# The whole pipeline on a 0.5B model: generate, judge, report. Run it twice to see resuming work.
smoke:
	uv run --no-sync python scripts/generate.py --config-name e0_smoke
	uv run --no-sync python scripts/judge.py --config-name e0_smoke
	uv run --no-sync python scripts/report.py --config-name e0_smoke
