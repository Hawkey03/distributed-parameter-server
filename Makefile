
.PHONY: setup setup-env generate test run-server run-worker

# Set up dependencies and enter an activated interactive Bash shell.
setup:
	bash scripts/setup.sh --shell

# Install dependencies without opening a shell (for automation).
setup-env:
	bash scripts/setup.sh

test:
	uv run pytest tests/

generate:
	buf generate

run-server:
	uv run python -m src.server.main

run-worker:
	uv run python -m src.worker.main
