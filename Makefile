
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

run-experiments:
	uv run python harness/driver.py configs/x1.json
	uv run python harness/driver.py configs/x2-1.json
	uv run python harness/driver.py configs/x2-2.json
	uv run python harness/driver.py configs/x2-3.json
	uv run python harness/driver.py configs/x2-4.json
	uv run python harness/driver.py configs/x2-5.json
	uv run python harness/driver.py configs/x2-6.json
	uv run python harness/driver.py configs/x2-7.json
	uv run python harness/driver.py configs/x2-8.json
	uv run python harness/driver.py configs/x3-bounded-2-stragglers.json
	uv run python harness/driver.py configs/x3-bounded-2.json
	uv run python harness/driver.py configs/x3-bounded-8-stragglers.json
	uv run python harness/driver.py configs/x3-bounded-8.json
	uv run python harness/driver.py configs/x3-eventual-stragglers.json
	uv run python harness/driver.py configs/x3-eventual.json
	uv run python harness/driver.py configs/x3-sequential-stragglers.json
	uv run python harness/driver.py configs/x3-sequential.json