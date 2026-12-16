UV := $(shell command -v uv 2> /dev/null)
PY := .venv/bin/python

.PHONY: all install sync smoke run simulate evals up down mlflow-ui help

## Default: install uv if needed and sync dependencies
all: install sync

## Show help
help:
	@grep -E '^## ' Makefile | sed 's/^## //'

## Install uv if missing
install:
ifdef UV
	@echo "uv already installed"
else
	@curl -LsSf https://astral.sh/uv/install.sh | sh
endif

## Sync dependencies with uv
sync:
	uv sync

## Smoke test without API keys
smoke: sync
	$(PY) smoke_test.py

## Run the experiment (needs GROQ_API_KEY)
run: sync
	OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 $(PY) run_experiment.py

## Serve the MLflow UI on http://localhost:5000
mlflow-ui: sync
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Simulated run: fake model, full traces, no API key
simulate: sync
	OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 $(PY) run_simulated.py

## Run evals from evals/dataset.json (simulated without GROQ_API_KEY)
evals: sync
	OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 $(PY) run_evals.py

## Start Langfuse + MLflow + OTel Collector locally
up:
	docker compose up -d

## Stop local stack
down:
	docker compose down
