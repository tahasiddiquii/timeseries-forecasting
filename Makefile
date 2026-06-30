.DEFAULT_GOAL := help
PY ?= python3.12

.PHONY: help setup install dev lint fmt test benchmark report forecast features demo clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## Create the virtualenv (Python 3.12)
	$(PY) -m venv .venv

install: ## Install the package
	. .venv/bin/activate && pip install -e .

dev: setup ## Create venv + install with dev extras
	. .venv/bin/activate && pip install -e ".[dev]"

lint: ## Ruff lint + format check
	. .venv/bin/activate && ruff check . && ruff format --check .

fmt: ## Auto-format with ruff
	. .venv/bin/activate && ruff format . && ruff check --fix .

test: ## Run the test suite
	. .venv/bin/activate && pytest -q

benchmark: ## Backtest all models + CI gate
	. .venv/bin/activate && ts-forecast benchmark

report: ## Regenerate the example benchmark report
	. .venv/bin/activate && ts-forecast benchmark --report reports/benchmark_report_example.md

forecast: ## Forecast future months (MODEL=ets STEPS=12)
	. .venv/bin/activate && ts-forecast forecast --model $(or $(MODEL),ets) --steps $(or $(STEPS),12)

features: ## Evaluate the supervised feature pipeline
	. .venv/bin/activate && ts-forecast features

demo: ## Benchmark + feature view
	. .venv/bin/activate && ts-forecast demo

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
