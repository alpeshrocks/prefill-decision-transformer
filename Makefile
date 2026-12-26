.PHONY: setup lint typecheck test check demo baselines bench report results ollama

setup:  ## install Python dependencies
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

demo:  ## offline demo: parallel star-attention decision pass and permutation check
	uv run prefill-decision demo

baselines:  ## run Bayes oracle and TF-IDF logistic regression baselines
	uv run prefill-decision baselines

bench:  ## run parallel-K vs sequential-K prefill inference benchmark
	uv run prefill-decision bench-parallel

report:  ## rebuild results/RESULTS.md and README tables from raw result artifacts
	uv run python scripts/report.py

results: baselines bench report  ## regenerate baselines, parallel bench, and reports

ollama:  ## optional local Ollama autoregressive JSON baseline (requires running Ollama)
	uv run prefill-decision ollama --model llama3.2:latest --split balanced --limit 40 --perm-examples 10
