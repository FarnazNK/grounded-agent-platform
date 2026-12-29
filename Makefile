.PHONY: performance-report install dev lint format-check typecheck test test-unit test-integration eval eval-adversarial eval-refusal eval-hr eval-full eval-ci model-eval-offline security docker-build docker-up docker-down langfuse-up langfuse-down migrate benchmark smoke clean build-RagAgentApi

install:
	pip install -e .

dev:
	pip install -e '.[dev,tracing]'

LINT_PATHS := src tests scripts grpc_demo alembic aws_agent k8s

lint:
	ruff check $(LINT_PATHS)

format-check:
	ruff format --check $(LINT_PATHS)

typecheck:
	mypy src

test: test-unit

test-unit:
	pytest -q -m 'not integration'

test-integration:
	pytest -q -m integration

eval:
	python scripts/run_evals.py --dataset data/eval_datasets/quality.yaml --out benchmarks/results/eval_report.json

eval-adversarial:
	python scripts/run_evals.py --dataset data/eval_datasets/adversarial.yaml --out benchmarks/results/adversarial_eval_report.json --min-refusal-recall 1.0

eval-refusal:
	python scripts/run_evals.py --dataset data/eval_datasets/refusal_holdout.yaml --out benchmarks/results/refusal_holdout_report.json --min-refusal-recall 0.6 --max-false-refusal-rate 0.0

# Larger HR sets; hr_holdout.yaml was held out from reranker tuning.
eval-hr:
	python scripts/run_evals.py --dataset data/eval_datasets/hr_full.yaml --out benchmarks/results/hr_full_eval_report.json
	python scripts/run_evals.py --dataset data/eval_datasets/hr_holdout.yaml --out benchmarks/results/hr_holdout_eval_report.json

eval-full: eval-hr

eval-ci: eval eval-adversarial eval-refusal eval-hr

# Reranker comparison with deterministic answers. For a real model, set
# APP_LLM_PROVIDER/APP_LLM_MODEL and run scripts/run_model_eval.py --judge.
model-eval-offline:
	python scripts/run_model_eval.py --offline

security:
	pip-audit

migrate:
	alembic upgrade head

benchmark:
	python benchmarks/load/run_benchmark.py --out benchmarks/load/results/local-benchmark.json --markdown-out benchmarks/load/results/local-benchmark.md

# Published numbers for the web demo's Performance page (frontend/src/performance.json).
# CI runs the same script with --check and fails if the committed file is stale.
performance-report: eval-ci
	python scripts/run_agent_evals.py --threshold 0.75 --out benchmarks/results/agent_context_eval.json
	python benchmarks/load/run_benchmark.py --assert-p95-ms 500 --out benchmarks/load/results/ci-benchmark.json
	python scripts/build_performance_report.py

smoke:
	python scripts/post_deploy_smoke.py

docker-build:
	docker build -t rag-agent:local .

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down -v

langfuse-up:
	docker compose -f monitoring/langfuse/docker-compose.yml up -d

langfuse-down:
	docker compose -f monitoring/langfuse/docker-compose.yml down

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info coverage.xml .coverage htmlcov

build-RagAgentApi:
	pip install . --target "$(ARTIFACTS_DIR)"
