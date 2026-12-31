# Grounded Agent Platform

**A toolkit for building AI assistants that answer from your documents and cite their sources.** It checks whether retrieved text supports the question before generating an answer, and the model can also decline when evidence is missing. I built it to practise AI engineering, backend development and LLM operations end to end.

**Python · FastAPI · PostgreSQL · pgvector · React · TypeScript · Docker · GitHub Actions · Prometheus · Redis · Cloudflare Workers AI**

[![CI](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/ci.yml/badge.svg?branch=feature%2Freact-workspace-ui)](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/ci.yml)

[Live demo](https://grounded-agent-web.vercel.app) · [API docs](https://grounded-agent-api.vercel.app/docs)

---

## At a glance

| | |
| --- | --- |
| **What it is** | A multi-tenant document Q&A platform with a web demo and a policy-controlled developer agent |
| **Problem it addresses** | AI assistants need to retrieve relevant information, avoid unsupported answers and protect private workspace data |
| **My role** | Designer and developer |
| **Status** | Web demo and API hosted on Vercel; local Docker setup; earlier revisions CI-verified |
| **Cost to run** | Offline mode requires no paid model API; optional hosted inference is subject to provider limits |

## Skills demonstrated

- **RAG engineering**: hybrid vector and full-text search, reciprocal-rank fusion, lexical reranking and evidence checks
- **LLMOps**: evaluation datasets, refusal and citation checks, latency benchmarks, token limits and deterministic fallback
- **Backend engineering**: FastAPI, PostgreSQL, document ingestion, typed extraction and database migrations
- **Security**: JWT authentication, workspace roles, row-level security, prompt-injection filtering and PII redaction
- **Observability**: Prometheus, Grafana, optional tracing and hash-chained audit events
- **Agent engineering**: planner, coder and reviewer roles with code-enforced tool permissions
- **Frontend engineering**: React and TypeScript, document Q&A, citations and query traces
- **Infrastructure**: Docker Compose, GitHub Actions, Kubernetes and Terraform reference configurations

## How it works

```mermaid
flowchart LR
    A["Ingest documents"] --> B["PostgreSQL + pgvector"]
    Q["Authorize question"] --> C["Retrieve and rerank"]
    B --> C
    C --> D{"Evidence check"}
    D -->|Insufficient| R["Refuse"]
    D -->|Pass| E["Generate answer"]
    E -->|Model declines| R
    E -->|Answer| F["Check citations and redact PII"]
```

1. **Ingest**: documents are parsed, split into chunks and indexed within a workspace.
2. **Authorize**: authentication, workspace permissions and rate limits are checked.
3. **Retrieve**: vector and full-text results are combined and reranked.
4. **Check evidence**: suspicious instructions are filtered out, and questions below the evidence threshold are refused before answer generation.
5. **Generate**: the configured model answers using the retrieved passages or declines if they do not support an answer.
6. **Validate**: citations are checked against retrieved sources, personal information is redacted, and metrics and audit events are recorded.

The public demo uses a separate synthetic handbook, not private workspace data. Its own-file mode searches text locally in the browser without uploading it or calling a model.

More detail: [architecture](docs/architecture.md).

## Verified results

| Check | Documented result |
| --- | --- |
| Held-out correct document citation rate | 60% → 86% with lexical reranking |
| Held-out mean reciprocal rank | 0.74 → 0.91 |
| Tuning-set correct document citation rate | 56% → 94% |
| Unsupported held-out questions refused, real open model | 6 of 9 → 9 of 9 ([method and mistakes](docs/real-model-evaluation.md)) |
| Held-out correct document citation, same real model | 33 of 35 |
| Added reranking p95 latency | Under 1 ms |
| Offline structured extraction | 63/63 sample extractions accepted |
| Invalid extraction rejection | 11/11 rejected |

Except for the two real-model rows, these results come from offline experiments with answers written by code. None is a universal accuracy guarantee. [Evaluation datasets](data/eval_datasets/) · [Performance results](frontend/src/performance.json).

[Previous successful CI run](https://github.com/FarnazNK/grounded-agent-platform/actions/runs/46545733936) verified revision `3e6f6a7`, not the latest frontend.

## Quick start

Requirements: Docker with Compose, or Python 3.11+ and PostgreSQL with pgvector.

```bash
git clone https://github.com/FarnazNK/grounded-agent-platform.git
cd grounded-agent-platform
cp .env.example .env
docker compose up -d --build
docker compose exec -e APP_DATABASE_URL=postgresql+psycopg://rag_agent@postgres:5432/rag_agent api alembic upgrade head
```

See the [deployment guide](docs/deployment.md) for configuration and database roles. The default deterministic providers run offline.

**Run local development checks**

```bash
make dev
make lint typecheck
make test-unit
make eval-ci
```

**Run the frontend**

```bash
cd frontend
npm ci
npm run dev
```

**Run the developer agent**

```bash
pip install -e '.[dev]'
rag-agent dev-team --repo . --task "Trace how request authentication is enforced"
```

## Engineering highlights

For technical reviewers:

- **Hybrid retrieval**: weighted rank fusion and lexical reranking improve document selection. [Retrieval](src/rag_agent/retrieval.py), [reranker](src/rag_agent/rerank.py)
- **Safe refusals**: a pre-generation evidence gate and explicit model-decline handling. [Evidence](src/rag_agent/evidence.py), [ADR 12](docs/adr/0012-model-can-decline.md), [ADR 13](docs/adr/0013-every-model-can-decline.md)
- **Tenant isolation**: workspace-scoped queries and PostgreSQL row-level security on tenant content tables. [Migration](alembic/versions/0002_row_level_security.py), [tests](tests/test_row_level_security.py)
- **Structured extraction**: strict schema validation, verbatim source quotes and one corrective retry. [Source](src/rag_agent/extraction.py)
- **Audit and cost controls**: hash-chained audit events, optional HMAC, shared rate limits and capped demo model calls. [Audit](src/rag_agent/audit.py), [demo](src/rag_agent/demo.py)
- **Developer-agent harness**: read-only planner and reviewer, opt-in coder writes, restricted paths and command allowlist. [Team](src/rag_agent/agent/team.py), [policy](src/rag_agent/agent/policy.py)
- **Automated evaluation**: offline retrieval, adversarial and refusal tests, plus latency benchmarks. [Eval runner](scripts/run_evals.py)

## Project structure

```
src/rag_agent/  API, retrieval, guardrails and developer agent
frontend/       React and TypeScript web demo
alembic/        Database migrations
data/           Sample documents and evaluation datasets
scripts/        Evaluation and operations tools
tests/          Unit and integration tests
monitoring/     Prometheus, Grafana and tracing
infra/          Terraform and AWS configurations
k8s/            Kubernetes reference manifests
docs/           Architecture and deployment documentation
```

## What I'd build next

- Improve semantic evidence checks and claim-level citation validation
- Repeat the real-model evaluation with larger models, several runs and hosted latency and cost
- Move document ingestion into background workers
- Add per-workspace token budgets and SSO
- Anchor audit chains in append-only storage and validate infrastructure in a live environment

## Documentation

- [Architecture](docs/architecture.md)
- [Developer agent](docs/developer-agent.md)
- [Observability](docs/observability.md)
- [Deployment](docs/deployment.md)
- [Vercel deployment](docs/vercel-deployment.md)
- [Limitations](docs/limitations.md)
- [Architecture decisions](docs/adr/)
- [Security policy](SECURITY.md)
- [MIT license](LICENSE)

---

*This is an engineering reference with a public synthetic-data demo. Citation validation does not prove every claim, and the developer-agent policy is not an OS sandbox.*
