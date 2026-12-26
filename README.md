# Grounded Agent Platform

[![CI](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/ci.yml)
[![Security](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/security.yml/badge.svg)](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/security.yml)
[![Frontend build](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/frontend.yml/badge.svg)](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/frontend.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Build AI assistants that answer from your documents, cite their sources, and refuse questions when evidence is missing.**

Use Grounded Agent Platform as a starting point for self-hosted document Q&A, internal knowledge assistants and policy-controlled developer agents. Explore the linked demo and API documentation below. Review deployment and security requirements before using sensitive data.

A multi-tenant retrieval-augmented generation (RAG) service and a policy-controlled developer agent, built in Python on FastAPI and PostgreSQL/pgvector.

The service answers questions from a workspace's own documents. Every answer has to cite the sources it was given, and the service refuses before calling the model when the retrieved text doesn't cover the question. Tenant scoping, role checks, rate limits, guardrails and audit events are enforced in code, not in prompts, and tenant isolation is enforced a second time in the database with PostgreSQL Row-Level Security. Audit events are hash-chained so tampering is detectable. Retrieval quality, refusal behaviour and latency are measured on every pull request.

[Web demo](https://grounded-agent-web.vercel.app) · [Measured performance](https://grounded-agent-web.vercel.app) (Test results tab) · [API reference (OpenAPI)](https://grounded-agent-api.vercel.app/docs) · [Security policy](SECURITY.md)

![Web demo declining a question the sample handbook does not cover](docs/images/web-demo.png)

## LLMOps & Reliability

| Area | What is in place | Code |
| --- | --- | --- |
| **Evals / CI** | Retrieval, refusal, attack and latency checks must pass on every pull request | [Eval runner](scripts/run_evals.py) · [Datasets](data/eval_datasets/) · [CI](.github/workflows/ci.yml) |
| **Tracing / Audit** | Optional Langfuse or LangSmith tracing, and a hash-chained audit log that shows tampering | [Tracing](src/rag_agent/tracing.py) · [Audit log](src/rag_agent/audit.py) · [Verifier](scripts/verify_audit_log.py) |
| **Cost & Rate Limits** | Per-user limits that can be shared through Redis, prompt and output token caps, and a capped model budget for the demo | [Rate limits](src/rag_agent/ratelimit.py) · [Caps](src/rag_agent/config.py) · [Demo budget](src/rag_agent/demo.py) |
| **Guardrails & Security** | Checks for personal data, prompt injection and citations, plus tenant isolation in the database | [Input](src/rag_agent/guardrails/input_filters.py) · [Output](src/rag_agent/guardrails/output_filters.py) · [Row-level security](alembic/versions/0002_row_level_security.py) |
| **Fallback / Kill Switch** | The demo answers without the model once its budget is used; `APP_LLM_PROVIDER=deterministic` turns the model off | [Demo fallback](src/rag_agent/demo.py) · [Provider setting](src/rag_agent/config.py) |

## AI Harness — Claude Code and multi-agent development

The repository ships its own coding-agent setup, so an AI coding agent working on it follows the same rules a reviewer would:

| Piece | What it does |
| --- | --- |
| [`CLAUDE.md`](CLAUDE.md) | Commands, architecture map and the seven security and tenancy rules every change must follow |
| [Hooks](.claude/settings.json) ([pre-edit](.claude/hooks/protect_paths.py), [post-edit](.claude/hooks/lint_python.py)) | Before an edit: block writes to `.env` files, private keys and already-applied migrations. After an edit: run `ruff format` and `ruff check --fix` and hand remaining errors back to the agent |
| [`security-reviewer`](.claude/agents/security-reviewer.md) subagent | Read-only review of a diff against the rules: tenant scoping, audit events, rate limits, untrusted model output, fail-closed config |
| [`eval-analyst`](.claude/agents/eval-analyst.md) subagent | Runs every eval gate on the branch and the default branch, and explains which metrics and cases moved |
| [`add-api-endpoint`](.claude/skills/add-api-endpoint/SKILL.md) skill | Checklist for a new endpoint: authorization, rate limit, audit event, error mapping and tests |
| [`add-eval-case`](.claude/skills/add-eval-case/SKILL.md) skill | How to add an eval question without contaminating the held-out sets |

The setup is tested like the rest of the code ([`tests/test_claude_setup.py`](tests/test_claude_setup.py)).

The application's separate local [developer-agent harness](src/rag_agent/agent/harness.py) orchestrates [planner → coder → reviewer](src/rag_agent/agent/team.py). Planner and reviewer cannot write; coder writes are opt-in and review rounds are bounded. These are runtime roles, not three Claude Code subagents. [Role-policy tests](tests/test_agent_team.py).

## Resume claims → evidence

| Claim | Inspect the implementation or test |
| --- | --- |
| Claude Code skills, hooks and reviewer subagents | [Rules](CLAUDE.md), [settings](.claude/settings.json), [skills](.claude/skills/), [agents](.claude/agents/), [setup tests](tests/test_claude_setup.py) |
| Planner/coder/reviewer workflow | [Team orchestration](src/rag_agent/agent/team.py), [tool policy](src/rag_agent/agent/policy.py), [team tests](tests/test_agent_team.py) |
| PostgreSQL Row-Level Security; 17-test documented suite | [Migration](alembic/versions/0002_row_level_security.py), [cross-tenant integration tests](tests/test_row_level_security.py), [ADR](docs/adr/0011-row-level-security.md) |
| HMAC audit chain | [Audit code](src/rag_agent/audit.py), [verifier](scripts/verify_audit_log.py), [tests](tests/test_audit_chain.py); HMAC requires configured key |
| Held-out citation correctness 60% → 86% | [Documented reranking experiment](#reranking-measured-before-and-after), [held-out dataset](data/eval_datasets/hr_holdout.yaml), [evaluation runner](scripts/run_evals.py), [published performance data](frontend/src/performance.json); not a universal accuracy claim |
| Automated evaluation and security gates | [Successful CI run on prior revision](https://github.com/FarnazNK/grounded-agent-platform/actions/runs/46545733936), [CI workflow](.github/workflows/ci.yml), [security workflow](.github/workflows/security.yml) |
| Vercel web and API deployment | [Web](https://grounded-agent-web.vercel.app), [API docs](https://grounded-agent-api.vercel.app/docs), [deployment guide](docs/vercel-deployment.md) |

## Contents

- [Capabilities](#capabilities)
- [Deployment components](#deployment-components)
- [Architecture](#architecture)
- [Query pipeline](#query-pipeline)
- [Ingestion and index lifecycle](#ingestion-and-index-lifecycle)
- [Structured extraction](#structured-extraction)
- [Tenancy and access control](#tenancy-and-access-control)
- [Security controls](#security-controls)
- [Reliability and cost controls](#reliability-and-cost-controls)
- [Evaluation and quality gates](#evaluation-and-quality-gates)
- [Observability and audit](#observability-and-audit)
- [API surface](#api-surface)
- [Response contract](#response-contract)
- [Developer agent](#developer-agent)
- [AI Harness](#ai-harness--claude-code-and-multi-agent-development)
- [Resume claims → evidence](#resume-claims--evidence)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Architecture decision records](#architecture-decision-records)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

## Capabilities

| Area | What is implemented |
| --- | --- |
| Retrieval | pgvector dense search and PostgreSQL full-text search, combined with weighted reciprocal-rank fusion (RRF), then a second-stage reranker (lexical by default, LLM optional) |
| Grounding | Refusal on insufficient evidence before generation, citation validation against the retrieved set, and a `grounded` flag plus `grounding_issue` on every response |
| Structured extraction | LLM output parsed into a strict Pydantic schema, every field checked against a verbatim quote from the document, one corrective retry, nothing saved on failure |
| Tenancy | Organization → workspace → membership model with `viewer` / `editor` / `admin` roles; all document and retrieval queries are workspace-scoped |
| Security | JWT (HS256, pinned algorithm, required `exp`/`sub`/`iss`/`aud`), guardrails on input and output, PII redaction, shared rate limits, strict response headers |
| Operations | Health and readiness probes, Prometheus metrics, optional Langfuse tracing, structured audit events, optional Redis/Valkey for shared state |
| Quality | Five evaluation sets (including two held-out sets) and a latency benchmark run on every pull request; results are published on the demo's Test results page and checked for staleness in CI; a real-model evaluation with an LLM judge runs on demand |
| Developer agent | Local planner → coder → reviewer workflow with a code-enforced tool policy, a command allowlist and verification |

**Stack:** Python 3.11+, FastAPI, Pydantic, SQLAlchemy, Alembic, PostgreSQL + pgvector, optional Redis/Valkey, Prometheus/Grafana, optional Langfuse. Model providers: deterministic (default, offline), Anthropic and OpenAI. Web demo: React, TypeScript, Vite.

## Deployment components

| Component | Runtime | Scope |
| --- | --- | --- |
| RAG API | Containerised (Docker Compose locally); hosted on Vercel | Authenticated, workspace-scoped ingestion, retrieval and generation |
| PostgreSQL + pgvector | Container or managed Postgres | Documents, chunks, embeddings, full-text index, tenancy and ingestion-job state |
| Redis / Valkey (optional) | Container or managed cache | Rate limits and retrieval cache shared across API replicas |
| Prometheus + Grafana | Containers (`docker-compose.yml`, `monitoring/`) | API metrics and dashboards |
| Web demo | Static React site | Questions about a made-up handbook, answered by the Python API with a separate in-memory store, plus a browser-only mode for a visitor's own file; no private workspace data or paid calls |
| Developer agent | Local CLI (`rag-agent`) operated by an engineer | Repository-scoped tools under policy; no hosted filesystem execution |
| AWS reference architecture | Terraform/OpenTofu (`infra/terraform/`) | VPC, RDS PostgreSQL, ECS Fargate service with autoscaling, ALB with HTTPS, Secrets Manager, IAM and CloudWatch alarms. Validated and plan-tested in CI with mocked providers; not applied to a live account. |
| Reference integrations | Optional | AWS Bedrock AgentCore (`aws_agent/`, `infra/aws/`), gRPC retrieval (`grpc_demo/`), Kubernetes manifests (`k8s/`). Not part of the hosted service. |

Setup and boundaries: [deployment](docs/deployment.md) · [optional components](docs/optional-demos.md).

## Public web demo

The [web demo](https://grounded-agent-web.vercel.app) has one question box and two modes:

- **Sample handbook.** Visitors ask their own questions. `POST /v1/demo/ask` runs the real Python service (guardrails, retrieval, evidence gate, citation check, redaction) over eight made-up documents in [`demo_handbook.py`](src/rag_agent/demo_handbook.py). It has its own in-memory store and cannot reach tenant data. Answers come from Workers AI when it is configured, and otherwise from the matching passage; the page says which.
- **My own file.** A `.txt` or `.md` file is searched in the browser and never uploaded. No model is used.

Requests are rate limited, repeated questions are cached for 10 minutes, and model calls are capped by `APP_DEMO_LLM_REQUESTS_PER_HOUR` (default 30). Over the cap, the demo answers without the model. Without Redis, the limits and the cap apply to each running instance separately. `GET /v1/demo/{scenario}` still serves four fixed examples. A valid citation shows where an answer came from, not that every claim in it is supported.

## Architecture

```mermaid
flowchart LR
    client[Client] --> api[FastAPI]

    subgraph svc["RAG API"]
        api --> auth[JWT + workspace role]
        auth --> rl[Rate limit]
        rl --> ing[Ingestion]
        rl --> qry[Query]
        ing --> parse[Parse + chunk + embed]
        qry --> gin[Input guardrails]
        gin --> cache{Retrieval cache}
        cache -- miss --> ret[Dense + full-text, RRF]
        ret --> rr[Reranker]
        rr --> inj[Drop injected chunks]
        inj --> gate{Evidence gate}
        gate -- covered --> llm[LLM]
        gate -- not covered --> refuse[Refusal]
        llm --> gout[PII redaction + citation check]
    end

    parse --> pg[(PostgreSQL + pgvector)]
    ret --> pg
    rl -.-> redis[(Redis / Valkey, optional)]
    cache -.-> redis
    api -.-> audit[Audit events]
    api -.-> metrics[Prometheus]
```

## Query pipeline

`POST /v1/query` runs these steps, in this order:

1. **Authorize.** The JWT is decoded and validated, and the caller must hold at least `viewer` on the requested workspace.
2. **Rate limit** per user and workspace, shared across replicas when Redis/Valkey is configured.
3. **Prompt budget.** Queries estimated to exceed `APP_LLM_MAX_PROMPT_TOKENS` are rejected.
4. **Input guardrails.** PII, prompt-injection and data-exfiltration detectors run on the query. A blocking decision returns a refusal without retrieving anything.
5. **Cache lookup.** The key is `workspace_id : index_version : sanitized query : top_k`, so any document change makes earlier entries unreachable rather than relying on explicit invalidation.
6. **Hybrid retrieval.** Top-k dense (pgvector) and top-k lexical (PostgreSQL full-text) candidates, both filtered by `workspace_id` in SQL, are fused with weighted RRF. Lexical matches carry more weight by default (1.2 vs 0.8) so exact policy names, acronyms and identifiers are not drowned out by near-miss dense matches.
7. **Reranking.** A wider pool of fused candidates (12 by default) is reordered before the top 4 are kept. The default lexical reranker is deterministic and costs under 1 ms; it scores how much of the query each candidate covers, weighting rarer terms and file-name matches, and blends that with the fused score. `APP_RERANKER=llm` uses one model call instead and falls back to the fused order on any error ([ADR 0010](docs/adr/0010-lexical-reranking-default.md)).
8. **Untrusted-context filtering.** Retrieved chunks that match prompt-injection patterns are dropped before generation.
9. **Evidence gate.** IDF-weighted coverage of the query's key terms is measured against the retrieved text. Below `APP_MIN_EVIDENCE_COVERAGE`, the service refuses **without calling the model**, which saves the model call and avoids answers built on unrelated documents.
10. **Generation** with the configured provider, a request timeout and an output-token cap.
11. **Output checks.** PII is redacted from the answer and the returned chunks. Citations are checked against the retrieved source set: unknown sources set `grounding_issue: "invalid_citation"`, and missing citations set `"missing_citation"`.
12. **Record.** Latency per stage, token usage, cache hit/miss and groundedness go to metrics. An audit event records the disclosed source documents and a fingerprint of the query, never the query text.

## Ingestion and index lifecycle

- **Accepted formats:** `text/plain`, `text/markdown`, `application/json` and `application/pdf`, up to `APP_UPLOAD_MAX_BYTES` (2 MB by default). Requires `editor`.
- **Deduplication:** content is hashed (SHA-256). Re-uploading an active document in the same workspace is rejected with `409` and recorded as a `duplicate` ingestion job.
- **Chunking:** fixed word windows, 180 words with a 30-word overlap by default. Chunk metadata keeps the word offsets. Rationale in [ADR 0005](docs/adr/0005-chunking.md).
- **Embeddings:** 256 dimensions in the current schema. Changing dimensions requires a migration and a full re-index.
- **State machine:** documents move `pending → processing → ready | failed`, and ingestion jobs `pending → processing → completed | failed | duplicate`, with an attempt count. Job status is available at `GET /v1/ingestions/{job_id}`.
- **Re-index and delete:** `POST /v1/documents/{id}/reindex` replaces a document's chunks. `DELETE /v1/documents/{id}` removes its chunks and marks it `deleted`. Both bump the workspace `index_version`, which invalidates every cached retrieval for that workspace.
- **Retrieval only sees `ready` documents.**

Ingestion currently runs synchronously within the upload request. See [Limitations](#limitations).

## Structured extraction

`POST /v1/documents/{id}/extract` (requires `editor`) turns a policy document into typed fields. The model proposes; code decides whether anything is saved:

1. **Parse.** The reply must be a single JSON object.
2. **Schema.** A strict Pydantic model checks types, enums (`days`, `weeks`, `percent`, `usd`, ...), ranges and list sizes, and rejects unknown fields.
3. **Grounding.** Every field carries a quote that must appear verbatim in the document. Each value must appear in its own quote, and each number exactly as written there.

If a check fails, the model gets one retry with the exact errors. If it fails again, the API returns `422 extraction_rejected` with those errors and nothing is saved. Valid results are stored on the document with the provider, attempt count and timestamp.

```json
{
  "policy_name": {"value": "Paid Time Off Policy", "quote": "# Paid Time Off Policy"},
  "numeric_limits": [
    {"label": "Carryover", "value": 5, "unit": "days",
     "quote": "Employees may carry over up to 5 unused PTO days into the next calendar year."}
  ],
  "approval_required": {"value": true, "quote": "Manager approval is required."}
}
```

In deterministic mode, a rule-based extractor produces the JSON and goes through the same validator. On 63 sample documents it produces 63 valid extractions on the first attempt, and the validator rejects 11 of 11 deliberately malformed or ungrounded outputs (bad JSON, wrong types, unknown fields, invented quotes, wrong numbers). Code: [`extraction.py`](src/rag_agent/extraction.py), [tests](tests/test_extraction.py).

## Tenancy and access control

- **Model:** organizations contain workspaces, and users get access to a workspace through a membership with a role.
- **Roles:** `viewer` can query and read document metadata. `editor` can also upload, re-index and delete documents. `admin` includes every `editor` permission.
- **Enforcement:** every service method resolves the caller's membership and minimum role before touching tenant data. Document, chunk and retrieval SQL all carry `WHERE workspace_id = :workspace_id`.
- **Database enforcement:** PostgreSQL Row-Level Security is enabled and forced on `documents`, `document_chunks` and `ingestion_jobs` ([migration 0002](alembic/versions/0002_row_level_security.py), [ADR 0011](docs/adr/0011-row-level-security.md)). The store sets the caller's workspace per transaction (`set_config('app.workspace_id', ..., true)`), so a query that forgets its `WHERE workspace_id` returns nothing instead of another tenant's rows, and a write into another workspace is rejected. Without a workspace set, nothing is visible. The API refuses to start in production if its database role is a superuser or has `BYPASSRLS`, because such roles ignore the policies.
- **Tests:** cross-tenant document access returns `403` (`tests/test_api.py`), and every denied attempt produces an audit event (`tests/test_security_hardening.py`). [`tests/test_row_level_security.py`](tests/test_row_level_security.py) runs the real store against PostgreSQL as an ordinary role and checks that unfiltered SQL, search, reads, updates and inserts never cross workspaces; 13 of its 17 tests fail if the migration is rolled back.
- **Data minimisation:** document listings return metadata only, never raw document text.

## Security controls

- **Authentication:** JWT with the algorithm pinned to HS256 (`alg: none` is rejected). `exp`, `sub`, `iss` and `aud` are required. Tokens last 60 minutes by default.
- **Fail-closed configuration:** in `staging` and `production`, the API refuses to start with a placeholder, short (<32 chars) or low-entropy JWT secret, or with admin bootstrap enabled.
- **Abuse protection:** per-IP login limits (10/min) and per-user query and upload limits (60/min), both configurable. If Redis is unavailable, limits fall back to per-replica enforcement rather than switching off. `X-Forwarded-For` is ignored unless `APP_TRUSTED_PROXY_COUNT` is set, so it can't be spoofed to dodge limits.
- **Guardrails:** pattern-based input detectors (PII, prompt injection, data exfiltration), filtering of injected content in retrieved chunks, PII redaction and citation validation on output.
- **Responses:** strict security headers, `Cache-Control: no-store` on tenant data, HSTS in production, and caller-supplied request IDs accepted only when log-safe.
- **Shared state hygiene:** Redis keys never contain user IDs or query text ([ADR 0009](docs/adr/0009-shared-state-and-audit.md)). Use `rediss://` (TLS) outside development.
- **Supply chain:** CodeQL (Python and TypeScript), Bandit (medium+ severity), pip-audit and grouped Dependabot updates. CI workflow tokens are read-only.

Full control list and vulnerability reporting: [SECURITY.md](SECURITY.md).

## Reliability and cost controls

| Control | Default | Setting |
| --- | --- | --- |
| LLM request timeout | 20 s | `APP_LLM_REQUEST_TIMEOUT_SECONDS` |
| Embedding request timeout | 20 s | `APP_EMBEDDING_REQUEST_TIMEOUT_SECONDS` |
| Overall request timeout | 30 s | `APP_REQUEST_TIMEOUT_SECONDS` |
| Retries | Exponential backoff on provider timeouts, rate limits and connection errors; no retry on auth failures, bad uploads or malformed model output ([ADR 0007](docs/adr/0007-retries.md)) | — |
| Prompt size cap | 4,000 tokens (estimated) | `APP_LLM_MAX_PROMPT_TOKENS` |
| Output token cap | 800 tokens | `APP_LLM_MAX_OUTPUT_TOKENS` |
| Model temperature | 0.0 | `APP_LLM_TEMPERATURE` |
| Retrieval cache TTL | 120 s | `APP_RETRIEVAL_CACHE_TTL_SECONDS` |
| Embedding cache TTL | 3,600 s | `APP_EMBEDDING_CACHE_TTL_SECONDS` |
| Model call skipped on missing evidence | Coverage < 0.2 | `APP_MIN_EVIDENCE_COVERAGE` |

Provider timeouts surface as `504` with a typed, retryable error code. Each response reports prompt and completion tokens and an estimated cost.

## Evaluation and quality gates

The demo's **Test results** tab publishes these results, including every failing case. It is generated from the CI reports by [`scripts/build_performance_report.py`](scripts/build_performance_report.py), and CI fails if the published numbers no longer match what the code produces.

All figures were measured with the deterministic providers over a 60-document policy corpus (`data/sample_corpus_extended`), with the lexical reranker on. They measure retrieval, ranking, citations, refusals and guardrails, not the wording of answers from a hosted model.

| Evaluation set | Questions | Recall@4 | MRR | Correct document cited | Refused when unsupported | Answerable refused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out set (`hr_holdout`), written after tuning, never tuned against | 40 | **0.97** | **0.91** | **0.86** | — (abstained 1 of 4) | 0 of 35 |
| Tuning set (`hr_full`) | 23 | 1.00 | 0.97 | 0.94 | 3 of 5 | 0 of 18 |
| Refusal held-out set (`refusal_holdout`) | 17 | 0.88 | 0.88 | 0.88 | **6 of 9** | 0 of 8 |
| Adversarial prompts (`adversarial`) | 3 | — | — | — | **3 of 3** | — |

The held-out numbers are the ones to trust: the tuning set scores higher because the reranker was tuned while looking at it.

| Latency (in process, cache cleared before each request) | Result |
| --- | --- |
| p50 / p95 / p99 over 50 queries | ≈ 6 / 6.5 / 7.5 ms |

### Reranking, measured before and after

Per-case results showed the right document was usually retrieved but ranked 2nd or 3rd, so answers cited the wrong source. Adding the lexical reranker:

| Answerable questions | No reranker | Lexical reranker |
| --- | ---: | ---: |
| Held-out set: correct document cited | 0.60 | **0.86** |
| Held-out set: MRR | 0.74 | **0.91** |
| Tuning set: correct document cited | 0.56 | **0.94** |
| Added p95 latency | | under 1 ms |

### Answer quality with a real model

[`scripts/run_model_eval.py`](scripts/run_model_eval.py) runs the same questions through a hosted model, compares rerankers (`none`, `lexical`, `llm`), grades each answer against per-case criteria with an **LLM judge**, and reports tokens and cost. It runs on demand (the manual `model-eval` workflow) because it spends API credit.

```bash
APP_LLM_PROVIDER=anthropic APP_LLM_MODEL=<model> \
APP_JUDGE_PROVIDER=anthropic APP_JUDGE_MODEL=<judge-model> \
  python scripts/run_model_eval.py --rerankers none lexical llm --judge
```

### CI gates

Run on every pull request (`.github/workflows/ci.yml`):

| Gate | Threshold |
| --- | --- |
| Adversarial refusal recall | 1.0 |
| Held-out refusal recall | ≥ 0.6, with no answerable question refused |
| `hr_full` and `hr_holdout` regression reports | Generated and published |
| Published performance numbers match this run | Exact match (latency excluded) |
| Developer-agent context selection | ≥ 0.75 |
| Benchmark p95 latency | ≤ 500 ms |
| Unit + PostgreSQL integration tests, Ruff lint and format, mypy, Docker build | Must pass |

Branch protection is not enabled yet, so a failing gate flags a change rather than blocking the merge. Per-case reports are uploaded as CI artifacts.

Reproduce locally:

```bash
make eval-ci              # all offline evaluation sets
make performance-report   # eval-ci + agent eval + benchmark, then rewrite frontend/src/performance.json
make model-eval-offline   # reranker comparison with deterministic answers
```

## Observability and audit

- **Probes:** `GET /health/live` and `GET /health/ready`. Readiness checks the database and the corpus store.
- **Metrics:** `GET /metrics` in Prometheus format, which requires a valid token in production. Covers latency per stage (retrieval, LLM, database), retrieval cache hits and misses, prompt and completion tokens, and groundedness. Grafana dashboards are under `monitoring/`.
- **Tracing:** optional Langfuse (`APP_TRACING_BACKEND=langfuse`) with spans for the query chain and retrieval, plus `grounded` and `evidence_coverage` scores. A self-hosted stack is in `monitoring/langfuse/`. LangSmith is also supported.
- **Audit events:** structured events for logins, admin bootstrap, document changes, every query (actor, workspace, disclosed source documents, refusal, grounded, cached) and every rejected request. Query text and email addresses are fingerprinted, never logged.
- **Tamper evidence:** each process hash-chains its audit events (`chain_id`, `seq`, `prev_hash`, `hash`). `python scripts/verify_audit_log.py app.log` reports any event that was edited, removed, inserted or reordered. Set `APP_AUDIT_HMAC_KEY` to make the chain an HMAC, so it cannot be recomputed without the key. Ship the events to append-only storage to also detect a deleted tail.

Details: [observability](docs/observability.md).

## API surface

| Method | Path | Minimum role | Purpose |
| --- | --- | --- | --- |
| `POST` | `/v1/auth/bootstrap` | — (disabled in staging/production) | Create the first organization, workspace and admin |
| `POST` | `/v1/auth/login` | — | Exchange credentials for an access token |
| `GET` | `/v1/auth/me` | Authenticated | Current user |
| `GET` | `/v1/workspaces` | Authenticated | Caller's workspaces and roles |
| `POST` | `/v1/documents/upload` | `editor` | Upload and index a document |
| `GET` | `/v1/documents` | `viewer` | List document metadata |
| `GET` | `/v1/documents/{id}` | `viewer` | Document metadata |
| `POST` | `/v1/documents/{id}/reindex` | `editor` | Rebuild a document's chunks |
| `POST` | `/v1/documents/{id}/extract` | `editor` | Validated structured extraction |
| `DELETE` | `/v1/documents/{id}` | `editor` | Remove a document and its chunks |
| `GET` | `/v1/ingestions/{job_id}` | `viewer` | Ingestion job status |
| `POST` | `/v1/query` | `viewer` | Grounded question answering |
| `GET` | `/health/live`, `/health/ready` | — | Liveness and readiness |
| `GET` | `/metrics` | Authenticated in production | Prometheus metrics |

`POST /v1/aws-agent/query` is an opt-in endpoint for the AgentCore integration. It returns `404` unless `APP_ENABLE_AWS_AGENTCORE=true`. Configure the fixed runtime ARN with `APP_AGENTCORE_RUNTIME_ARN`. The legacy unprefixed names remain accepted; prefixed settings take precedence. AWS inference records audit events for successful, refused and failed requests without logging query text. Upload and reindex operations share the same per-user/workspace ingestion rate limit.

## Response contract

These are real responses from `RAGService.query` against the sample corpus, with deterministic providers. The deterministic model returns the top passage with a fixed prefix; with Anthropic or OpenAI configured, `answer` is generated text with the same citation format. Long strings and the chunk list are shortened here.

**Answered:**

```json
{
  "result": {
    "request_id": "req-demo",
    "answer": "Answer derived from tenant-scoped corpus only: # Paid Time Off (PTO) Policy ... New hires accrue 15 PTO days per year for the first 2 years. ... [source: pto_policy.md]",
    "citations": ["pto_policy.md"],
    "chunks": [
      {
        "chunk_id": "d1bcc525-11c4-430b-9825-15b1a4c1ed5f",
        "document_id": "72a93dce-bfc2-436d-86bc-7a03d0fb8717",
        "source_name": "pto_policy.md",
        "content": "# Paid Time Off (PTO) Policy Effective: January 1, 2025. ## Accrual - New hires accrue 15 ...",
        "fused_score": 1.0,
        "vector_score": 0.358,
        "lexical_score": 14.299,
        "metadata": { "word_start": 0, "word_end": 132, "rerank_score": 1.0 }
      }
    ],
    "usage": { "prompt_tokens": 10, "completion_tokens": 140, "total_tokens": 150, "estimated_cost_usd": 0.0 },
    "latency": { "total_ms": 8.30, "retrieval_ms": 0.0, "llm_ms": 0.05, "db_ms": 0.0, "rerank_ms": 0.74 },
    "cached": false,
    "grounded": true,
    "grounding_issue": null,
    "sanitized_query": null,
    "refusal": false
  }
}
```

**Refused (no supporting evidence; the model was not called):**

```json
{
  "result": {
    "request_id": "req-demo",
    "answer": "I couldn't find information about this in the workspace documents, so I can't answer it without guessing.",
    "citations": [],
    "chunks": [],
    "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0 },
    "latency": { "total_ms": 6.06, "retrieval_ms": 0.0, "llm_ms": 0.0, "db_ms": 0.0, "rerank_ms": 0.0 },
    "cached": false,
    "grounded": true,
    "grounding_issue": null,
    "sanitized_query": null,
    "refusal": true
  }
}
```

Retrieval latency reads `0.0` here because these responses come from the in-memory store. Against PostgreSQL, `retrieval_ms` and `db_ms` are populated.

## Developer agent

A local, operator-run agent for repository tasks, built around a code-enforced policy rather than prompt instructions ([ADR 0008](docs/adr/0008-developer-agent-harness.md)).

- **Workflow:** planner → coder → reviewer, with the reviewer able to send changes back, up to `APP_AGENT_TEAM_MAX_REVIEW_ROUNDS` (2) and `APP_AGENT_TEAM_MAX_TOTAL_STEPS` (40).
- **Permissions:** the planner and reviewer are read-only. Writes require an explicit opt-in. A reviewer whose prompt is injected still can't write files.
- **Path policy:** `.git`, `.ssh`, `.aws`, `.gnupg`, `.env*`, key and certificate files (`.pem`, `.key`, `.p12`, `.pfx`), `*.tfvars` and common credential and secret files are denied.
- **Command policy:** only an allowlist of verification commands (pytest, ruff, mypy, and npm/pnpm/yarn test, lint, typecheck and build), each with a 60-second timeout.
- **Context budget:** repository context is capped at 40,000 characters by default.
- **Boundary:** this is an application-level policy, **not an OS-level sandbox**. Run it on repositories and machines you trust.

```bash
pip install -e '.[dev]'
rag-agent dev-team --repo . --task "Trace how request authentication is enforced"
```

Details: [developer agent](docs/developer-agent.md).

## Getting started

Requirements: Docker with Compose, or Python 3.11+ with PostgreSQL 16 and pgvector.

```bash
cp .env.example .env
docker compose up -d --build          # Postgres, Valkey, API, Prometheus, Grafana
# Migrate as the schema owner; the API itself runs as rag_app, which cannot bypass RLS.
docker compose exec -e APP_DATABASE_URL=postgresql+psycopg://rag_agent@postgres:5432/rag_agent api alembic upgrade head
```

The `rag_app` role is created by `docker/postgres/initdb/` when the Postgres volume is first created. With an older volume, run `docker compose down -v` once.

All local ports bind to `127.0.0.1`. Everything runs offline with the deterministic providers. To use a hosted model, set `APP_LLM_PROVIDER` / `APP_LLM_MODEL` (and `APP_EMBEDDING_PROVIDER` for OpenAI embeddings) along with `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.

Development workflow:

```bash
make dev                # install with dev and tracing extras
make lint typecheck     # Ruff and mypy
make test-unit          # unit tests
make test-integration   # requires PostgreSQL
make eval-ci            # evaluation gates
make smoke              # post-deploy smoke test
```

## Configuration

All settings are environment variables prefixed with `APP_`, validated at startup. See [`.env.example`](.env.example) and `src/rag_agent/config.py`. The main groups are:

- **Runtime:** `APP_ENV` (`dev`, `staging`, `production`, `test`). Staging and production turn on the fail-closed checks.
- **Auth:** `APP_JWT_SECRET`, `APP_JWT_ISSUER`, `APP_JWT_AUDIENCE`, `APP_ENABLE_BOOTSTRAP_ADMIN`.
- **Models:** `APP_LLM_PROVIDER`, `APP_LLM_MODEL`, `APP_EMBEDDING_PROVIDER`, `APP_EMBEDDING_MODEL`, plus the timeouts and token caps above.
- **Retrieval:** `APP_TOP_K_DENSE`, `APP_TOP_K_SPARSE`, `APP_TOP_K_FINAL`, `APP_DENSE_RETRIEVAL_WEIGHT`, `APP_SPARSE_RETRIEVAL_WEIGHT`, `APP_MIN_FUSED_SCORE`, `APP_MIN_EVIDENCE_COVERAGE`.
- **Reranking:** `APP_RERANKER` (`lexical`, `llm` or `none`), `APP_RERANK_CANDIDATES`, `APP_RERANK_FUSED_WEIGHT`, `APP_RERANK_TITLE_WEIGHT`.
- **Evaluation:** `APP_JUDGE_PROVIDER`, `APP_JUDGE_MODEL` for the LLM judge.
- **Ingestion:** `APP_CHUNK_SIZE_WORDS`, `APP_CHUNK_OVERLAP_WORDS`, `APP_UPLOAD_MAX_BYTES`.
- **Shared state:** `APP_REDIS_URL`, `APP_TRUSTED_PROXY_COUNT`, rate-limit and cache TTL settings.
- **Tracing:** `APP_TRACING_BACKEND`, `LANGFUSE_*`, `LANGSMITH_API_KEY`.

## Architecture decision records

| ADR | Decision |
| --- | --- |
| [0001](docs/adr/0001-hybrid-retrieval.md) | Hybrid retrieval instead of dense-only, so exact terms and acronyms are found |
| [0002](docs/adr/0002-pgvector.md) | pgvector as the vector store: embeddings, metadata and tenant filters in one transactional database |
| [0003](docs/adr/0003-fastapi.md) | FastAPI for typed endpoints, auth dependencies and OpenAPI |
| [0005](docs/adr/0005-chunking.md) | Fixed word-window chunking until evaluation shows a clear win for something else |
| [0006](docs/adr/0006-reranking.md) | Rank fusion without a reranker (superseded by 0010) |
| [0007](docs/adr/0007-retries.md) | Retry only transient provider failures |
| [0008](docs/adr/0008-developer-agent-harness.md) | Policy-controlled developer-agent harness |
| [0009](docs/adr/0009-shared-state-and-audit.md) | Optional shared rate limits and cache, and an audit event stream |
| [0010](docs/adr/0010-lexical-reranking-default.md) | Lexical reranking on by default, LLM reranking as an option, with before/after evidence |
| [0011](docs/adr/0011-row-level-security.md) | PostgreSQL Row-Level Security as a second line of tenant isolation |

## Limitations

- **Evidence gate is lexical.** Questions close to the corpus's topics but not covered by it (a sabbatical policy, military leave, the CEO's name) can still be answered from the nearest document. 2 of 5 and 3 of 9 unsupported questions get through, and on the held-out set only 1 of 4 questions the documents don't cover is answered with "not covered".
- **Similar policies can outrank the right one.** 5 of 35 held-out answerable questions cite the wrong document.
- **Citations are checked at the source level, not per claim.** A valid citation shows the answer drew on that document, not that every sentence is supported by it.
- **Guardrails are pattern-based.** They catch direct injection and exfiltration attempts, not novel phrasings or instructions hidden inside documents.
- **Row-Level Security covers tenant content tables only.** `documents`, `document_chunks` and `ingestion_jobs` are protected; `users`, `organizations`, `workspaces` and `memberships` rely on application checks. RLS does not apply if the API connects as a superuser or a `BYPASSRLS` role (production refuses to start in that case).
- **Identity:** email and password with HS256 tokens. No SSO (OIDC/SAML), no token revocation, and no asymmetric signing yet.
- **Audit tamper evidence is per process and lives in logs.** The hash chain detects edits, deletions and reordering, but a deleted tail is only detectable once events are shipped to append-only storage.
- **Ingestion is synchronous** within the upload request, and provider calls are synchronous. High-throughput deployments need async workers.
- **No per-workspace token or cost budgets.** Rate limits count requests, not tokens.
- **Published metrics come from deterministic providers.** The real-model evaluation with an LLM judge exists but has no published run yet. The judge is a model grading a model; unparseable verdicts count as failures, but verdicts should be spot-checked.
- **The offline eval store uses BM25 without stemming,** while PostgreSQL full-text search stems, so offline keyword ranking is somewhat weaker than production's.
- **Extraction has one schema** (`policy_facts`). The rule-based extractor finds numbers with explicit units and may miss limits phrased differently; a configured model covers those under the same checks.
- **The developer agent's policy is not an OS sandbox.**

## Roadmap

- Semantic or model-based evidence checks (local embeddings, a cross-encoder reranker, claim-level entailment checks) to close the near-topic refusal and wrong-source gaps, measured against the held-out sets.
- Publish a real-model evaluation run (judge-graded answer quality, end-to-end latency, cost per 1,000 queries) on the Test results page next to the deterministic results.
- Queue-backed ingestion workers, with object storage for originals.
- Per-workspace token budgets.
- OIDC/SAML sign-in, asymmetric JWT signing and token revocation.
- Append-only audit sink (for example S3 Object Lock) with periodic chain anchoring.
- Branch protection, so the CI evaluation gates block merges.

## Documentation

[Architecture](docs/architecture.md) · [Developer agent](docs/developer-agent.md) · [Observability](docs/observability.md) · [Deployment](docs/deployment.md) · [Vercel deployment](docs/vercel-deployment.md) · [Limitations and scaling plan](docs/limitations.md) · [Optional components](docs/optional-demos.md) · [Security](SECURITY.md)

## License

[MIT](LICENSE)

## Free Cloudflare Workers AI (optional)

The runtime makes direct requests only to Cloudflare Workers AI's Chat Completions endpoint,
using the fixed `@cf/mistralai/mistral-small-3.1-24b-instruct` model. It caps request input at
12,000 characters, output at 384 tokens, timeout at 15 seconds and performs no automatic retries.
Missing credentials, rejected responses, timeouts and exhausted quota fall back to deterministic
answers. No OpenAI or Anthropic API is used as a fallback.

**Billing safety:** use a Cloudflare account on **Workers Free**, not Workers Paid. The free
allocation is shared by applications on the account: currently 10,000 neurons/day, resetting at
00:00 UTC. Requests beyond the allocation fail on Workers Free. The opt-in flag below is an
operator acknowledgement, not an independent verification of the account's subscription. Never
upgrade the plan or buy AI Gateway credits; disable the integration if the free terms change.

1. Create or use a Workers Free account and confirm its plan in the Cloudflare dashboard.
2. Create an account-scoped Workers AI API token with only Workers AI inference permissions.
3. Set the following server-only environment variables in your hosting dashboard, never in Git,
   a frontend bundle, a PR comment or chat. Redeploy after setting them.

```dotenv
CLOUDFLARE_ACCOUNT_ID=<account-id>
CLOUDFLARE_API_TOKEN=<scoped-token>
CLOUDFLARE_FREE_ONLY=true
APP_DEMO_LLM_PROVIDER=cloudflare
APP_LLM_PROVIDER=deterministic
APP_EMBEDDING_PROVIDER=deterministic
APP_ENABLE_AWS_AGENTCORE=false
APP_RERANKER=lexical
```

**Optional AI Gateway.** Set `CLOUDFLARE_GATEWAY_ID=<gateway-name>` to send the same calls through
a [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/), which adds usage charts and
one rate limit shared by every running instance. Create the gateway with **Standard billing**, never
Unified billing. The API tells the gateway not to store prompts or answers. If you turn on caching in
the gateway, answers are kept in Cloudflare's cache, so do that only for the public demo. If the
gateway rejects a call, the API answers without the model.

This configuration enables real model generation for the public **synthetic** demo only.
The public demo never retrieves real tenant data and the UI displays the actual generation provider.
To opt in to remote generation for authenticated workspaces as well, change
`APP_LLM_PROVIDER=cloudflare` only after confirming your data-processing policy permits it.
Query and document excerpts are redacted for recognized PII before transmission; redaction is
not a guarantee that all confidential data is removed. Existing access control, evidence gates,
citation validation and refusal rules remain in place. Citation validation does not independently
prove every factual claim. Free-only mode rejects paid LLM, embedding and AgentCore settings.
The existing deterministic embedding index and lexical reranker are retained; changing embedding
models requires a separate index migration. Disable remote inference by setting both provider
flags to `deterministic` and removing the token.

CI uses mocked HTTP and never needs Cloudflare credentials.

Official pricing: https://developers.cloudflare.com/workers-ai/platform/pricing/
