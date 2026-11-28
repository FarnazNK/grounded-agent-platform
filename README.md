# Grounded Agent Platform — RAG API, LLM Evaluation & Policy-Controlled Coding Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![CI](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/ci.yml)
[![Security](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/security.yml/badge.svg)](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/security.yml)
[![Frontend build](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/frontend.yml/badge.svg)](https://github.com/FarnazNK/grounded-agent-platform/actions/workflows/frontend.yml)

An open-source Python/FastAPI reference project for building grounded AI agents: multi-tenant retrieval-augmented generation (RAG), PostgreSQL/pgvector hybrid search, citation validation, and policy-controlled coding tools. Explore how to evaluate retrieval quality, reduce unsupported answers, and enforce tool permissions in application code rather than prompts alone.

**Useful for:** developers learning RAG architecture, LLM evaluation, agent security, or building a workspace-scoped AI assistant.

[Web demo](https://grounded-agent-web.vercel.app) · [API docs](https://grounded-agent-api.vercel.app/docs)

![Web demo answering a question with a cited source and the pipeline trace](docs/images/web-demo.png)

## Technology stack

| Area | Technologies |
| --- | --- |
| Backend | Python 3.11+, FastAPI, Pydantic, SQLAlchemy, Alembic |
| Retrieval & storage | PostgreSQL, pgvector, full-text search, weighted reciprocal-rank fusion, second-stage reranking (lexical by default, LLM optional) |
| Models | Deterministic test providers; optional OpenAI and Anthropic adapters |
| Developer agent | Repository context selection, planner/coder/reviewer workflow, tool policy, verification |
| Web demo | React, TypeScript, Vite (browser-only) |
| Testing & operations | pytest, Ruff, mypy, GitHub Actions, Docker, Prometheus; optional Redis/Valkey, Grafana and Langfuse |
| Security tooling | CodeQL (Python and TypeScript), Bandit, pip-audit, Dependabot |

## What runs where

| Component | Where it runs | What it demonstrates |
| --- | --- | --- |
| RAG API | Hosted on Vercel; also runnable locally | Authenticated, workspace-scoped retrieval and generation backed by PostgreSQL/pgvector |
| Web demo | Hosted static React site; runs in the visitor's browser | Interactive deterministic retrieval simulation, citations, guardrails and local-file questions; **no backend API calls** |
| Developer agent | Local operator-controlled CLI | Policy-controlled repository tools and planner/coder/reviewer workflow; no hosted filesystem execution |
| AWS AgentCore, gRPC, Kubernetes and monitoring examples | Optional reference/local setups | Architectural and infrastructure demos; not all are part of the hosted service |

See [optional demos](docs/optional-demos.md) and [deployment notes](docs/deployment.md) for boundaries and setup details.

## Quickstart

```bash
docker compose up -d --build
docker compose exec api alembic upgrade head
```

To run the local developer agent:

```bash
pip install -e '.[dev]'
rag-agent dev-team --repo . --task "Trace how request authentication is enforced"
```

Both run offline with deterministic providers. To use Anthropic or OpenAI, set the `APP_LLM_*` variables in [`.env.example`](.env.example). Docker Compose also starts Valkey, so rate limits and the retrieval cache are shared across API replicas; without `APP_REDIS_URL` they stay in-process. All local ports are bound to `127.0.0.1`.

## Architecture

```mermaid
flowchart LR
    subgraph RAG["RAG API · hosted"]
        C["Client"] --> A["FastAPI<br/>JWT + workspace auth"]
        A --> GI["Input guardrails"]
        GI --> R["Dense (pgvector) +<br/>full-text retrieval"]
        R --> F["Weighted RRF"]
        F --> RR["Reranker<br/>lexical / LLM"]
        RR --> GC["Context guardrails"]
        GC --> L["LLM<br/>Anthropic / OpenAI / offline"]
        L --> GO["Citation + output<br/>validation"]
    end
    subgraph Agent["Coding agent (local)"]
        plan[Planner] --> coder[Coder] --> rev[Reviewer]
        rev -- changes --> coder
        plan & coder & rev --> policy[Tool policy] --> repo[(Repo)]
    end
```

## Example grounded answer

From the [sample PTO policy](data/sample_corpus_extended/pto_policy.md), an **illustrative** question-and-answer pair (not a captured live API response):

> **Question:** How many PTO days do new hires get per year?
>
> **Answer:** New hires accrue 15 PTO days annually for their first two years. [source: pto_policy.md]

This is the expected citation format. Try the [web demo](https://grounded-agent-web.vercel.app) for interactive examples.

## Structured extraction

`POST /v1/documents/{id}/extract` turns a policy document into typed fields with the LLM, and code decides whether they're saved:

1. **Parse:** the reply must be a single JSON object.
2. **Schema:** Pydantic checks types, enums (`days`, `weeks`, `percent`, `usd`, ...), ranges and list sizes, and rejects unknown fields.
3. **Grounding:** every field carries a quote that must appear verbatim in the document; each value must appear in its own quote, and each number exactly as written there.

If a check fails, the model gets one retry with the exact errors. If it fails again the API returns `422 extraction_rejected` with the errors, and nothing is saved. Valid results are stored on the document with the provider, attempt count and timestamp. The endpoint requires the editor role in the document's workspace.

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

With a model configured, the configured chat model does the extraction. In deterministic mode a rule-based extractor produces the JSON, and it goes through the same validator. → [`extraction.py`](src/rag_agent/extraction.py), [tests](tests/test_extraction.py)

## Security and verification

- **Tenant boundaries:** JWT authentication, workspace-role checks and workspace-scoped retrieval.
- **Agent permissions:** read-only planner/reviewer roles, explicit write opt-in and constrained repository tools; **not an OS-level sandbox**.
- **Safe configuration:** staging and production refuse to start with a short, low-entropy or example JWT secret, or with admin bootstrap enabled.
- **Tokens:** the algorithm is pinned (`alg: none` is rejected), and expiry, subject, issuer and audience are all required.
- **Abuse protection:** per-IP login limits and per-user query and upload limits, shared across replicas through optional Redis/Valkey. If Redis is down they fall back to per-replica limits rather than none. `X-Forwarded-For` is ignored unless you declare trusted proxies, so it can't be spoofed to dodge limits.
- **Audit trail:** structured events for logins, document changes, every query (with the source documents it disclosed) and every rejected request. Query text and emails are fingerprinted, never logged.
- **Responses:** strict security headers, `Cache-Control: no-store` on tenant data, HSTS in production, and request IDs accepted only if log-safe.

Full list of controls: [SECURITY.md](SECURITY.md#security-controls-in-the-api).
- **Output checks:** PII redaction and citation validation; citations do not prove claim-level factual support. Extracted fields are schema-validated and quote-checked before they're saved.
- **CI:** unit and PostgreSQL integration tests, lint/type checks, retrieval and adversarial evaluations, latency benchmark, CodeQL and Bandit static analysis, dependency scanning and Docker build. Workflow tokens are read-only.

## Results

| Measure (deterministic providers) | Result |
| --- | --- |
| Retrieval, 18 answerable questions over 60 documents | recall@4 **1.0**, MRR **0.97** (0.94 / 0.72 before reranking) |
| Refusals on unsupported questions, `hr_full` | **3 of 5** (was 1 of 5) |
| Refusals on a held-out set written before tuning | **6 of 9** (was 0 of 9) |
| Answerable questions wrongly refused | **0 of 26** |
| Query latency, in-process | p95 **5.9 ms** |
| Structured extraction, 63 sample documents (rule-based extractor) | **63 of 63** valid on the first attempt |
| Malformed or ungrounded extraction outputs (bad JSON, wrong types, unknown fields, invented quotes, wrong numbers) | **11 of 11** rejected |

CI runs the retrieval, groundedness, refusal, agent-context and latency gates on every pull request, including both larger HR sets (`make eval-hr`). The branch is not protected, so a failing run flags a change rather than blocking the merge.

### Reranking, measured before and after

Per-case results showed the right document was usually *retrieved* but often ranked 2nd or 3rd, so the answer cited the wrong source. A second-stage **lexical reranker** (on by default, deterministic and free) reorders the fused candidates; an **LLM reranker** is optional (`APP_RERANKER=llm`).

| Answerable questions (offline) | No reranker | Lexical reranker |
| --- | ---: | ---: |
| Held-out set (40 questions, not used for tuning): citation correctness | 0.60 | **0.86** |
| Held-out set: MRR | 0.74 | **0.91** |
| Tuning set (18 questions): citation correctness | 0.56 | **0.94** |
| Added p95 latency, in-process | | under 1 ms |

The held-out number is the honest one. These runs use deterministic answers, so they measure ranking and citations, not answer quality. For answer quality, [`scripts/run_model_eval.py`](scripts/run_model_eval.py) runs a real model, compares rerankers and grades each answer with an **LLM judge**, reporting tokens and cost; it also runs as the manual **model-eval** workflow in the Actions tab once an `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` secret is set ([ADR 0010](docs/adr/0010-lexical-reranking-default.md)).

```bash
APP_LLM_PROVIDER=anthropic APP_LLM_MODEL=<model> \
APP_JUDGE_PROVIDER=anthropic APP_JUDGE_MODEL=<judge-model> \
  python scripts/run_model_eval.py --rerankers none lexical llm --judge
```

## Design decisions

- **Hybrid retrieval:** vectors catch paraphrases, full-text catches exact terms ([ADR 0001](docs/adr/0001-hybrid-retrieval.md)).
- **One Postgres for data, vectors and search:** one system to run and secure ([ADR 0002](docs/adr/0002-pgvector.md)).
- **Policy in code, not prompts:** the reviewer agent can't write files even if its prompt is injected.
- **Outputs are validated:** an answer must cite the documents it was given.
- **Shared state that degrades safely:** Redis/Valkey is optional, Redis key names never contain user IDs or query text, and cache correctness doesn't depend on invalidation, because every cache key includes the workspace index version ([ADR 0009](docs/adr/0009-shared-state-and-audit.md)).
- **Validate before saving:** extracted fields must match a strict schema and quote the document, so a model can't save a value the document doesn't state.
- **Rerank before answering:** a cheap deterministic reranker fixes most wrong-source citations; the LLM reranker is opt-in because it adds a paid call to every query ([ADR 0010](docs/adr/0010-lexical-reranking-default.md)).
- **Refuse on missing evidence:** if the retrieved text doesn't cover the question's key terms, the API declines before calling the model, reducing unsupported responses and avoiding that model call.

## Limitations

- Questions near the corpus's topics but not covered by it (a sabbatical policy, military leave, the CEO's name) still get answered from the closest document. The evidence gate is lexical; catching these needs semantic embeddings or a model that reports missing context.
- Prompt-injection screening is pattern-based. It catches direct requests for the system prompt, but not injections phrased in novel ways or hidden in documents.
- CI evals use deterministic answers, so they gate retrieval, ranking, citations and refusals, not answer quality. Answer quality comes from the real-model eval with an LLM judge, which costs API credit and runs on demand.
- The agent's tool policy is not an OS sandbox.
- Sign-in is email and password with HS256 tokens; single sign-on (OIDC/SAML) and token revocation are not built yet. Audit events go to logs, not a tamper-evident store.
- Extraction has one schema (`policy_facts`). The rule-based extractor finds numbers with explicit units and may miss limits phrased differently; a configured model covers those, and its output is held to the same checks.

## Working on this repo with Claude Code

The repository ships its own coding-agent setup, so an agent follows the same rules a reviewer would:

| Piece | What it does |
| --- | --- |
| [`CLAUDE.md`](CLAUDE.md) | Commands, architecture map and the seven security and tenancy rules every change must follow |
| [Hooks](.claude/settings.json) | Before an edit: block writes to `.env` files, private keys and already-applied migrations. After an edit: run `ruff format` and `ruff check --fix` on the file and hand any remaining errors back to the agent |
| [`security-reviewer`](.claude/agents/security-reviewer.md) subagent | Read-only review of a diff against the rules: tenant scoping, audit events, rate limits, untrusted model output, fail-closed config |
| [`eval-analyst`](.claude/agents/eval-analyst.md) subagent | Runs every eval gate on the branch and the default branch, and explains which metrics moved and which cases changed |
| [`add-api-endpoint`](.claude/skills/add-api-endpoint/SKILL.md) skill | The checklist for a new endpoint: authorization, rate limit, audit event, error mapping and the five tests it needs |
| [`add-eval-case`](.claude/skills/add-eval-case/SKILL.md) skill | How to add an eval question without contaminating the held-out sets |

The setup is tested like the rest of the code ([`tests/test_claude_setup.py`](tests/test_claude_setup.py)): the hooks block and allow the right files and fail open on bad input, and every subagent is read-only.

## Docs

[Architecture](docs/architecture.md) · [Developer agent](docs/developer-agent.md) · [Observability](docs/observability.md) · [Deployment](docs/deployment.md) · [Limitations](docs/limitations.md) · [Optional demos](docs/optional-demos.md)

## Contributing

Issues, reproducible bug reports and focused pull requests are welcome. If this project is useful to you, consider starring it so you can find it again.

## License

[MIT](LICENSE) — reuse and adapt the code under the terms of the license.
