# Grounded Agent Platform coding agent instructions

Multi-tenant RAG API (FastAPI + PostgreSQL/pgvector) plus a policy-controlled developer agent.
The model proposes; code outside the model decides what it may see, call, claim and save.
Keep it that way: never move a rule from code into a prompt.

## Commands

| Task | Command |
| --- | --- |
| Install with dev tools | `make dev` (or `pip install -e '.[dev]'`) |
| Unit tests (no database) | `pytest -q -m 'not integration'` |
| Lint and format | `ruff check src tests scripts grpc_demo && ruff format src tests scripts grpc_demo` |
| Types | `mypy src` |
| Security scan | `bandit -q -r src -ll` |
| Eval gates (what CI runs) | `make eval-ci` |
| Latency gate | `python benchmarks/load/run_benchmark.py --assert-p95-ms 500` |
| Postgres integration tests | `docker compose up -d postgres` then `pytest -m integration` |

A change is done when unit tests, ruff, mypy and the eval gates pass. Run the eval gates
whenever retrieval, guardrails, prompts or the evidence gate change: a regression there is a bug.

## Where things live

- `src/rag_agent/api/app.py`: HTTP layer (auth, rate limits, audit events, error mapping)
- `src/rag_agent/service.py`: business logic; every workspace operation starts with `_require_workspace_role`
- `src/rag_agent/retrieval.py`, `rerank.py`, `evidence.py`: hybrid search, rank fusion, reranking, refusal gate
- `src/rag_agent/guardrails/`: input, context and output checks
- `src/rag_agent/extraction.py`: LLM → strict schema → grounding checks → save
- `src/rag_agent/agent/` and `agent_skills/`: the developer agent and its tool policy
- `data/eval_datasets/`: eval sets (`hr_holdout.yaml` is held out: never tune against it)
- `docs/adr/`: one ADR per significant decision; add one when you make one

## Rules (security and tenancy)

1. **Tenant scoping.** Every read or write of workspace data goes through `_require_workspace_role`
   and filters by `workspace_id` in the store. Add a cross-tenant test for any new endpoint.
2. **Audit state changes.** Endpoints that change data or disclose documents call `audit_event`
   (see `src/rag_agent/audit.py`). Never put query text, document text, emails or secrets in
   logs or audit events; use `fingerprint()` when you need to correlate.
3. **Rate-limit paid work.** Anything that calls a model or embeds text calls
   `self.rate_limiter.check(...)` with a per-user key.
4. **Config fails closed.** New secrets get production checks in `Settings.validate_runtime_configuration`.
   Read env vars only through `Settings` (prefix `APP_`).
5. **Never trust model output.** Parse, validate against a schema, and check it against the
   source before acting on or saving it.
6. **No new dependencies** without a reason in the PR description; prefer the standard library.
7. Never edit `.env` files or existing Alembic migrations; add a new migration instead.

The hooks in `.claude/settings.json` enforce rule 7 and run ruff on every Python file you edit.

## Subagents and skills

- `security-reviewer` (read-only): review a diff against the rules above before opening a PR.
- `eval-analyst` (read-only): run the eval gates and explain any metric that moved.
- Skill `add-api-endpoint`: the checklist for a new endpoint (authz, rate limit, audit, tests).
- Skill `add-eval-case`: how to add a case to an eval set without leaking into the held-out set.

## Pull requests

Branch from `feature/react-workspace-ui` (the default branch). Keep PRs focused, describe what
was measured (eval numbers before and after), and update the README when behaviour changes.

## Public commits and pull requests

- Keep private agent-session URLs and internal links out of commit messages and pull requests.
