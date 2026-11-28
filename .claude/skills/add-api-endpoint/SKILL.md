---
name: add-api-endpoint
description: Checklist for adding or changing an HTTP endpoint in the RAG API, covering authorization, tenant scoping, rate limits, audit events, error mapping and tests. Use whenever you add a route to src/rag_agent/api/app.py.
---

# Add an API endpoint

Follow every step. The security reviewer checks each one.

## 1. Schema
- Request and response models go in `src/rag_agent/api/schemas.py` as Pydantic models with
  bounded fields (`max_length`, `ge`/`le`, enums). Reject unknown fields where input is free-form.

## 2. Service method (`src/rag_agent/service.py`)
- First line: `self._require_workspace_role(user_id, workspace_id, MembershipRole.<role>)`
  (`viewer` to read, `editor` to change data, `admin` to manage members).
- If the method calls a model, embeds text or parses an upload:
  `self.rate_limiter.check(f"{user_id}:{workspace_id}:<action>")`.
- Load records with the `workspace_id` filter; raise `DocumentNotFoundError` (404) rather than
  revealing that a record exists in another workspace.
- Raise typed errors from `src/rag_agent/errors.py`; add a new `ErrorCode` if none fits.

## 3. Route (`src/rag_agent/api/app.py`)
- Depend on `current_user` and `get_service`; take `request: Request` if you need the client IP.
- After a successful change or disclosure, call
  `audit_event("<area>.<action>", outcome="success", actor_id=..., workspace_id=...,
  resource_id=..., client_ip=client_ip(request, settings.trusted_proxy_count), ...)`.
  Audit a domain failure as `outcome="failure"`. Authorization, authentication and rate-limit
  denials are already audited by the error handler.
- Put only IDs, counts and enum values in audit details. Never query text, document text,
  emails or secrets; use `fingerprint()` when correlation is needed.

## 4. Tests (`tests/`)
At minimum:
- happy path through the HTTP client (`client`, `seeded_app`, `auth_header` fixtures);
- **cross-tenant**: Bob calling with Alice's workspace gets 403;
- validation: an invalid body gets 422;
- the audit event is emitted and contains no sensitive text (`caplog`, logger `rag_agent.audit`);
- the rate limit, if the endpoint does paid work (`InMemoryRateLimiter(1)`, second call raises).

## 5. Finish
- `ruff check src tests && ruff format src tests && mypy src && pytest -q -m 'not integration'`
- Add the endpoint to the README if users would call it.
- Ask the `security-reviewer` subagent to review the diff.
