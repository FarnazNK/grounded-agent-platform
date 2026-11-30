# ADR 0011: PostgreSQL Row-Level Security as a second line of tenant isolation

## Context

Tenant isolation relied on one mechanism: every store method adds
`WHERE workspace_id = :workspace_id`. A single query that forgot the filter (a new
endpoint, a refactor, a hand-written report query) would return other tenants'
documents, and nothing below the application would stop it. Some store methods
also looked rows up by ID alone (`update_document`, `get_ingestion_job`,
`update_ingestion_job`, `delete_document_chunks`), relying on the service layer to
have checked ownership first.

## Decision

1. **RLS on tenant content tables.** Migration `0002_row_level_security` enables and
   *forces* RLS on `documents`, `document_chunks` and `ingestion_jobs`. `FORCE` matters
   because the application role often owns the tables, and owners skip RLS otherwise.
2. **Policy `tenant_isolation`** (all commands): a row is visible and writable only when
   `workspace_id = NULLIF(current_setting('app.workspace_id', true), '')::uuid`. An unset or
   empty setting makes the comparison NULL, so the default is *no rows*: it fails closed.
3. **Transaction-local context.** `PostgresRAGStore._tenant_session(workspace_id)` registers
   an `after_begin` listener that runs `set_config('app.workspace_id', :ws, true)` at the
   start of every transaction, including the ones SQLAlchemy opens after a commit. Because
   the setting is transaction-local it cannot leak to the next user of a pooled connection.
4. **Every tenant store method takes `workspace_id`.** The ID-only methods now require it
   and also filter by it, so the in-memory store and PostgreSQL behave the same.
5. **One read-only system scope.** Policy `system_read` allows `SELECT` (never writes) when
   `app.rls_scope = 'system'`. Only `corpus_counts()` (readiness probe and metrics) uses it.
6. **Fail closed on the role.** Superusers and `BYPASSRLS` roles ignore every policy. The
   API checks `rolsuper OR rolbypassrls` at startup and refuses to run in production if
   either is true. Local Docker Compose now runs the API as `rag_app` (an ordinary role)
   and migrations as the owner `rag_agent`.

## Evidence

`tests/test_row_level_security.py` runs the real store against PostgreSQL after
`SET ROLE` to an ordinary role (CI's database user is a superuser, which would skip RLS).
It checks that unfiltered SQL sees only the current workspace, that no rows are visible
without a workspace, that inserts and updates into another workspace are rejected, that
store reads, writes and searches by ID never cross workspaces, that the system scope can
count but not write, and that the setting does not survive the transaction. With the
migration rolled back, 13 of the 17 tests fail.

## Consequences

- Identity tables (`users`, `organizations`, `workspaces`, `memberships`) are not covered.
  Membership lookups happen before a workspace is known, so covering them needs a
  per-request user context; that is future work.
- Deployments must connect as a non-superuser role. On Amazon RDS the master user is not a
  true superuser, but a dedicated application role with only DML grants is still preferred.
- Each tenant transaction runs one extra `set_config` statement (sub-millisecond).
