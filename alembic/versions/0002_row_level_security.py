"""Enforce tenant isolation in PostgreSQL with Row-Level Security.

Application code already filters every tenant query by ``workspace_id``. This migration makes
the database enforce the same rule, so a query that forgets the filter returns nothing instead
of another workspace's data.

* ``documents``, ``document_chunks`` and ``ingestion_jobs`` hold tenant content. Each gets RLS
  with ``FORCE`` (so the table owner, which is usually the application role, is subject too).
* ``tenant_isolation`` allows a row only when its ``workspace_id`` equals the transaction-local
  setting ``app.workspace_id``. If the setting is missing or empty the comparison is NULL and no
  row is visible or writable: the policy fails closed.
* ``system_read`` allows SELECT (never writes) when ``app.rls_scope = 'system'``. The store sets
  it in exactly one place, the cross-tenant document/chunk counts used by the readiness probe.

Superusers and roles with BYPASSRLS ignore every policy, so the application must connect as an
ordinary role; ``PostgresRAGStore.rls_bypassed`` checks this at startup.
"""

from __future__ import annotations

from alembic import op

revision = '0002_row_level_security'
down_revision = '0001_initial_pgvector'
branch_labels = None
depends_on = None

TENANT_TABLES = ('documents', 'document_chunks', 'ingestion_jobs')
_WORKSPACE_MATCH = "workspace_id = NULLIF(current_setting('app.workspace_id', true), '')::uuid"
_SYSTEM_SCOPE = "current_setting('app.rls_scope', true) = 'system'"


def upgrade() -> None:
    for table in TENANT_TABLES:
        op.execute(f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY')
        op.execute(f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY')
        op.execute(
            f'CREATE POLICY tenant_isolation ON {table} FOR ALL '
            f'USING ({_WORKSPACE_MATCH}) WITH CHECK ({_WORKSPACE_MATCH})'
        )
        op.execute(f'CREATE POLICY system_read ON {table} FOR SELECT USING ({_SYSTEM_SCOPE})')


def downgrade() -> None:
    for table in TENANT_TABLES:
        op.execute(f'DROP POLICY IF EXISTS system_read ON {table}')
        op.execute(f'DROP POLICY IF EXISTS tenant_isolation ON {table}')
        op.execute(f'ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY')
        op.execute(f'ALTER TABLE {table} DISABLE ROW LEVEL SECURITY')
