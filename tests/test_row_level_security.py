"""Cross-tenant tests for PostgreSQL Row-Level Security (migration 0002).

Superusers ignore RLS, and CI's database user is a superuser, so these tests switch every
connection to an ordinary role with ``SET ROLE`` before running the real store code. That is the
setup production must use; ``PostgresRAGStore.rls_bypassed`` guards it at startup.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from rag_agent.config import Settings
from rag_agent.postgres_store import PostgresRAGStore
from rag_agent.schemas import IngestionJobRecord, IngestionStatus, MembershipRole
from rag_agent.service import RAGService
from tests.conftest import disposable_database_url

pytestmark = pytest.mark.integration

APP_ROLE = "rag_rls_test_app"
TENANT_TABLES = ("documents", "document_chunks", "ingestion_jobs")


@dataclass
class Tenant:
    user_id: str
    workspace_id: str
    document_id: str
    job_id: str


@pytest.fixture()
def admin_engine() -> Iterator[Engine]:
    engine = create_engine(disposable_database_url(), future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE ingestion_jobs, document_chunks, documents, memberships, "
                "workspaces, organizations, users RESTART IDENTITY CASCADE"
            )
        )
        conn.execute(
            text(
                f"DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{APP_ROLE}')"
                f" THEN CREATE ROLE {APP_ROLE} NOLOGIN NOSUPERUSER NOBYPASSRLS; END IF; END $$"
            )
        )
        conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {APP_ROLE}"))
        conn.execute(
            text(
                f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {APP_ROLE}"
            )
        )
    yield engine
    engine.dispose()


@pytest.fixture()
def app_engine(admin_engine: Engine) -> Iterator[Engine]:
    engine = create_engine(disposable_database_url(), future=True)

    @event.listens_for(engine, "connect")
    def _as_app_role(dbapi_connection, _record):
        with dbapi_connection.cursor() as cursor:
            cursor.execute(f"SET ROLE {APP_ROLE}")
        dbapi_connection.commit()

    yield engine
    engine.dispose()


@pytest.fixture()
def store(app_engine: Engine) -> PostgresRAGStore:
    return PostgresRAGStore(sessionmaker(bind=app_engine, expire_on_commit=False, autoflush=False))


@pytest.fixture()
def service(store: PostgresRAGStore) -> RAGService:
    settings = Settings(
        app_env="test",
        jwt_secret="integration-secret-which-is-long-enough-123",
        llm_provider="deterministic",
        embedding_provider="deterministic",
        enable_bootstrap_admin=True,
    )
    return RAGService(store, settings=settings)


def _tenant(service: RAGService, store: PostgresRAGStore, name: str, body: bytes) -> Tenant:
    user = store.create_user(f"{name}@example.com", "not-a-real-hash")
    org = store.create_organization(f"{name}-org", name)
    workspace = store.create_workspace(org.id, name, name)
    store.add_membership(user.id, org.id, workspace.id, MembershipRole.admin)
    document, job = service.ingest_document(
        user_id=user.id,
        workspace_id=workspace.id,
        filename=f"{name}.md",
        content_type="text/markdown",
        data=body,
    )
    assert document.status == "ready"
    return Tenant(user.id, workspace.id, document.id, job.id)


@pytest.fixture()
def tenants(service: RAGService, store: PostgresRAGStore) -> tuple[Tenant, Tenant]:
    alpha = _tenant(service, store, "alpha", b"Alpha payroll runs on the fifth business day.")
    beta = _tenant(service, store, "beta", b"Beta payroll runs on the last business day.")
    return alpha, beta


def _count_as(app_engine: Engine, table: str, workspace_id: str | None) -> int:
    """Count rows with NO workspace filter in the SQL: only the RLS policy restricts it."""
    with app_engine.begin() as conn:
        if workspace_id is not None:
            conn.execute(
                text("SELECT set_config('app.workspace_id', :ws, true)"), {"ws": workspace_id}
            )
        return int(conn.scalar(text(f"SELECT count(*) FROM {table}")) or 0)


def test_app_role_does_not_bypass_rls(store: PostgresRAGStore, admin_engine: Engine):
    assert store.rls_bypassed() is False
    admin_store = PostgresRAGStore(sessionmaker(bind=admin_engine))
    assert admin_store.rls_bypassed() is True


def test_rls_is_enabled_and_forced_on_every_tenant_table(admin_engine: Engine):
    with admin_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class "
                "WHERE relname = ANY(:tables)"
            ),
            {"tables": list(TENANT_TABLES)},
        ).all()
    assert {row.relname: (row.relrowsecurity, row.relforcerowsecurity) for row in rows} == {
        table: (True, True) for table in TENANT_TABLES
    }


@pytest.mark.parametrize("table", TENANT_TABLES)
def test_unfiltered_query_without_workspace_context_sees_nothing(tenants, app_engine, table):
    assert _count_as(app_engine, table, None) == 0


@pytest.mark.parametrize("table", TENANT_TABLES)
def test_unfiltered_query_only_sees_the_current_workspace(tenants, app_engine, table):
    alpha, beta = tenants
    with app_engine.begin() as conn:
        conn.execute(
            text("SELECT set_config('app.workspace_id', :ws, true)"), {"ws": alpha.workspace_id}
        )
        workspaces = set(conn.scalars(text(f"SELECT DISTINCT workspace_id::text FROM {table}")))
    assert workspaces == {alpha.workspace_id}
    assert _count_as(app_engine, table, beta.workspace_id) > 0


def test_cannot_insert_a_row_into_another_workspace(tenants, app_engine):
    alpha, beta = tenants
    with pytest.raises(DBAPIError, match="row-level security"), app_engine.begin() as conn:
        conn.execute(
            text("SELECT set_config('app.workspace_id', :ws, true)"), {"ws": alpha.workspace_id}
        )
        conn.execute(
            text(
                "INSERT INTO ingestion_jobs (id, workspace_id, requested_by_user_id, operation,"
                " status, attempt_count) VALUES (gen_random_uuid(), :ws, :user, 'upload',"
                " 'pending', 0)"
            ),
            {"ws": beta.workspace_id, "user": alpha.user_id},
        )


def test_cannot_move_a_row_into_another_workspace(tenants, app_engine):
    alpha, beta = tenants
    with pytest.raises(DBAPIError, match="row-level security"), app_engine.begin() as conn:
        conn.execute(
            text("SELECT set_config('app.workspace_id', :ws, true)"), {"ws": alpha.workspace_id}
        )
        conn.execute(
            text("UPDATE documents SET workspace_id = :target WHERE id = :doc"),
            {"target": beta.workspace_id, "doc": alpha.document_id},
        )


def test_store_reads_by_id_do_not_cross_workspaces(tenants, store: PostgresRAGStore):
    alpha, beta = tenants

    assert store.get_document(beta.document_id, alpha.workspace_id) is None
    assert store.get_ingestion_job(beta.job_id, workspace_id=alpha.workspace_id) is None
    assert [doc.id for doc in store.list_documents(alpha.workspace_id)] == [alpha.document_id]
    assert store.get_document(alpha.document_id, alpha.workspace_id) is not None


def test_store_writes_by_id_do_not_cross_workspaces(tenants, store: PostgresRAGStore):
    alpha, beta = tenants

    with pytest.raises(KeyError):
        store.update_document(beta.document_id, workspace_id=alpha.workspace_id, status="deleted")
    with pytest.raises(KeyError):
        store.update_ingestion_job(
            beta.job_id, workspace_id=alpha.workspace_id, status=IngestionStatus.failed
        )
    store.delete_document_chunks(beta.document_id, workspace_id=alpha.workspace_id)

    beta_doc = store.get_document(beta.document_id, beta.workspace_id)
    assert beta_doc is not None and beta_doc.status == "ready"
    assert _count_as_store_chunks(store, beta.workspace_id) > 0


def _count_as_store_chunks(store: PostgresRAGStore, workspace_id: str) -> int:
    hits, _ = store.lexical_search(workspace_id, "payroll", 10)
    return len(hits)


def test_store_create_rejects_records_for_a_workspace_it_is_not_scoped_to(
    tenants, store: PostgresRAGStore, app_engine: Engine
):
    alpha, beta = tenants
    # The store scopes each write to the record's own workspace, so a forged record can only
    # land in that workspace; RLS rejects any statement whose scope and row disagree.
    record = IngestionJobRecord(
        workspace_id=beta.workspace_id,
        requested_by_user_id=alpha.user_id,
        operation="upload",
        status=IngestionStatus.pending,
    )
    created = store.create_ingestion_job(record)
    assert created.workspace_id == beta.workspace_id
    assert store.get_ingestion_job(created.id, workspace_id=alpha.workspace_id) is None

    with pytest.raises(DBAPIError, match="row-level security"), app_engine.begin() as conn:
        conn.execute(
            text("SELECT set_config('app.workspace_id', :ws, true)"), {"ws": alpha.workspace_id}
        )
        conn.execute(
            text(
                "INSERT INTO documents (id, workspace_id, created_by_user_id, source_name,"
                " media_type, file_size, sha256, status, content_text, document_metadata)"
                " VALUES (gen_random_uuid(), :ws, :user, 'x.md', 'text/markdown', 1, 'x',"
                " 'ready', 'x', '{}')"
            ),
            {"ws": beta.workspace_id, "user": alpha.user_id},
        )


def test_search_only_returns_the_callers_workspace(tenants, store: PostgresRAGStore):
    alpha, _beta = tenants

    lexical, _ = store.lexical_search(alpha.workspace_id, "payroll business day", 10)
    dense, _ = store.dense_search(alpha.workspace_id, [0.0] * 255 + [1.0], 10)

    assert lexical and {hit.document_id for hit in lexical} == {alpha.document_id}
    assert dense and {hit.document_id for hit in dense} == {alpha.document_id}


def test_service_query_end_to_end_under_rls(tenants, service: RAGService):
    alpha, _ = tenants

    result = service.query(
        user_id=alpha.user_id,
        workspace_id=alpha.workspace_id,
        query="When does payroll run?",
        request_id="rls",
    )

    assert result.chunks
    assert {chunk.source_name for chunk in result.chunks} == {"alpha.md"}


def test_system_scope_can_count_but_never_write(tenants, store: PostgresRAGStore, app_engine):
    alpha, _ = tenants

    docs, chunks = store.corpus_counts()
    assert docs == 2
    assert chunks >= 2

    with app_engine.begin() as conn:
        conn.execute(text("SELECT set_config('app.rls_scope', 'system', true)"))
        updated = conn.execute(
            text("UPDATE documents SET status = 'failed' WHERE id = :doc"),
            {"doc": alpha.document_id},
        )
    assert updated.rowcount == 0


def test_settings_do_not_leak_to_the_next_transaction(tenants, app_engine: Engine):
    alpha, _ = tenants
    with app_engine.connect() as conn:
        with conn.begin():
            conn.execute(
                text("SELECT set_config('app.workspace_id', :ws, true)"),
                {"ws": alpha.workspace_id},
            )
            assert conn.scalar(text("SELECT count(*) FROM documents")) == 1
        with conn.begin():
            assert conn.scalar(text("SELECT count(*) FROM documents")) == 0
