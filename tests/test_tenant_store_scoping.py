from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_agent.api.app import _check_row_level_security
from rag_agent.errors import DatabaseUnavailableError
from rag_agent.schemas import (
    ChunkRecord,
    DocumentRecord,
    IngestionJobRecord,
    IngestionStatus,
)
from rag_agent.store import InMemoryRAGStore


def _seed(store: InMemoryRAGStore, workspace_id: str) -> tuple[DocumentRecord, IngestionJobRecord]:
    document = store.create_document(
        DocumentRecord(
            workspace_id=workspace_id,
            created_by_user_id="user",
            source_name=f"{workspace_id}.md",
            media_type="text/markdown",
            file_size=1,
            sha256=workspace_id,
        )
    )
    store.replace_document_chunks(
        document.id,
        workspace_id,
        [
            ChunkRecord(
                document_id=document.id,
                workspace_id=workspace_id,
                chunk_index=0,
                content="payroll",
                token_count=1,
                embedding=[0.0],
            )
        ],
        "test",
    )
    job = store.create_ingestion_job(
        IngestionJobRecord(
            workspace_id=workspace_id,
            requested_by_user_id="user",
            operation="upload",
            status=IngestionStatus.pending,
        )
    )
    return document, job


def test_in_memory_store_refuses_cross_workspace_access_like_postgres():
    store = InMemoryRAGStore()
    _seed(store, "alpha")
    beta_doc, beta_job = _seed(store, "beta")

    with pytest.raises(KeyError):
        store.update_document(beta_doc.id, workspace_id="alpha", status="deleted")
    with pytest.raises(KeyError):
        store.update_ingestion_job(beta_job.id, workspace_id="alpha", status="failed")
    assert store.get_ingestion_job(beta_job.id, workspace_id="alpha") is None

    store.delete_document_chunks(beta_doc.id, workspace_id="alpha")
    assert any(chunk.document_id == beta_doc.id for chunk in store.chunks.values())

    assert store.get_ingestion_job(beta_job.id, workspace_id="beta") is not None


class _FakeStore:
    def __init__(self, bypassed: bool | None) -> None:
        self.bypassed = bypassed

    def rls_bypassed(self) -> bool:
        if self.bypassed is None:
            raise DatabaseUnavailableError()
        return self.bypassed


def test_production_refuses_a_database_role_that_bypasses_rls():
    with pytest.raises(RuntimeError, match="Row-Level Security"):
        _check_row_level_security(_FakeStore(True), SimpleNamespace(app_env="production"))


@pytest.mark.parametrize(
    ("bypassed", "env"), [(False, "production"), (True, "dev"), (None, "production")]
)
def test_rls_check_allows_safe_roles_dev_and_unavailable_databases(bypassed, env):
    _check_row_level_security(_FakeStore(bypassed), SimpleNamespace(app_env=env))
