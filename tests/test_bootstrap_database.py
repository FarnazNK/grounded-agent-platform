from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from scripts.bootstrap_database import ensure_app_role, owner_url
from tests.conftest import disposable_database_url


def test_owner_url_escapes_special_characters(monkeypatch):
    monkeypatch.setenv("DB_HOST", "db.internal")
    monkeypatch.setenv("DB_NAME", "rag_agent")
    monkeypatch.setenv("DB_MASTER_USER", "rag_owner")
    monkeypatch.setenv("DB_MASTER_PASSWORD", "p@ss/w%rd#?")

    url = owner_url()

    assert make_url(url.render_as_string(hide_password=False)).password == "p@ss/w%rd#?"
    assert url.query["sslmode"] == "require"


@pytest.mark.parametrize("role", ["Robert'); DROP TABLE users;--", "has space", "UPPER", ""])
def test_rejects_unsafe_role_names(role):
    url = make_url("postgresql+psycopg://owner:pw@localhost/db_test")
    with pytest.raises(SystemExit):
        ensure_app_role(url, role, "pw")


def test_refuses_to_use_the_owner_as_the_app_role():
    url = make_url("postgresql+psycopg://rag_owner:pw@localhost/db_test")
    with pytest.raises(SystemExit, match="must differ"):
        ensure_app_role(url, "rag_owner", "pw")


@pytest.mark.integration
def test_creates_an_idempotent_non_owner_role_that_rls_applies_to():
    url = make_url(disposable_database_url())
    role = "rag_bootstrap_test_app"

    ensure_app_role(url, role, "first-password")
    ensure_app_role(url, role, "second-password")

    engine = create_engine(url)
    with engine.connect() as conn:
        attrs = conn.execute(
            text("SELECT rolsuper, rolbypassrls, rolcanlogin FROM pg_roles WHERE rolname = :r"),
            {"r": role},
        ).one()
        owner = conn.scalar(text("SELECT tableowner FROM pg_tables WHERE tablename = 'documents'"))
        can_write = conn.scalar(
            text("SELECT has_table_privilege(:r, 'documents', 'INSERT')"), {"r": role}
        )
    engine.dispose()

    assert tuple(attrs) == (False, False, True)
    assert owner != role
    assert can_write is True
