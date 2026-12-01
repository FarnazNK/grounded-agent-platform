"""Migrate the schema as its owner, then create or update the API's non-owner role.

This is the command of the ``migrate`` ECS task in ``infra/terraform``. Row-Level Security
only protects tenants if the API connects as an ordinary role, so the schema owner (the RDS
master user) runs migrations here and the API gets a separate login role with DML grants only.

Environment:
    DB_HOST, DB_PORT (5432), DB_NAME            database location
    DB_MASTER_USER, DB_MASTER_PASSWORD          schema owner, runs migrations
    APP_DB_USER, APP_DB_PASSWORD                role the API connects as
    DB_SSLMODE (require)                        libpq sslmode

Safe to run on every release: migrations are incremental and role setup is idempotent.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import psycopg
from psycopg import sql
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[1]
_ROLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if not value:
        raise SystemExit(f"{name} is required")
    return value


def owner_url() -> URL:
    return URL.create(
        "postgresql+psycopg",
        username=_env("DB_MASTER_USER"),
        password=_env("DB_MASTER_PASSWORD"),
        host=_env("DB_HOST"),
        port=int(_env("DB_PORT", "5432")),
        database=_env("DB_NAME"),
        query={"sslmode": _env("DB_SSLMODE", "require")},
    )


def migrate(url: URL) -> None:
    from alembic.config import Config

    from alembic import command
    from rag_agent.config import get_settings

    os.environ["APP_DATABASE_URL"] = url.render_as_string(hide_password=False)
    get_settings.cache_clear()
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    command.upgrade(config, "head")


def ensure_app_role(url: URL, role: str, password: str) -> None:
    if not _ROLE_NAME.match(role):
        raise SystemExit(f"APP_DB_USER {role!r} is not a plain lowercase role name")
    if role == url.username:
        raise SystemExit("APP_DB_USER must differ from the schema owner, or RLS is bypassed")

    conninfo = url.set(drivername="postgresql").render_as_string(hide_password=False)
    ident = sql.Identifier(role)
    database = sql.Identifier(url.database or "")
    with psycopg.connect(conninfo, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
        # SUPERUSER/BYPASSRLS default to off. They are not mentioned explicitly because
        # PostgreSQL only lets superusers mention them, and managed masters are not superusers.
        verb = sql.SQL("ALTER ROLE") if exists else sql.SQL("CREATE ROLE")
        conn.execute(
            sql.SQL("{} {} WITH LOGIN NOCREATEDB NOCREATEROLE PASSWORD {}").format(
                verb, ident, sql.Literal(password)
            )
        )
        for statement in (
            "GRANT CONNECT ON DATABASE {db} TO {role}",
            "GRANT USAGE ON SCHEMA public TO {role}",
            "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {role}",
            "GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {role}",
            "ALTER DEFAULT PRIVILEGES IN SCHEMA public"
            " GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {role}",
            "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO {role}",
        ):
            conn.execute(sql.SQL(statement).format(db=database, role=ident))

        row = conn.execute(
            "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = %s", (role,)
        ).fetchone()
        if row is None or row[0]:
            raise SystemExit(f"role {role} bypasses Row-Level Security; refusing to continue")


def main() -> int:
    url = owner_url()
    migrate(url)
    ensure_app_role(url, _env("APP_DB_USER"), _env("APP_DB_PASSWORD"))
    print(f"migrated {url.database} and configured role {os.environ['APP_DB_USER']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
