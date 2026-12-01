-- Runs once, when the local Postgres volume is first created.
-- The API connects as rag_app: an ordinary role that owns no tables and cannot bypass
-- Row-Level Security. Migrations run as the superuser rag_agent, which owns the schema.
CREATE ROLE rag_app LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
GRANT CONNECT ON DATABASE rag_agent TO rag_app;
GRANT USAGE ON SCHEMA public TO rag_app;
ALTER DEFAULT PRIVILEGES FOR ROLE rag_agent IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app;
ALTER DEFAULT PRIVILEGES FOR ROLE rag_agent IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO rag_app;
