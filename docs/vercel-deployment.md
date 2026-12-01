# Free portfolio RAG API deployment on Vercel

Use Vercel Hobby for the personal portfolio API only. Hobby has free usage quotas
and permits non-commercial personal projects. This setup does not deploy the
local repository-aware developer agent or the dental clinic service.

## Project setup
1. Import this GitHub repository, Root Directory repository root, Framework
   Preset FastAPI. `app.py` exports the existing FastAPI factory.
2. Dependencies install from `requirements.txt`, including the package itself
   and the psycopg binary driver for the serverless runtime.
3. Set `APP_APP_ENV=production`,
   `APP_ENABLE_BOOTSTRAP_ADMIN=false`, and a long random `APP_JWT_SECRET`.
4. Set `APP_DATABASE_URL` to a Neon **Free** pooled database URL using
   `postgresql+psycopg://...` and TLS. The database needs the vector extension.
5. Set `APP_LLM_PROVIDER=deterministic` and
   `APP_EMBEDDING_PROVIDER=deterministic`. Do not add paid provider keys.
6. Apply migrations and create the API's own role from a trusted local machine,
   connected as the Neon owner role:
   `DB_HOST=<host> DB_NAME=<db> DB_MASTER_USER=<owner> DB_MASTER_PASSWORD=<pw>
   APP_DB_USER=rag_app APP_DB_PASSWORD=<new random> APP_ENV=dev python scripts/bootstrap_database.py`.
   Then point `APP_DATABASE_URL` at `rag_app`. Roles created in the Neon console are
   members of `neon_superuser`, which has `BYPASSRLS`, so the API must not use them:
   Row-Level Security would not apply. Roles created with SQL (as the script does)
   are ordinary roles. Reuse existing accounts and corpus data. Bootstrap is disabled
   on the public production deployment.
7. Deploy, then copy the actual production URL. Do not invent its hostname.

## Verification and resume links
Check `/health/live`, `/health/ready`, and `/docs`; readiness must verify the
database, not just the process. Test authenticated retrieval using synthetic data.
Use the verified production origin plus `/docs` for the resume Backend API link.

FastAPI lifespan initializes the existing database-backed service. Vercel supports
native FastAPI lifespan events. Function execution has a 60-second limit in this
configuration; keep uploads small and queries bounded. In-memory caches and rate
limits are per-instance, and repository filesystem tools remain local-only.

Keep Render until the Vercel deployment is verified, then retire its old resources
through the hosting account. This PR does not delete data or change billing.
