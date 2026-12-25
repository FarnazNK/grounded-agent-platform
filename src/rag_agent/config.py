from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProjectRoot = Path(__file__).resolve().parents[2]

# Secrets that appear in this repository's examples and must never reach staging/production.
_PLACEHOLDER_SECRETS = frozenset(
    {
        "change-me-in-production",
        "replace-with-at-least-32-random-bytes",
        "local-development-secret-local-development-secret",
        "ci-secret-ci-secret-ci-secret-ci-secret",
    }
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="APP_",
        extra="ignore",
        populate_by_name=True,
    )

    # With env_prefix="APP_" this field would only be read from APP_APP_ENV, so APP_ENV
    # (used by docker-compose and .env.example) was silently ignored and production checks
    # never ran. Accept both; APP_APP_ENV wins so existing deployments keep their value.
    app_env: Literal["dev", "staging", "production", "test"] = Field(
        default="dev",
        validation_alias=AliasChoices("APP_APP_ENV", "APP_ENV"),
    )
    api_title: str = "RAG Agent API"

    database_url: str = "postgresql+psycopg://rag_agent@localhost:5432/rag_agent"
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_access_token_ttl_minutes: int = Field(default=60, ge=5, le=1440)
    jwt_issuer: str = "grounded-agent-platform"
    jwt_audience: str = "rag-agent-api"
    enable_bootstrap_admin: bool = True
    # Optional key for the audit hash chain. With it, each audit event carries an HMAC, so
    # someone who can edit the log but does not hold the key cannot forge a consistent chain.
    audit_hmac_key: str | None = Field(default=None, repr=False)

    # Legacy aliases keep existing AgentCore deployments working during migration.
    enable_aws_agentcore: bool = Field(
        default=False,
        validation_alias=AliasChoices("APP_ENABLE_AWS_AGENTCORE", "ENABLE_AWS_AGENTCORE"),
    )
    agentcore_runtime_arn: str = Field(
        default="",
        validation_alias=AliasChoices("APP_AGENTCORE_RUNTIME_ARN", "AGENTCORE_RUNTIME_ARN"),
    )

    llm_provider: Literal["anthropic", "openai", "cloudflare", "deterministic"] = "deterministic"
    cloudflare_free_only: bool = Field(
        default=False,
        validation_alias=AliasChoices("APP_CLOUDFLARE_FREE_ONLY", "CLOUDFLARE_FREE_ONLY"),
    )
    cloudflare_account_id: str = Field(
        default="",
        validation_alias=AliasChoices("APP_CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_ACCOUNT_ID"),
        repr=False,
    )
    cloudflare_api_token: str = Field(
        default="",
        validation_alias=AliasChoices("APP_CLOUDFLARE_API_TOKEN", "CLOUDFLARE_API_TOKEN"),
        repr=False,
    )
    # Send Workers AI calls through this AI Gateway ("" = call Workers AI directly).
    cloudflare_gateway_id: str = Field(
        default="",
        pattern=r"^[A-Za-z0-9_-]{0,64}$",
        validation_alias=AliasChoices("APP_CLOUDFLARE_GATEWAY_ID", "CLOUDFLARE_GATEWAY_ID"),
    )
    demo_llm_provider: Literal["deterministic", "cloudflare"] = "deterministic"
    # Model calls the public "ask" demo may make per hour (shared across replicas with Redis).
    # Over the limit it answers without the model, so visitors cannot drain the free quota.
    demo_llm_requests_per_hour: int = Field(default=30, ge=1, le=1_000)
    llm_model: str = "deterministic-rag"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_request_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    llm_max_prompt_tokens: int = Field(default=4000, ge=128)
    llm_max_output_tokens: int = Field(default=800, ge=32)

    embedding_provider: Literal["openai", "deterministic"] = "deterministic"
    embedding_model: str = "deterministic-embedding"
    embedding_dimensions: Literal[256] = 256
    embedding_request_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)

    top_k_dense: int = Field(default=6, ge=1, le=100)
    top_k_sparse: int = Field(default=6, ge=1, le=100)
    top_k_final: int = Field(default=4, ge=1, le=50)
    dense_retrieval_weight: float = Field(default=0.8, gt=0.0, le=5.0)
    sparse_retrieval_weight: float = Field(default=1.2, gt=0.0, le=5.0)
    min_fused_score: float = Field(default=0.15, ge=0.0, le=1.0)
    # Refuse before generation when IDF-weighted query-term coverage is below this (0 = off).
    min_evidence_coverage: float = Field(default=0.2, ge=0.0, le=1.0)
    # Second-stage reranking of the fused candidates (docs/adr/0010-lexical-reranking-default.md).
    # "lexical" is deterministic and free; "llm" uses the configured LLM provider.
    reranker: Literal["none", "lexical", "llm"] = "lexical"
    rerank_candidates: int = Field(default=12, ge=1, le=50)
    rerank_fused_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    rerank_title_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    chunk_size_words: int = Field(default=180, ge=20, le=2000)
    chunk_overlap_words: int = Field(default=30, ge=0, le=1000)

    upload_max_bytes: int = Field(default=2_000_000, ge=1024, le=50_000_000)
    allowed_mime_types: tuple[str, ...] = (
        "text/plain",
        "text/markdown",
        "application/pdf",
        "application/json",
    )

    request_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    rate_limit_requests_per_minute: int = Field(default=60, ge=1, le=100_000)
    auth_rate_limit_requests_per_minute: int = Field(default=10, ge=1, le=1_000)
    # Optional shared state for multi-replica deployments (Redis or Valkey), e.g.
    # rediss://:password@host:6379/0. Unset = per-process rate limits and cache.
    redis_url: str | None = Field(default=None, repr=False)
    # Number of trusted reverse proxies in front of the API. 0 = ignore X-Forwarded-For
    # (safe default: the header is client-controlled and would let anyone dodge rate limits).
    trusted_proxy_count: int = Field(default=0, ge=0, le=5)
    retrieval_cache_ttl_seconds: int = Field(default=120, ge=0, le=86_400)
    embedding_cache_ttl_seconds: int = Field(default=3600, ge=0, le=604_800)

    agent_max_steps: int = Field(default=8, ge=1, le=50)
    agent_max_context_chars: int = Field(default=40_000, ge=2_000, le=500_000)
    agent_command_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)

    log_level: str = "INFO"
    metrics_namespace: str = "rag_agent"
    langsmith_project: str = "rag-agent"
    tracing_backend: Literal["none", "langfuse"] = "none"
    tracing_release: str | None = None

    agent_team_max_review_rounds: int = Field(default=2, ge=1, le=5)
    agent_team_max_total_steps: int = Field(default=40, ge=3, le=200)

    eval_recall_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    eval_groundedness_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    eval_answer_relevance_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    eval_p95_latency_ms_threshold: float = Field(default=500.0, gt=0.0)

    benchmark_output_dir: Path = Field(default=ProjectRoot / "benchmarks" / "results")

    @model_validator(mode="after")
    def validate_runtime_configuration(self) -> Settings:
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")
        if self.top_k_final > self.top_k_dense + self.top_k_sparse:
            raise ValueError("top_k_final cannot exceed the total retrieval candidate count")
        if self.app_env in {"staging", "production"}:
            if (
                self.jwt_secret in _PLACEHOLDER_SECRETS
                or len(self.jwt_secret) < 32
                or len(set(self.jwt_secret)) < 10
            ):
                raise ValueError(
                    "staging/production requires a random JWT secret of at least 32 "
                    "characters (e.g. python -c 'import secrets; print(secrets.token_urlsafe(48))')"
                )
            if self.enable_bootstrap_admin:
                raise ValueError("bootstrap admin must be disabled in staging/production")
        if self.audit_hmac_key is not None and (
            len(self.audit_hmac_key) < 32 or len(set(self.audit_hmac_key)) < 10
        ):
            raise ValueError("APP_AUDIT_HMAC_KEY must be a random value of at least 32 characters")
        if self.cloudflare_free_only and (
            self.llm_provider in {"anthropic", "openai"}
            or self.embedding_provider != "deterministic"
            or self.enable_aws_agentcore
        ):
            raise ValueError("Free-only mode forbids paid model, embedding and AgentCore providers")
        if self.reranker == "llm" and self.llm_provider in {"deterministic", "cloudflare"}:
            raise ValueError("APP_RERANKER=llm needs a remote APP_LLM_PROVIDER")
        if self.llm_provider == "cloudflare":
            from rag_agent.cloudflare_ai import MODEL

            if self.llm_model not in {"deterministic-rag", MODEL}:
                raise ValueError("Cloudflare free mode uses a fixed model")
            self.llm_model = MODEL
        if self.llm_provider != "deterministic" and self.llm_model == "deterministic-rag":
            raise ValueError("set APP_LLM_MODEL when using a remote LLM provider")
        if (
            self.embedding_provider != "deterministic"
            and self.embedding_model == "deterministic-embedding"
        ):
            raise ValueError("set APP_EMBEDDING_MODEL when using a remote embedding provider")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
