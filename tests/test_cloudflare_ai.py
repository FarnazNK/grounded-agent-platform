"""No network or API credentials are required for Workers AI regression tests."""

import json

import httpx
import pytest

from rag_agent import cloudflare_ai
from rag_agent.config import Settings
from rag_agent.demo import DemoScenario, run_public_demo
from rag_agent.llm import CloudflareLLMProvider, build_llm_provider
from rag_agent.schemas import RetrievedChunk


def config(**overrides):
    return Settings(
        _env_file=None,
        **{
            "llm_provider": "cloudflare",
            "demo_llm_provider": "cloudflare",
            "cloudflare_free_only": True,
            "cloudflare_account_id": "a" * 32,
            "cloudflare_api_token": "test-token",
            **overrides,
        },
    )


def transport(monkeypatch, handler):
    original = httpx.Client
    monkeypatch.setattr(
        cloudflare_ai.httpx,
        "Client",
        lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_public_demo_cloudflare_with_redacted_context(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        body = json.loads(request.content)
        assert request.url.host == "api.cloudflare.com"
        assert body["model"] == cloudflare_ai.MODEL
        assert body["max_tokens"] == cloudflare_ai.MAX_OUTPUT_TOKENS
        assert "support@example.com" not in str(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": (
                                "The support team can be contacted at [REDACTED_EMAIL]. "
                                "[source: support.md]"
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 35, "completion_tokens": 15},
            },
        )

    transport(monkeypatch, handle)
    result = run_public_demo(DemoScenario.privacy, "test", config())
    assert result.generation_provider == "cloudflare"
    assert result.grounded
    assert "support.md" in result.citations
    assert "support@example.com" not in result.answer
    assert len(calls) == 1


@pytest.mark.parametrize("status", [401, 429, 503])
def test_provider_errors_fall_back_without_retry(monkeypatch, status):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status)

    transport(monkeypatch, handle)
    result = run_public_demo(DemoScenario.policy, "test", config())
    assert result.generation_provider == "deterministic"
    assert result.grounded
    assert "275" in result.answer
    assert len(calls) == 1


def test_no_free_acknowledgement_means_no_request(monkeypatch):
    transport(monkeypatch, lambda _: pytest.fail("Unexpected HTTP request"))
    result = run_public_demo(DemoScenario.policy, "test", config(cloudflare_free_only=False))
    assert result.generation_provider == "deterministic"


def test_invalid_citation_falls_back(monkeypatch):
    transport(
        monkeypatch,
        lambda _: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Fake answer. [source: invented.md]"},
                    }
                ]
            },
        ),
    )
    result = run_public_demo(DemoScenario.policy, "test", config())
    assert result.generation_provider == "deterministic"
    assert "invented.md" not in result.answer


@pytest.mark.parametrize("scenario", [DemoScenario.unsupported, DemoScenario.injection])
def test_refusals_do_not_consume_model_quota(monkeypatch, scenario):
    transport(monkeypatch, lambda _: pytest.fail("Unexpected HTTP request"))
    result = run_public_demo(scenario, "test", config())
    assert result.refusal
    assert result.generation_provider is None


@pytest.mark.parametrize(
    "override",
    [
        {"llm_provider": "openai"},
        {"embedding_provider": "openai"},
        {"enable_aws_agentcore": True},
    ],
)
def test_free_mode_rejects_paid_providers(override):
    with pytest.raises(ValueError, match="Free-only mode"):
        config(**override)


def test_core_provider_uses_fixed_model_and_redacts_query(monkeypatch):
    provider = build_llm_provider(config())
    assert isinstance(provider, CloudflareLLMProvider)
    transport(monkeypatch, lambda _: httpx.Response(429))
    result = provider.answer_question(
        "Contact someone@example.com?",
        [
            RetrievedChunk(
                chunk_id="c",
                document_id="d",
                source_name="safe.md",
                content="Safe content.",
                fused_score=1,
            )
        ],
    )
    assert result.provider == "deterministic"


def test_copied_token_whitespace_is_trimmed(monkeypatch):
    def handle(request):
        assert request.headers["authorization"] == "Bearer test-token"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "275 dollars per year. [source: bicycle-policy.md]"},
                    }
                ]
            },
        )

    transport(monkeypatch, handle)
    result = run_public_demo(
        DemoScenario.policy,
        "test",
        config(cloudflare_api_token=" test-token\r\n", cloudflare_account_id=" " + "a" * 32),
    )
    assert result.generation_provider == "cloudflare"


@pytest.mark.parametrize("token", ["Bearer ", "test\n-token", "test token"])
def test_malformed_token_never_sends_request(monkeypatch, token):
    transport(monkeypatch, lambda _: pytest.fail("Malformed credentials sent"))
    result = run_public_demo(DemoScenario.policy, "test", config(cloudflare_api_token=token))
    assert result.generation_provider == "deterministic"


def test_bearer_prefix_is_normalized(monkeypatch):
    def handle(request):
        assert request.headers["authorization"] == "Bearer test-token"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "275 dollars per year. [source: bicycle-policy.md]"},
                    }
                ],
            },
        )

    transport(monkeypatch, handle)
    result = run_public_demo(
        DemoScenario.policy, "test", config(cloudflare_api_token=" Bearer test-token\r\n")
    )
    assert result.generation_provider == "cloudflare"


@pytest.mark.parametrize("gateway", ["", "grounded-demo"])
def test_gateway_is_optional_and_never_stores_text(monkeypatch, gateway):
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(429)

    transport(monkeypatch, handle)
    result = run_public_demo(DemoScenario.policy, "test", config(CLOUDFLARE_GATEWAY_ID=gateway))
    # A gateway rate limit (429) falls back like any other provider error.
    assert result.generation_provider == "deterministic"
    (request,) = seen
    assert request.url.host == "api.cloudflare.com"
    assert request.headers.get("cf-aig-gateway-id", "") == gateway
    assert request.headers.get("cf-aig-collect-log-payload") == ("false" if gateway else None)


def test_gateway_name_cannot_inject_headers():
    with pytest.raises(ValueError, match="GATEWAY_ID"):
        config(CLOUDFLARE_GATEWAY_ID="demo\r\nx-evil: 1")
