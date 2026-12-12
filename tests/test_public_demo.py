from __future__ import annotations


def test_public_demo_uses_fixed_synthetic_questions(client):
    response = client.get("/v1/demo/policy", params={"workspace_id": "untrusted"})
    assert response.status_code == 200
    result = response.json()["result"]
    assert "275" in result["answer"]
    assert result["citations"] == ["bicycle-policy.md"]
    assert not result["refusal"]
    assert response.headers["cache-control"] == "no-store"


def test_public_demo_redacts_and_refuses(client):
    result = client.get("/v1/demo/privacy").json()["result"]
    assert "[REDACTED_EMAIL]" in result["answer"]
    assert "support@example.com" not in str(result)
    for scenario in ("unsupported", "injection"):
        result = client.get(f"/v1/demo/{scenario}").json()["result"]
        assert result["refusal"]
        assert not result["citations"]


def test_public_demo_does_not_accept_arbitrary_question(client):
    assert client.get("/v1/demo/unknown").status_code == 422
