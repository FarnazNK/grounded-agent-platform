from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "http_concurrency", Path("benchmarks/load/run_http_concurrency.py")
)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://localhost.example.com:8000",
        "http://user@localhost:8000",
        "http://localhost:8000/path",
    ],
)
def test_rejects_nonlocal_targets(url):
    with pytest.raises(ValueError):
        bench.validate_base_url(url)


@pytest.mark.parametrize(
    ("status", "result", "expected"),
    [
        (429, {}, "http_429"),
        (200, {}, "invalid_response"),
        (200, {"refusal": True, "cached": False}, "unexpected_refusal"),
        (
            200,
            {"refusal": False, "grounded": False, "citations": [], "cached": False},
            "ungrounded",
        ),
        (
            200,
            {"refusal": False, "grounded": True, "citations": ["policy.md"], "cached": True},
            "ok",
        ),
    ],
)
def test_response_outcomes(status, result, expected):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json={"result": result})
    )
    with httpx.Client(base_url="http://localhost:8000", transport=transport) as client:
        sample = bench.request_once(client, "workspace", "question")
    assert sample.outcome == expected


def test_stage_reports_failures_and_success_latency_separately():
    samples = [bench.Sample(10.0, "ok", True), bench.Sample(100.0, "http_429")]
    report = bench.summarize(samples, 1.0, 2)
    assert report["failure_rate"] == 0.5
    assert report["successful_rps"] == 1.0
    assert report["success_p95_ms"] == 10.0
    assert report["all_p95_ms"] == 100.0
    assert report["cache_hits"] == 1


def test_all_failures_have_no_success_latency():
    report = bench.summarize([bench.Sample(100.0, "transport_error")], 1.0, 1)
    assert report["success_p95_ms"] is None
    assert report["failure_rate"] == 1.0
