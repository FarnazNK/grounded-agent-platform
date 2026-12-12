"""Measure authenticated HTTP query latency and correctness against a disposable local API."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

QUERIES = (
    "What is the PTO policy?",
    "How long is parental leave?",
    "What are the password rules?",
    "What does the travel policy require?",
)


@dataclass(frozen=True)
class Sample:
    elapsed_ms: float
    outcome: str
    cached: bool = False


def validate_base_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use a disposable loopback HTTP API, not a production service.")
    return url.rstrip("/")


def request_once(client: httpx.Client, workspace: str, query: str) -> Sample:
    start = time.perf_counter()
    outcome = "transport_error"
    cached = False
    try:
        response = client.post("/v1/query", json={"workspace_id": workspace, "query": query})
        if response.status_code != 200:
            outcome = f"http_{response.status_code}"
        else:
            result = response.json()["result"]
            # A successful HTTP status is not evidence of a successful grounded answer.
            if result["refusal"]:
                outcome = "unexpected_refusal"
            elif not result["grounded"] or not result["citations"]:
                outcome = "ungrounded"
            else:
                outcome = "ok"
            cached = bool(result["cached"])
    except httpx.HTTPError:
        pass
    except (KeyError, TypeError, ValueError):
        outcome = "invalid_response"
    return Sample((time.perf_counter() - start) * 1000, outcome, cached)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def summarize(samples: list[Sample], seconds: float, workers: int) -> dict:
    successes = [sample.elapsed_ms for sample in samples if sample.outcome == "ok"]
    return {
        "concurrency": workers,
        "attempted": len(samples),
        "successful": len(successes),
        "outcomes": dict(Counter(sample.outcome for sample in samples)),
        "cache_hits": sum(sample.cached for sample in samples),
        "failure_rate": 1 - len(successes) / len(samples),
        "successful_rps": len(successes) / seconds,
        "attempted_rps": len(samples) / seconds,
        "success_p50_ms": percentile(successes, 0.50),
        "success_p95_ms": percentile(successes, 0.95),
        "success_p99_ms": percentile(successes, 0.99),
        "all_p95_ms": percentile([sample.elapsed_ms for sample in samples], 0.95),
    }


def run_stage(client: httpx.Client, workspace: str, workers: int, requests: int) -> dict:
    start = time.perf_counter()

    def query_at(index: int) -> Sample:
        return request_once(client, workspace, QUERIES[index % len(QUERIES)])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        samples = list(executor.map(query_at, range(requests)))
    return summarize(samples, time.perf_counter() - start, workers)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--requests", type=int, default=80, help="Requests per stage")
    parser.add_argument("--max-failure-rate", type=float, default=0.0)
    parser.add_argument("--out", default="benchmarks/load/results/http-concurrency.json")
    args = parser.parse_args()
    if not all(1 <= count <= 32 for count in args.workers):
        parser.error("Worker counts must be between 1 and 32.")
    if not max(args.workers) <= args.requests <= 1000:
        parser.error("Requests must be at least the largest worker count and at most 1000.")
    if not 0 <= args.max_failure_rate <= 1:
        parser.error("Failure rate must be between 0 and 1.")
    try:
        base_url = validate_base_url(args.base_url)
    except ValueError as exc:
        parser.error(str(exc))
    token = os.environ.get("ACCESS_TOKEN")
    workspace = os.environ.get("WORKSPACE_ID")
    if not token or not workspace:
        parser.error("Set ACCESS_TOKEN and WORKSPACE_ID for the synthetic benchmark workspace.")

    with httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {token}"},
        timeout=35.0,
        trust_env=False,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=max(args.workers)),
    ) as client:
        stages = [
            run_stage(client, workspace, count, args.requests) for count in args.workers
        ]
    report = {
        "scenario": "authenticated local HTTP, synthetic corpus, repeated answerable questions",
        "cache_mode": "as configured by operator; actual cache hits reported",
        "latency_scope": "client wall-clock including HTTP; success percentiles exclude failures",
        "stages": stages,
    }
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(any(stage["failure_rate"] > args.max_failure_rate for stage in stages))


if __name__ == "__main__":
    raise SystemExit(main())
