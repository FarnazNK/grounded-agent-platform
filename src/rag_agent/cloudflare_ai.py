"""Bounded Workers AI inference, optionally through AI Gateway; no retries or paid fallback."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import httpx

MODEL = "@cf/mistralai/mistral-small-3.1-24b-instruct"
MAX_INPUT_CHARS = 12000
MAX_OUTPUT_TOKENS = 384
logger = logging.getLogger(__name__)


class WorkersAIUnavailable(Exception):
    """A missing free-plan opt-in, invalid response or unavailable service."""


@dataclass(frozen=True)
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def chat(
    *,
    account_id: str,
    token: str,
    free_only: bool,
    system: str,
    user: str,
    timeout: float = 15.0,
    gateway_id: str = "",
) -> ChatResult:
    """Make at most one fixed-model request; never send credentials to another host."""
    token = token.strip()
    # Copying the authorization value from a REST example may include a Bearer prefix.
    if token.lower() == "bearer":
        token = ""
    elif token.lower().startswith("bearer "):
        token = token[7:].strip()
    account_id = account_id.strip()
    reason = None
    if not free_only:
        reason = "free_only_not_enabled"
    elif not re.fullmatch(r"[a-fA-F0-9]{32}", account_id):
        reason = "invalid_account_id"
    elif not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        reason = "missing_or_malformed_token"
    elif len(system) + len(user) > MAX_INPUT_CHARS:
        reason = "input_budget_exceeded"
    if reason is not None:
        logger.warning("Workers AI request skipped: reason=%s", reason)
        raise WorkersAIUnavailable("Workers AI is disabled or input exceeds the budget.")
    headers = {"Authorization": f"Bearer {token}"}
    if gateway_id:
        headers["cf-aig-gateway-id"] = gateway_id
        # Gateways store prompts and answers by default. Keep token counts and status only.
        headers["cf-aig-collect-log-payload"] = "false"
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
    start = time.perf_counter()
    try:
        with httpx.Client(
            timeout=min(15.0, timeout), follow_redirects=False, trust_env=False
        ) as client:
            response = client.post(
                url,
                headers=headers,
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "max_tokens": MAX_OUTPUT_TOKENS,
                    "temperature": 0,
                    "stream": False,
                },
            )
            response.raise_for_status()
            payload = response.json()
        choice = payload["choices"][0]
        text = choice["message"]["content"]
        if choice.get("finish_reason") != "stop" or not isinstance(text, str):
            raise ValueError("Incomplete model response")
        text = text.strip()
        if not text or len(text) > 8000:
            raise ValueError("Invalid model response")
        usage = payload.get("usage") or {}
        prompt_tokens = max(0, int(usage.get("prompt_tokens", 0)))
        completion_tokens = max(0, int(usage.get("completion_tokens", 0)))
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        logger.warning("Workers AI unavailable: type=%s status=%s", type(exc).__name__, status)
        # Do not log provider response bodies, headers, prompts or account IDs.
        raise WorkersAIUnavailable("Workers AI request unavailable.") from exc
    logger.info("Workers AI response received: status=200")
    return ChatResult(text, prompt_tokens, completion_tokens, (time.perf_counter() - start) * 1000)
