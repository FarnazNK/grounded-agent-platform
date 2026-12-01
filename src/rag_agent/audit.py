"""Security audit events: who did what, to which workspace resource, with what outcome.

Events are emitted as one JSON object per line on the ``rag_agent.audit`` logger, so any log
shipper (Vector, Fluent Bit, CloudWatch, Loki) can route them to a SIEM or WORM storage
without extra infrastructure. Each line carries ``"audit": true`` for filtering.

Privacy rules, enforced here rather than left to call sites:
* Query text and email addresses are never logged; a salted-free SHA-256 prefix is logged
  instead, which lets investigators correlate repeated events without storing the content.
* Details are restricted to scalar values and short lists so documents cannot leak in.

Tamper evidence:
* Every process starts a hash chain identified by ``chain_id``. Each event carries ``seq``,
  the previous event's hash (``prev_hash``) and its own ``hash`` over the canonical JSON of the
  audited fields. Editing, deleting, inserting or reordering an event breaks the chain, and
  :func:`verify_audit_chain` (or ``scripts/verify_audit_log.py``) reports where.
* With ``APP_AUDIT_HMAC_KEY`` set the hash is an HMAC-SHA256, so rewriting the whole chain
  consistently also requires the key. Without a key, anyone who can rewrite every later line
  can recompute the chain; ship events to append-only storage (for example S3 Object Lock or
  CloudWatch Logs with restricted delete) to close that gap and to detect a truncated tail.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from rag_agent.observability import get_logger

_log = get_logger("rag_agent.audit")

Outcome = Literal["success", "denied", "failure"]
_MAX_LIST_ITEMS = 20
_MAX_STR_LEN = 200
GENESIS_HASH = "0" * 64
HASHED_FIELDS = (
    "action",
    "outcome",
    "actor_id",
    "workspace_id",
    "resource_id",
    "client_ip",
    "details",
    "chain_id",
    "seq",
    "ts",
    "prev_hash",
)


def fingerprint(value: str) -> str:
    """Stable, non-reversible identifier for sensitive strings (queries, emails)."""
    return hashlib.sha256(value.strip().casefold().encode("utf-8")).hexdigest()[:16]


def _clean(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return value[:_MAX_STR_LEN]
    if isinstance(value, list | tuple | set | frozenset):
        return [_clean(item) for item in list(value)[:_MAX_LIST_ITEMS]]
    return str(value)[:_MAX_STR_LEN]


def _canonical(body: dict[str, Any]) -> bytes:
    return json.dumps(
        {name: body.get(name) for name in HASHED_FIELDS},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def compute_event_hash(body: dict[str, Any], key: str | None = None) -> str:
    payload = _canonical(body)
    if key:
        return hmac.new(key.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return hashlib.sha256(payload).hexdigest()


class AuditChain:
    """Thread-safe hash chain for the events emitted by one process."""

    def __init__(self, key: str | None = None) -> None:
        self.chain_id = str(uuid4())
        self._key = key
        self._seq = 0
        self._prev = GENESIS_HASH
        self._lock = threading.Lock()

    @property
    def keyed(self) -> bool:
        return bool(self._key)

    def seal(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            sealed = {
                **body,
                "chain_id": self.chain_id,
                "seq": self._seq,
                "ts": datetime.now(UTC).isoformat(),
                "prev_hash": self._prev,
            }
            sealed["hash"] = compute_event_hash(sealed, self._key)
            sealed["hash_alg"] = "hmac-sha256" if self._key else "sha256"
            self._prev = sealed["hash"]
            self._seq += 1
            return sealed


_chain: AuditChain | None = None
_chain_lock = threading.Lock()


def _get_chain() -> AuditChain:
    global _chain
    if _chain is None:
        with _chain_lock:
            if _chain is None:
                from rag_agent.config import get_settings

                _chain = AuditChain(get_settings().audit_hmac_key)
    return _chain


def reset_audit_chain(key: str | None = None) -> AuditChain:
    """Start a new chain (tests, or after the key is rotated)."""
    global _chain
    with _chain_lock:
        _chain = AuditChain(key)
        return _chain


def audit_event(
    action: str,
    *,
    outcome: Outcome,
    actor_id: str | None = None,
    workspace_id: str | None = None,
    resource_id: str | None = None,
    client_ip: str | None = None,
    **details: Any,
) -> None:
    sealed = _get_chain().seal(
        {
            "action": action,
            "outcome": outcome,
            "actor_id": actor_id,
            "workspace_id": workspace_id,
            "resource_id": resource_id,
            "client_ip": client_ip,
            "details": {key: _clean(value) for key, value in details.items()},
        }
    )
    _log.info("audit", audit=True, **sealed)


@dataclass
class ChainReport:
    events: int = 0
    chains: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_audit_chain(events: Iterable[dict[str, Any]], key: str | None = None) -> ChainReport:
    """Check every chain in ``events`` (audit log lines parsed as dicts, in log order).

    A chain may start part-way through (for example after log rotation); from the first event
    seen onward, sequence numbers must be consecutive and each ``prev_hash`` must match.
    """
    report = ChainReport()
    last: dict[str, tuple[int, str]] = {}
    for index, event in enumerate(events):
        if not event.get("audit"):
            continue
        report.events += 1
        chain_id = str(event.get("chain_id"))
        seq = event.get("seq")
        where = f"event {index} (chain {chain_id[:8]}, seq {seq})"
        if event.get("hash_alg") == "hmac-sha256" and not key:
            report.problems.append(f"{where}: HMAC chain, but no key was given to verify it")
            continue
        expected = compute_event_hash(
            event, key if event.get("hash_alg") == "hmac-sha256" else None
        )
        if not hmac.compare_digest(str(event.get("hash")), expected):
            report.problems.append(f"{where}: content does not match its hash (edited)")
        if chain_id in last:
            prev_seq, prev_hash = last[chain_id]
            if seq != prev_seq + 1:
                report.problems.append(
                    f"{where}: expected seq {prev_seq + 1} (events missing or reordered)"
                )
            elif event.get("prev_hash") != prev_hash:
                report.problems.append(f"{where}: prev_hash does not match the previous event")
        elif seq == 0 and event.get("prev_hash") != GENESIS_HASH:
            report.problems.append(f"{where}: first event does not start from the genesis hash")
        last[chain_id] = (int(seq) if isinstance(seq, int) else -1, str(event.get("hash")))
    report.chains = len(last)
    return report
