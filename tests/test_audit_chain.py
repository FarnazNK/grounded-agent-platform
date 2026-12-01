from __future__ import annotations

import json
import logging
import threading

import pytest

from rag_agent import audit
from rag_agent.audit import AuditChain, audit_event, reset_audit_chain, verify_audit_chain

KEY = "k3y-for-tests-0123456789abcdefghijklmnop"


@pytest.fixture(autouse=True)
def _fresh_chain():
    reset_audit_chain()
    yield
    audit._chain = None


def _emit(caplog, count: int, key: str | None = None) -> list[dict]:
    reset_audit_chain(key)
    with caplog.at_level(logging.INFO, logger="rag_agent.audit"):
        for index in range(count):
            audit_event(
                "doc.upload",
                outcome="success",
                actor_id=f"user-{index}",
                workspace_id="ws-1",
                resource_id=f"doc-{index}",
                filename="a.md",
            )
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "rag_agent.audit"
    ]


def test_untouched_chain_verifies(caplog):
    events = _emit(caplog, 5)

    report = verify_audit_chain(events)

    assert report.ok, report.problems
    assert (report.events, report.chains) == (5, 1)
    assert [event["seq"] for event in events] == [0, 1, 2, 3, 4]
    assert events[0]["prev_hash"] == audit.GENESIS_HASH
    assert all(events[i]["prev_hash"] == events[i - 1]["hash"] for i in range(1, 5))


def test_edited_event_is_detected(caplog):
    events = _emit(caplog, 4)
    events[2]["outcome"] = "denied"

    report = verify_audit_chain(events)

    assert not report.ok
    assert "edited" in report.problems[0]


def test_deleted_event_is_detected(caplog):
    events = _emit(caplog, 4)
    del events[1]

    report = verify_audit_chain(events)

    assert any("missing or reordered" in problem for problem in report.problems)


def test_reordered_events_are_detected(caplog):
    events = _emit(caplog, 4)
    events[1], events[2] = events[2], events[1]

    assert not verify_audit_chain(events).ok


def test_rewritten_chain_without_key_is_not_detected_but_with_hmac_it_is(caplog):
    plain = _emit(caplog, 3)
    plain[1]["outcome"] = "denied"
    # An attacker without a key can recompute an unkeyed chain from the edit onward...
    for index in range(1, 3):
        plain[index]["prev_hash"] = plain[index - 1]["hash"]
        plain[index]["hash"] = audit.compute_event_hash(plain[index])
    assert verify_audit_chain(plain).ok

    # ...but not a keyed one.
    caplog.clear()
    keyed = _emit(caplog, 3, key=KEY)
    assert verify_audit_chain(keyed, key=KEY).ok
    keyed[1]["outcome"] = "denied"
    for index in range(1, 3):
        keyed[index]["prev_hash"] = keyed[index - 1]["hash"]
        keyed[index]["hash"] = audit.compute_event_hash(keyed[index], "attacker-guess")
    assert not verify_audit_chain(keyed, key=KEY).ok


def test_keyed_chain_needs_the_key_to_verify(caplog):
    events = _emit(caplog, 2, key=KEY)

    assert events[0]["hash_alg"] == "hmac-sha256"
    assert not verify_audit_chain(events).ok
    assert verify_audit_chain(events, key=KEY).ok


def test_chain_can_start_mid_stream_after_log_rotation(caplog):
    events = _emit(caplog, 6)

    assert verify_audit_chain(events[3:]).ok


def test_concurrent_events_form_one_consistent_chain():
    chain = AuditChain()
    sealed: list[dict] = []
    lock = threading.Lock()

    def worker() -> None:
        for _ in range(50):
            event = chain.seal({"action": "x", "outcome": "success", "details": {}})
            with lock:
                sealed.append(event)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    sealed.sort(key=lambda event: event["seq"])
    for event in sealed:
        event["audit"] = True
    assert [event["seq"] for event in sealed] == list(range(400))
    assert verify_audit_chain(sealed).ok


def test_verify_script_reports_tampering(tmp_path, caplog, capsys):
    from scripts.verify_audit_log import main

    events = _emit(caplog, 3)
    log = tmp_path / "app.log"
    log.write_text(
        "not json\n" + "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )
    assert main([str(log)]) == 0

    events[0]["workspace_id"] = "ws-2"
    log.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    assert main([str(log)]) == 1
    assert "TAMPERED" in capsys.readouterr().out


def test_short_audit_hmac_key_is_rejected():
    from rag_agent.config import Settings

    with pytest.raises(ValueError, match="APP_AUDIT_HMAC_KEY"):
        Settings(audit_hmac_key="short")
