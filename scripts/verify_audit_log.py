"""Verify the hash chains in an audit log.

Usage:
    python scripts/verify_audit_log.py app.log [more.log ...]
    APP_AUDIT_HMAC_KEY=... python scripts/verify_audit_log.py app.log

Reads JSON log lines (non-JSON and non-audit lines are ignored) in file order and exits 1 if
any event was edited, removed, inserted or reordered.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from rag_agent.audit import verify_audit_chain


def _events(paths: list[Path]) -> Iterator[dict]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("audit") is True:
                    yield event


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args(argv)

    report = verify_audit_chain(_events(args.logs), key=os.environ.get("APP_AUDIT_HMAC_KEY"))
    for problem in report.problems:
        print(f"FAIL {problem}")
    status = "OK" if report.ok else "TAMPERED"
    print(f"{status}: {report.events} events in {report.chains} chain(s)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
