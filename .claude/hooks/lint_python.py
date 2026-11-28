#!/usr/bin/env python3
"""PostToolUse hook: format and lint each Python file right after the agent edits it.

Runs `ruff format` then `ruff check --fix` on the edited file. If problems remain,
exits with status 2 so Claude Code shows them to the agent, which fixes them in
the same turn instead of leaving them for CI. Non-Python files, missing ruff and
malformed input are ignored: a hook must never block normal work.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys


def ruff_command() -> list[str] | None:
    exe = shutil.which("ruff")
    if exe:
        return [exe]
    try:
        subprocess.run(
            [sys.executable, "-m", "ruff", "--version"], capture_output=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [sys.executable, "-m", "ruff"]


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    if not isinstance(event, dict):
        return 0
    path = (event.get("tool_input") or {}).get("file_path")
    if not isinstance(path, str) or not path.endswith(".py") or not os.path.isfile(path):
        return 0
    ruff = ruff_command()
    if ruff is None:
        return 0
    cwd = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or None
    run = {"capture_output": True, "text": True, "timeout": 60, "cwd": cwd}
    subprocess.run([*ruff, "format", path], **run)  # best effort; check below reports
    result = subprocess.run([*ruff, "check", "--fix", path], **run)
    if result.returncode != 0:
        details = result.stdout.strip()
        print(f"ruff found problems in {path}; fix them now:\n{details}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
