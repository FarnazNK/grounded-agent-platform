"""Tests for the Claude Code project setup in .claude/ (hooks, subagents, skills)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLAUDE = ROOT / ".claude"


def run_hook(name: str, event: dict | str, project_dir: Path) -> subprocess.CompletedProcess:
    payload = event if isinstance(event, str) else json.dumps(event)
    return subprocess.run(
        [sys.executable, str(CLAUDE / "hooks" / name)],
        input=payload,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "CLAUDE_PROJECT_DIR": str(project_dir)},
    )


def edit(path: Path | str) -> dict:
    return {"tool_name": "Edit", "tool_input": {"file_path": str(path)}}


# ------------------------------------------------------------------ settings


def test_settings_hooks_point_at_existing_scripts():
    settings = json.loads((CLAUDE / "settings.json").read_text())
    commands = [
        hook["command"]
        for groups in settings["hooks"].values()
        for group in groups
        for hook in group["hooks"]
    ]
    assert commands
    for command in commands:
        script = re.search(r"\.claude/hooks/[\w.-]+", command)
        assert script, command
        assert (ROOT / script.group(0)).is_file(), command


def test_secrets_are_denied_to_the_agent():
    deny = json.loads((CLAUDE / "settings.json").read_text())["permissions"]["deny"]
    assert "Read(./.env)" in deny


# ------------------------------------------------------------------ protect_paths


@pytest.mark.parametrize(
    "path",
    [".env", ".env.production", "config/.env.local", "certs/server.pem", "deploy/id.key"],
)
def test_protect_paths_blocks_secrets(tmp_path, path):
    result = run_hook("protect_paths.py", edit(tmp_path / path), tmp_path)
    assert result.returncode == 2
    assert "Blocked edit" in result.stderr


@pytest.mark.parametrize(
    "path", [".env.example", "src/rag_agent/service.py", "README.md", "alembic/env.py"]
)
def test_protect_paths_allows_normal_files(tmp_path, path):
    assert run_hook("protect_paths.py", edit(tmp_path / path), tmp_path).returncode == 0


def test_existing_migrations_are_protected_but_new_ones_are_allowed(tmp_path):
    versions = tmp_path / "alembic" / "versions"
    versions.mkdir(parents=True)
    existing = versions / "0001_initial.py"
    existing.write_text("# already applied\n")

    blocked = run_hook("protect_paths.py", edit(existing), tmp_path)
    assert blocked.returncode == 2
    assert "Add a new migration" in blocked.stderr

    new = versions / "0002_add_index.py"
    assert run_hook("protect_paths.py", edit(new), tmp_path).returncode == 0


@pytest.mark.parametrize("payload", ["not json", "[]", "{}", '{"tool_input": {"file_path": 3}}'])
def test_protect_paths_never_blocks_on_bad_input(tmp_path, payload):
    assert run_hook("protect_paths.py", payload, tmp_path).returncode == 0


# ------------------------------------------------------------------ lint_python

needs_ruff = pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff not installed")


@needs_ruff
def test_lint_hook_formats_clean_files(tmp_path):
    source = tmp_path / "ok.py"
    source.write_text("x = {'a':1}\n")
    assert run_hook("lint_python.py", edit(source), tmp_path).returncode == 0
    assert source.read_text() == 'x = {"a": 1}\n'


@needs_ruff
def test_lint_hook_reports_unfixable_errors_to_the_agent(tmp_path):
    source = tmp_path / "bad.py"
    source.write_text("def f():\n    return undefined_name\n")
    result = run_hook("lint_python.py", edit(source), tmp_path)
    assert result.returncode == 2
    assert "undefined_name" in result.stderr


def test_lint_hook_ignores_other_files(tmp_path):
    other = tmp_path / "notes.md"
    other.write_text("# notes\n")
    assert run_hook("lint_python.py", edit(other), tmp_path).returncode == 0
    assert run_hook("lint_python.py", "not json", tmp_path).returncode == 0


# ------------------------------------------------------------------ agents and skills


def frontmatter(path: Path) -> dict:
    match = re.match(r"^---\n(.*?)\n---\n", path.read_text(), re.S)
    assert match, f"{path} has no YAML frontmatter"
    data = yaml.safe_load(match.group(1))
    assert isinstance(data, dict)
    return data


@pytest.mark.parametrize("path", sorted((CLAUDE / "agents").glob("*.md")), ids=lambda p: p.stem)
def test_subagents_are_well_formed_and_read_only(path):
    meta = frontmatter(path)
    assert meta["name"] == path.stem
    assert len(meta["description"]) > 40
    tools = {tool.strip() for tool in meta["tools"].split(",")}
    assert not tools & {"Edit", "Write", "MultiEdit", "NotebookEdit"}, "reviewers must not edit"


@pytest.mark.parametrize(
    "path", sorted((CLAUDE / "skills").glob("*/SKILL.md")), ids=lambda p: p.parent.name
)
def test_skills_are_well_formed(path):
    meta = frontmatter(path)
    assert meta["name"] == path.parent.name
    assert len(meta["description"]) > 40


def test_claude_md_mentions_every_subagent_and_skill():
    text = (ROOT / "CLAUDE.md").read_text()
    for agent in (CLAUDE / "agents").glob("*.md"):
        assert f"`{agent.stem}`" in text
    for skill in (CLAUDE / "skills").glob("*/SKILL.md"):
        assert f"`{skill.parent.name}`" in text
