"""Install the fake `claude` CLI on PATH for a test (plain functions, importable by any suite).

    state = install_fake_claude(tmp_path, monkeypatch)          # scenario "ok"
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "usage_limit")   # or FakeClaude(state).scenario(...)
    calls = read_calls(state)

Scenario semantics are documented in ``tests/fakes/fake_claude.py``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

FAKE_SCRIPT = Path(__file__).resolve().parent / "fake_claude.py"


def install_fake_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str = "ok"
) -> Path:
    """Put a ``claude`` executable (symlink to the fake) first on PATH; return the state dir."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(exist_ok=True)
    link = bin_dir / "claude"
    if not link.exists():
        link.symlink_to(FAKE_SCRIPT)
    state = tmp_path / "fake_claude_state"
    state.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_CLAUDE_STATE", str(state))
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", scenario)
    monkeypatch.delenv("FAKE_CLAUDE_DELAY_S", raising=False)
    return state


def read_calls(state: Path) -> list[dict[str, Any]]:
    path = state / "calls.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def set_scenario(state: Path, monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    """Switch the scenario list and rewind the queue cursor."""
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", scenario)
    (state / "cursor").unlink(missing_ok=True)


def pid_alive(pid: int) -> bool:
    """True while `pid` is a running (non-zombie) process."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


@dataclass
class FakeClaude:
    state: Path
    monkeypatch: pytest.MonkeyPatch

    def scenario(self, scenario: str) -> None:
        set_scenario(self.state, self.monkeypatch, scenario)

    def calls(self) -> list[dict[str, Any]]:
        return read_calls(self.state)

    def pid(self, name: str = "pid") -> int | None:
        path = self.state / name
        return int(path.read_text()) if path.is_file() else None
