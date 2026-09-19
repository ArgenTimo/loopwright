"""Fixtures for the LLM bridge tests: the fake `claude` CLI on PATH."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.fakes.claude_fixture import FakeClaude, install_fake_claude


@pytest.fixture
def fake_claude(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeClaude:
    state = install_fake_claude(tmp_path, monkeypatch)
    return FakeClaude(state, monkeypatch)
