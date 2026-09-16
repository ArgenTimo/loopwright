"""Shared fixtures. Every test gets an isolated Loopwright root (LW_ROOT) with its own SQLite DB."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def lw_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    (root / "loopwright.toml").write_text("")
    monkeypatch.setenv("LW_ROOT", str(root))
    from loopwright import paths

    paths._paths_for.cache_clear()
    return root


@pytest.fixture
def db(lw_root: Path):
    from loopwright.pipeline.db import Database

    d = Database()
    yield d
    d.close()


@pytest.fixture
def cli_runner():
    from typer.testing import CliRunner

    return CliRunner()


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Rewrite golden keyframe PNGs instead of comparing (state the visual change in the commit).",
    )


@pytest.fixture
def update_golden(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--update-golden"))


def pytest_configure(config: pytest.Config) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
