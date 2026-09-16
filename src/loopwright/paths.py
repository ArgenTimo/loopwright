"""Repository-root discovery and canonical directory layout (ARCHITECTURE §5, §11.2).

The root is resolved once per process: ``LW_ROOT`` env var wins, otherwise walk up from the
current working directory looking for ``loopwright.toml`` (runtime LLM calls run with
``cwd=jobs/<id>/`` and must still find the root), otherwise the cwd.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT_MARKERS = ("loopwright.toml", "pyproject.toml")


def find_root(start: Path | None = None) -> Path:
    env = os.environ.get("LW_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if any((candidate / m).is_file() for m in ROOT_MARKERS):
            return candidate
    return cur


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def config_file(self) -> Path:
        return self.root / "loopwright.toml"

    @property
    def jobs(self) -> Path:
        return self.root / "jobs"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def db(self) -> Path:
        return self.data / "loopwright.db"

    @property
    def assets(self) -> Path:
        return self.root / "assets"

    @property
    def assets_audio(self) -> Path:
        return self.assets / "audio"

    @property
    def assets_sprites(self) -> Path:
        return self.assets / "sprites"

    @property
    def manifest(self) -> Path:
        return self.assets_audio / "manifest.jsonl"

    @property
    def examples(self) -> Path:
        return self.root / "examples"

    @property
    def prompts(self) -> Path:
        return self.root / "prompts"

    @property
    def docs(self) -> Path:
        return self.root / "docs"

    def job_dir(self, job_id: str) -> Path:
        return self.jobs / job_id

    def ensure_dirs(self) -> None:
        for d in (self.jobs, self.data, self.assets_audio, self.assets_sprites):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=8)
def _paths_for(root: Path) -> Paths:
    return Paths(root)


def get_paths(root: Path | None = None) -> Paths:
    return _paths_for(find_root(root) if root is None else Path(root).resolve())
