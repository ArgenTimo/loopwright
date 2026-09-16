"""Picklable description of how to (re)build a scene in another process.

Render workers (§7.8) and cross-process determinism checks (V5) receive a ``SceneSource`` and
call ``build()`` once per process. Two flavours:

* ``SceneSource.job(job_dir)`` — ``spec.json`` + ``scene/scene.py`` in a job or example dir.
* ``SceneSource.factory("pkg.module:function", spec_json, **kwargs)`` — a callable returning
  ``list[SceneItem]`` given ``(spec, sc)``; used by tests and effect contract checks.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loopwright.engine.compositor import Scene
from loopwright.engine.scene_loader import build_scene, build_scene_from_items, make_scene_ctx
from loopwright.schema.spec import SceneSpec


@dataclass(frozen=True)
class SceneSource:
    kind: str  # "job" | "factory"
    job_dir: str | None = None
    factory: str | None = None  # "module:attr"
    spec_json: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    sprites_dir: str | None = None

    @classmethod
    def job(cls, job_dir: Path | str, sprites_dir: Path | None = None) -> SceneSource:
        return cls(
            "job",
            job_dir=str(Path(job_dir).resolve()),
            sprites_dir=str(sprites_dir) if sprites_dir else None,
        )

    @classmethod
    def from_factory(
        cls,
        factory: str,
        spec: SceneSpec,
        sprites_dir: Path | None = None,
        **kwargs: Any,
    ) -> SceneSource:
        return cls(
            "factory",
            factory=factory,
            spec_json=json.dumps(spec.model_dump(mode="json")),
            kwargs=dict(kwargs),
            sprites_dir=str(sprites_dir) if sprites_dir else None,
        )

    def spec(self) -> SceneSpec:
        if self.kind == "job":
            assert self.job_dir is not None
            return SceneSpec.load(Path(self.job_dir) / "spec.json")
        assert self.spec_json is not None
        return SceneSpec.model_validate_json(self.spec_json)

    def build(self) -> Scene:
        sd = Path(self.sprites_dir) if self.sprites_dir else None
        if self.kind == "job":
            assert self.job_dir is not None
            return build_scene(self.spec(), Path(self.job_dir) / "scene", sd)
        assert self.factory is not None
        mod_name, _, attr = self.factory.partition(":")
        fn = getattr(importlib.import_module(mod_name), attr)
        spec = self.spec()
        sc = make_scene_ctx(spec, sd)
        items = list(fn(spec, sc, **self.kwargs))
        return build_scene_from_items(spec, items, sd)
