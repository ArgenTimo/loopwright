"""Build a ``Scene`` from a spec and a scene code directory (ARCHITECTURE §7.3 entrypoint)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from loopwright.engine.compositor import Scene, setup_items
from loopwright.engine.ctx import ApertureMask, SceneCtx, stable_hash
from loopwright.engine.layer import SceneItem
from loopwright.engine.palette import Palette
from loopwright.engine.sprite import SpriteBank
from loopwright.paths import get_paths
from loopwright.schema.spec import SceneSpec


def make_scene_ctx(spec: SceneSpec, sprites_dir: Path | None = None) -> SceneCtx:
    pal = Palette.from_spec(spec.palette)
    ap = ApertureMask.build(
        spec.render.base_w,
        spec.render.base_h,
        spec.aperture.shape,
        spec.aperture.bbox,
        spec.aperture.corner_radius,
    )
    bank = SpriteBank(pal, sprites_dir if sprites_dir is not None else get_paths().assets_sprites)
    return SceneCtx(
        w=spec.render.base_w,
        h=spec.render.base_h,
        fps=spec.render.fps,
        n=spec.n,
        seed=spec.seed,
        palette=pal,
        aperture=ap,
        sprites=bank,
    )


def import_scene_module(scene_dir: Path, module: str = "scene") -> ModuleType:
    """Import ``<scene_dir>/<module>.py`` under a unique per-directory name.

    ``effects_local`` (if present next to it) is loaded under a unique name too and exposed to
    the scene module as ``effects_local`` so two jobs in one process never share it.
    """
    scene_dir = Path(scene_dir).resolve()
    importlib.invalidate_caches()
    tag = f"{stable_hash(str(scene_dir)) & 0xFFFFFFFF:08x}"
    local_path = scene_dir / "effects_local.py"
    local_mod: ModuleType | None = None
    if local_path.is_file() and module != "effects_local":
        local_mod = _load_file(local_path, f"lw_scene_{tag}_effects_local")
    path = scene_dir / f"{module}.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    saved = sys.modules.get("effects_local")
    try:
        if local_mod is not None:
            sys.modules["effects_local"] = local_mod
        mod = _load_file(path, f"lw_scene_{tag}_{module}")
    finally:
        if saved is not None:
            sys.modules["effects_local"] = saved
        else:
            sys.modules.pop("effects_local", None)
    return mod


def _load_file(path: Path, key: str) -> ModuleType:
    spec_ = importlib.util.spec_from_file_location(key, path)
    assert spec_ is not None and spec_.loader is not None
    mod = importlib.util.module_from_spec(spec_)
    sys.modules[key] = mod
    old_bc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # never litter jobs/<id>/scene/__pycache__
    try:
        spec_.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old_bc
    return mod


def build_scene(spec: SceneSpec, scene_dir: Path, sprites_dir: Path | None = None) -> Scene:
    sc = make_scene_ctx(spec, sprites_dir)
    mod = import_scene_module(scene_dir, "scene")
    if not hasattr(mod, "build"):
        raise AttributeError("scene.py must define build(spec, sc)")
    items: list[SceneItem] = list(mod.build(spec, sc))
    setup_items(items, sc)
    return Scene(spec, sc, items)


def build_scene_from_items(
    spec: SceneSpec, items: list[SceneItem], sprites_dir: Path | None = None
) -> Scene:
    sc = make_scene_ctx(spec, sprites_dir)
    setup_items(items, sc)
    return Scene(spec, sc, items)


def load_job_scene(job_dir: Path) -> Scene:
    spec = SceneSpec.load(Path(job_dir) / "spec.json")
    return build_scene(spec, Path(job_dir) / "scene")
