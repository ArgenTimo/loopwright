"""Scene loading from a job dir and picklable SceneSource round trips (ARCHITECTURE §7.3, §7.8)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from tests.helpers import make_spec, simple_items

from loopwright.engine import Layer, Stack
from loopwright.engine.scene_loader import (
    build_scene,
    build_scene_from_items,
    import_scene_module,
    load_job_scene,
    make_scene_ctx,
)
from loopwright.engine.source import SceneSource
from loopwright.schema.spec import SceneSpec

EFFECTS_LOCAL = '''\
"""Job-local layer: a solid box whose height is read from a module constant."""
import numpy as np
from loopwright.engine import FrameCtx, Layer, SceneCtx, Stack
from loopwright.engine import periodic as P

BOX_H = {box_h}


class Box(Layer):
    def __init__(self, name="box", stack=Stack.EXTERIOR_MID):
        super().__init__(name, stack)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.color = sc.palette.color("star", -1)

    def draw(self, fc: FrameCtx) -> np.ndarray:
        self.buf[:] = 0.0
        # x = 100 at φ=0 (inside the test aperture), scrolls one full width per loop
        x = (100 + P.scroll(fc.phase, fc.w, 1)) % fc.w
        self.buf[40 : 40 + BOX_H, x : x + 6, :3] = self.color
        self.buf[40 : 40 + BOX_H, x : x + 6, 3] = 1.0
        return self.buf
'''

SCENE = """\
from effects_local import Box, BOX_H
from loopwright.engine import Stack
from tests.helpers import GradientLayer, DarkenPost


def build(spec, sc):
    assert spec.n == sc.n
    return [GradientLayer("bg"), Box("box"), DarkenPost("darken", amount=0.0)]
"""


def _write_job(job_dir: Path, spec: SceneSpec, box_h: int = 10) -> Path:
    (job_dir / "scene").mkdir(parents=True)
    (job_dir / "spec.json").write_text(spec.dump())
    (job_dir / "scene" / "effects_local.py").write_text(EFFECTS_LOCAL.format(box_h=box_h))
    (job_dir / "scene" / "scene.py").write_text(SCENE)
    return job_dir


def test_make_scene_ctx_uses_spec_values(tmp_path: Path) -> None:
    spec = make_spec(seed=77)
    sc = make_scene_ctx(spec, tmp_path)
    assert (sc.w, sc.h, sc.fps, sc.n, sc.seed) == (320, 180, 8, 480, 77)
    assert sc.aperture.shape == "rounded_rect" and sc.aperture.bbox == (30, 12, 300, 150)
    assert sc.aperture.corner_radius == 12
    assert sc.palette.ramp_names == list(spec.palette.ramps) and sc.palette.name == "test"
    assert sc.sprites.directory == tmp_path and sc.sprites.palette is sc.palette
    assert sc.loop_seconds == 60.0


def _star_rows(scene) -> int:
    """Number of rows at φ=0 containing the box color (#eef0ff, the star ramp's light end)."""
    f = scene.frame(0)
    star = scene.sc.palette.colors_u8[scene.sc.palette.index_of("#eef0ff")]
    return int((f == star).all(-1).any(1).sum())


def test_build_scene_from_job_dir(tmp_path: Path) -> None:
    spec = make_spec(render={"dither_strength": 0.0})
    job = _write_job(tmp_path / "job1", spec)
    scene = build_scene(spec, job / "scene", tmp_path / "sprites")
    assert [ly.name for ly in scene.layers] == ["bg", "box"]
    assert [p.name for p in scene.posts] == ["darken"]
    assert type(scene.layer_by_name("box")).__name__ == "Box"
    f = scene.frame(3)
    assert f.dtype == np.uint8 and f.shape == (180, 320, 3)
    assert scene.sc.palette.is_palette_only(f)
    # the job-local layer really draws: exactly BOX_H rows carry the box color at φ=0
    assert _star_rows(scene) == 10


def test_load_job_scene_reads_spec_json(tmp_path: Path) -> None:
    spec = make_spec(seed=5)
    job = _write_job(tmp_path / "job2", spec)
    scene = load_job_scene(job)
    assert scene.spec == spec and scene.sc.seed == 5
    assert isinstance(scene.layer_by_name("bg"), Layer)


def test_missing_build_raises(tmp_path: Path) -> None:
    d = tmp_path / "scene"
    d.mkdir()
    (d / "scene.py").write_text("x = 1\n")
    with pytest.raises(AttributeError, match="build"):
        build_scene(make_spec(), d, tmp_path)


def test_missing_scene_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_scene(make_spec(), tmp_path, tmp_path)


def test_import_scene_module_is_isolated_per_directory(tmp_path: Path) -> None:
    for i in (1, 2):
        d = tmp_path / f"scene{i}"
        d.mkdir()
        (d / "scene.py").write_text(f"VALUE = {i}\n")
    m1 = import_scene_module(tmp_path / "scene1")
    m2 = import_scene_module(tmp_path / "scene2")
    assert m1.VALUE == 1 and m2.VALUE == 2
    assert m1.__name__ != m2.__name__


def test_two_jobs_each_get_their_own_effects_local(tmp_path: Path) -> None:
    """Building two jobs in one process must not leak job A's ``effects_local`` into job B.

    Known to FAIL: ``import_scene_module`` puts every scene dir on ``sys.path`` and ``scene.py``
    does a plain ``import effects_local``, which Python caches in ``sys.modules`` — the second
    job silently reuses the first job's module.
    """
    spec = make_spec(render={"dither_strength": 0.0})
    a = build_scene(spec, _write_job(tmp_path / "a", spec, box_h=10) / "scene", tmp_path)
    b = build_scene(spec, _write_job(tmp_path / "b", spec, box_h=30) / "scene", tmp_path)
    assert _star_rows(a) == 10
    assert _star_rows(b) == 30, "job b rendered with job a's effects_local"


# ------------------------------------------------------------------------------- SceneSource
def test_source_job_pickle_round_trip_matches_direct_build(tmp_path: Path) -> None:
    spec = make_spec()
    job = _write_job(tmp_path / "job3", spec)
    src = SceneSource.job(job, tmp_path / "sprites")
    assert src.kind == "job" and src.job_dir == str(job.resolve())
    assert src.spec() == spec
    clone = pickle.loads(pickle.dumps(src))
    assert clone == src
    direct = build_scene(spec, job / "scene", tmp_path / "sprites")
    built = clone.build()
    for f in (0, 7, 479):
        assert built.frame(f).tobytes() == direct.frame(f).tobytes()


def test_source_factory_pickle_round_trip_matches_direct_build(tmp_path: Path) -> None:
    spec = make_spec(seed=42)
    src = SceneSource.from_factory("tests.helpers:simple_items", spec, sprites_dir=tmp_path)
    assert src.kind == "factory" and src.factory == "tests.helpers:simple_items"
    assert src.spec() == spec
    clone = pickle.loads(pickle.dumps(src))
    built = clone.build()
    direct = build_scene_from_items(
        spec, simple_items(spec, make_scene_ctx(spec, tmp_path)), tmp_path
    )
    assert [it.name for it in built.items] == ["bg", "dot", "frame", "darken"]
    for f in (0, 123, 479):
        assert built.frame(f).tobytes() == direct.frame(f).tobytes()


def test_source_factory_forwards_kwargs(tmp_path: Path) -> None:
    src = SceneSource.from_factory(
        "tests.engine.test_scene_loader:_items_with_stack", make_spec(), stack="INTERIOR"
    )
    scene = pickle.loads(pickle.dumps(src)).build()
    assert scene.layer_by_name("bg").stack == Stack.INTERIOR


def _items_with_stack(spec, sc, stack: str):
    from tests.helpers import GradientLayer

    return [GradientLayer("bg", Stack[stack])]
