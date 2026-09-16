"""Invariant checks shared by effect contract tests and visual checks (ARCHITECTURE §6, §12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.helpers import (
    BrokenClosureLayer,
    DarkenPost,
    GradientLayer,
    MovingDotLayer,
    make_spec,
    simple_items,
)

from loopwright.checks.contracts import (
    CheckResult,
    check_closure,
    check_determinism,
    check_perf,
    check_purity,
    check_shape,
    is_layer,
    render_frames_in_subprocess,
    scene_draw_ms,
    scene_layer_closure,
)
from loopwright.engine import FrameCtx, Layer, PostEffect, SceneCtx, Stack
from loopwright.engine.scene_loader import build_scene_from_items, make_scene_ctx
from loopwright.engine.source import SceneSource


class CounterLayer(Layer):
    """Violates I1: output depends on how many times draw() was called."""

    def __init__(self, name: str = "counter") -> None:
        super().__init__(name, Stack.EXTERIOR_MID)
        self.calls = 0

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def draw(self, fc: FrameCtx) -> np.ndarray:
        self.calls += 1
        self.buf[:] = 0.0
        self.buf[5, self.calls % fc.w] = 1.0
        return self.buf


class ShapeLayer(Layer):
    def __init__(self, name: str, make) -> None:
        super().__init__(name, Stack.EXTERIOR_MID)
        self.make = make

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.make(fc)


@pytest.fixture
def sc(tmp_path: Path) -> SceneCtx:
    return make_scene_ctx(make_spec(), tmp_path)


def _ready(item, sc: SceneCtx):
    item.setup(sc)
    return item


# ---------------------------------------------------------------------------------- purity
@pytest.mark.parametrize("factory", [GradientLayer, MovingDotLayer, DarkenPost])
def test_purity_passes_for_pure_items(sc: SceneCtx, factory) -> None:
    r = check_purity(_ready(factory(), sc), sc)
    assert isinstance(r, CheckResult) and r.passed and r.value == 0.0


def test_purity_fails_for_internal_counter(sc: SceneCtx) -> None:
    r = check_purity(_ready(CounterLayer(), sc), sc)
    assert not r.passed
    assert r.value is not None and r.value > 0 and r.details and "frame" in r.details


def test_purity_custom_frames(sc: SceneCtx) -> None:
    assert check_purity(_ready(MovingDotLayer(), sc), sc, frames=[1, 2, 3]).passed


# --------------------------------------------------------------------------------- closure
@pytest.mark.parametrize("factory", [GradientLayer, MovingDotLayer, DarkenPost])
def test_closure_passes_for_closed_items(sc: SceneCtx, factory) -> None:
    r = check_closure(_ready(factory(), sc), sc)
    assert r.passed and r.value == 0 and r.threshold == 0


def test_closure_fails_for_broken_layer(sc: SceneCtx) -> None:
    r = check_closure(_ready(BrokenClosureLayer(), sc), sc)
    assert not r.passed
    assert r.value is not None and r.value > 0
    assert r.details == {"pixels_differ": r.value}


def test_closure_uses_quantized_comparison(sc: SceneCtx) -> None:
    """A sub-quantization drift between φ=0 and φ=1 is tolerated (I2 is defined post-palette)."""

    class Drift(Layer):
        def __init__(self) -> None:
            super().__init__("drift", Stack.EXTERIOR_FAR)

        def draw(self, fc: FrameCtx) -> np.ndarray:
            out = np.zeros((fc.h, fc.w, 4), dtype=np.float32)
            out[..., :3] = 0.5 + 1e-4 * fc.phase
            out[..., 3] = 1.0
            return out

    assert check_closure(_ready(Drift(), sc), sc, dither=0.0).passed


# ----------------------------------------------------------------------------------- shape
def test_shape_passes_for_good_layer_and_post(sc: SceneCtx) -> None:
    r = check_shape(_ready(MovingDotLayer(), sc), sc)
    assert r.passed and r.details == {
        "shape": [180, 320, 4],
        "dtype": "float32",
        "finite": True,
        "in_range": True,
    }
    assert check_shape(_ready(DarkenPost(), sc), sc).passed


@pytest.mark.parametrize(
    ("label", "make"),
    [
        ("float64", lambda fc: np.zeros((fc.h, fc.w, 4), dtype=np.float64)),
        ("rgb_not_rgba", lambda fc: np.zeros((fc.h, fc.w, 3), dtype=np.float32)),
        ("wrong_size", lambda fc: np.zeros((fc.h, fc.w + 1, 4), dtype=np.float32)),
        ("above_one", lambda fc: np.full((fc.h, fc.w, 4), 2.0, dtype=np.float32)),
        ("negative", lambda fc: np.full((fc.h, fc.w, 4), -0.1, dtype=np.float32)),
        ("nan", lambda fc: np.full((fc.h, fc.w, 4), np.nan, dtype=np.float32)),
    ],
)
def test_shape_flags_bad_output(sc: SceneCtx, label: str, make) -> None:
    """Known to FAIL for ``float64``: ``_out`` casts the layer output to float32 before
    ``check_shape`` inspects ``dtype``, so a float64 layer (ARCHITECTURE §7.1 requires float32)
    is never flagged."""
    r = check_shape(ShapeLayer(label, make), sc)
    assert not r.passed, label
    assert r.details is not None
    if label == "float64":
        assert r.details["dtype"] == "float64"
    if label == "above_one":
        assert r.details["in_range"] is False
    if label == "nan":
        assert r.details["finite"] is False


# ------------------------------------------------------------------------------------ perf
def test_perf_returns_median_ms(sc: SceneCtx) -> None:
    r = check_perf(_ready(MovingDotLayer(), sc), sc, frames=5, warmup=1)
    assert r.passed and isinstance(r.value, float) and r.value >= 0.0
    assert r.details is not None and len(r.details["ms_all"]) == 5


def test_scene_helpers() -> None:
    spec = make_spec()
    scene = build_scene_from_items(spec, simple_items(spec, make_scene_ctx(spec)))
    res = scene_layer_closure(scene, spec.render.dither_strength)
    assert set(res) == {"bg", "dot", "frame", "darken"} and all(r.passed for r in res.values())
    ms = scene_draw_ms(scene, frames=3)
    assert isinstance(ms, float) and ms > 0.0
    assert is_layer(scene.items[0]) and not is_layer(scene.items[-1])
    assert isinstance(scene.items[-1], PostEffect)


# ---------------------------------------------------------------------------- determinism
@pytest.mark.slow
def test_determinism_across_processes(tmp_path: Path) -> None:
    spec = make_spec()
    src = SceneSource.from_factory("tests.helpers:simple_items", spec, sprites_dir=tmp_path)
    r = check_determinism(src, frames=(0, 137))
    assert r.passed and r.value == 1 and r.details == {"frames": [0, 137]}


@pytest.mark.slow
def test_subprocess_frames_match_in_process(tmp_path: Path) -> None:
    spec = make_spec()
    src = SceneSource.from_factory("tests.helpers:simple_items", spec, sprites_dir=tmp_path)
    remote = render_frames_in_subprocess(src, [3, 400])
    local = src.build()
    assert remote == [local.frame(3).tobytes(), local.frame(400).tobytes()]
