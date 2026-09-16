"""Compositing: blend modes, stack ordering, aperture clipping, post order, quantized output
(ARCHITECTURE §7.3, I5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.helpers import DarkenPost, GradientLayer, MovingDotLayer, make_spec, simple_items

from loopwright.engine import Blend, FrameCtx, Layer, PostEffect, Scene, SceneCtx, Stack
from loopwright.engine.compositor import blend_onto, setup_items
from loopwright.engine.scene_loader import build_scene_from_items, make_scene_ctx


class Solid(Layer):
    """Constant color + alpha everywhere."""

    def __init__(self, name: str, stack: Stack, rgb, alpha: float = 1.0, **kw) -> None:
        super().__init__(name, stack, **kw)
        self.rgb = np.asarray(rgb, dtype=np.float32)
        self.alpha = alpha

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.empty((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = self.rgb
        self.buf[..., 3] = self.alpha

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.buf


class SetPost(PostEffect):
    def __init__(self, name: str, value: float) -> None:
        super().__init__(name)
        self.value = value

    def apply(self, fc: FrameCtx, rgb: np.ndarray) -> np.ndarray:
        return np.full_like(rgb, self.value)


class ScalePost(PostEffect):
    def __init__(self, name: str, factor: float) -> None:
        super().__init__(name)
        self.factor = factor

    def apply(self, fc: FrameCtx, rgb: np.ndarray) -> np.ndarray:
        return (rgb * self.factor).astype(np.float32)


@pytest.fixture
def sc(tmp_path: Path) -> SceneCtx:
    return make_scene_ctx(make_spec(), tmp_path)


# --------------------------------------------------------------------------------- blend_onto
def _px(dst: float, src: float, alpha: float = 1.0):
    d = np.full((1, 1, 3), dst, dtype=np.float32)
    s = np.empty((1, 1, 4), dtype=np.float32)
    s[..., :3] = src
    s[..., 3] = alpha
    return d, s


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (Blend.NORMAL, 0.6),
        (Blend.ADD, 1.0),  # min(0.5 + 0.6, 1)
        (Blend.SCREEN, 0.8),  # 1 − 0.5·0.4
        (Blend.MULTIPLY, 0.3),
        (Blend.LIGHTEN, 0.6),
    ],
)
def test_blend_modes_hand_computed(mode: Blend, expected: float) -> None:
    d, s = _px(0.5, 0.6)
    blend_onto(d, s, mode, 1.0, None)
    assert d[0, 0] == pytest.approx([expected] * 3, abs=1e-6)


def test_blend_add_clamps_and_lighten_keeps_brighter_dst() -> None:
    d, s = _px(0.9, 0.5)
    blend_onto(d, s, Blend.ADD, 1.0, None)
    assert d[0, 0, 0] == pytest.approx(1.0)
    d, s = _px(0.9, 0.5)
    blend_onto(d, s, Blend.LIGHTEN, 1.0, None)
    assert d[0, 0, 0] == pytest.approx(0.9)


def test_blend_opacity_alpha_and_mask_scale_linearly() -> None:
    d, s = _px(0.2, 1.0)
    blend_onto(d, s, Blend.NORMAL, 0.5, None)
    assert d[0, 0, 0] == pytest.approx(0.6)  # 0.2 + 0.8·0.5
    d, s = _px(0.2, 1.0, alpha=0.5)
    blend_onto(d, s, Blend.NORMAL, 1.0, None)
    assert d[0, 0, 0] == pytest.approx(0.6)
    d, s = _px(0.2, 1.0)
    blend_onto(d, s, Blend.NORMAL, 1.0, np.full((1, 1), 0.5, dtype=np.float32))
    assert d[0, 0, 0] == pytest.approx(0.6)
    d, s = _px(0.2, 1.0, alpha=0.5)
    blend_onto(d, s, Blend.NORMAL, 0.5, np.full((1, 1), 0.5, dtype=np.float32))
    assert d[0, 0, 0] == pytest.approx(0.2 + 0.8 * 0.125)
    d, s = _px(0.2, 1.0)
    blend_onto(d, s, Blend.ADD, 1.0, np.zeros((1, 1), dtype=np.float32))
    assert d[0, 0, 0] == pytest.approx(0.2)  # masked out entirely
    assert d.dtype == np.float32


def test_blend_does_not_modify_src() -> None:
    d, s = _px(0.5, 0.6, alpha=0.7)
    before = s.copy()
    blend_onto(d, s, Blend.SCREEN, 0.5, None)
    assert np.array_equal(s, before)


# --------------------------------------------------------------------------------------- Scene
def test_scene_sorts_layers_by_stack_keeping_build_order(sc: SceneCtx) -> None:
    items = [
        Solid("i1", Stack.INTERIOR, 0),
        Solid("f1", Stack.EXTERIOR_FAR, 0),
        Solid("m1", Stack.EXTERIOR_MID, 0),
        DarkenPost("p1"),
        Solid("f2", Stack.EXTERIOR_FAR, 0),
        Solid("g1", Stack.GLASS, 0),
        Solid("n1", Stack.EXTERIOR_NEAR, 0),
        Solid("i2", Stack.INTERIOR, 0),
        DarkenPost("p2"),
    ]
    scene = Scene(make_spec(), sc, items)
    assert [ly.name for ly in scene.layers] == ["f1", "f2", "m1", "n1", "g1", "i1", "i2"]
    assert [p.name for p in scene.posts] == ["p1", "p2"]
    assert scene.items == items and scene.n == sc.n
    assert scene.layer_by_name("g1") is items[5]
    with pytest.raises(KeyError):
        scene.layer_by_name("nope")


def test_duplicate_names_raise(sc: SceneCtx) -> None:
    with pytest.raises(ValueError, match=r"duplicate layer names.*'bg'"):
        Scene(make_spec(), sc, [Solid("bg", Stack.EXTERIOR_FAR, 0), Solid("bg", Stack.INTERIOR, 0)])
    with pytest.raises(ValueError, match="duplicate"):
        Scene(make_spec(), sc, [Solid("x", Stack.EXTERIOR_FAR, 0), DarkenPost("x")])


def test_layer_in_post_stack_rejected_at_setup(sc: SceneCtx) -> None:
    with pytest.raises(ValueError, match=r"cannot be in Stack\.POST"):
        setup_items([Solid("bad", Stack.POST, 0)], sc)


@pytest.mark.parametrize(
    "stack", [Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR, Stack.GLASS]
)
def test_aperture_clips_exterior_and_glass(stack: Stack) -> None:
    spec = make_spec(render={"dither_strength": 0.0})
    scene = build_scene_from_items(spec, [Solid("s", stack, 1.0)])
    rgb = scene.composite(scene.fc(0))
    mask = scene.sc.aperture.mask
    assert np.all(rgb[mask] == 1.0)
    assert np.all(rgb[~mask] == 0.0)
    assert (~mask).any()  # the test aperture leaves a border


def test_interior_is_not_clipped() -> None:
    spec = make_spec(render={"dither_strength": 0.0})
    scene = build_scene_from_items(spec, [Solid("s", Stack.INTERIOR, 1.0)])
    rgb = scene.composite(scene.fc(0))
    assert np.all(rgb == 1.0)


def test_aperture_none_does_not_clip() -> None:
    spec = make_spec(
        aperture={"shape": "none", "bbox": None, "corner_radius": 0},
        render={"dither_strength": 0.0},
    )
    scene = build_scene_from_items(spec, [Solid("s", Stack.EXTERIOR_FAR, 1.0)])
    assert np.all(scene.composite(scene.fc(0)) == 1.0)


def test_post_effects_apply_in_list_order(sc: SceneCtx) -> None:
    spec = make_spec()
    a = build_scene_from_items(spec, [SetPost("set", 0.2), ScalePost("scale", 2.0)])
    b = build_scene_from_items(spec, [ScalePost("scale", 2.0), SetPost("set", 0.2)])
    assert np.all(a.composite(a.fc(0)) == pytest.approx(0.4))
    assert np.all(b.composite(b.fc(0)) == pytest.approx(0.2))


def test_composite_starts_black_and_stacks_in_order() -> None:
    spec = make_spec(render={"dither_strength": 0.0})
    empty = build_scene_from_items(spec, [])
    assert np.all(empty.composite(empty.fc(0)) == 0.0)
    # a later stack with full alpha covers an earlier one inside the aperture
    scene = build_scene_from_items(
        spec, [Solid("near", Stack.EXTERIOR_NEAR, 0.75), Solid("far", Stack.EXTERIOR_FAR, 0.25)]
    )
    rgb = scene.composite(scene.fc(0))
    assert np.all(rgb[scene.sc.aperture.mask] == 0.75)


def test_frame_is_uint8_palette_only() -> None:
    spec = make_spec()
    scene = build_scene_from_items(spec, simple_items(spec, make_scene_ctx(spec)))
    f = scene.frame(17)
    assert f.dtype == np.uint8 and f.shape == (spec.render.base_h, spec.render.base_w, 3)
    assert scene.sc.palette.is_palette_only(f)
    assert len(np.unique(f.reshape(-1, 3), axis=0)) > 1
    # frame(i) wraps and is a pure function of i
    assert np.array_equal(scene.frame(17), f)
    assert np.array_equal(scene.frame(17 + scene.n), f)


def test_render_closure_probe_matches_frame0() -> None:
    spec = make_spec()
    scene = build_scene_from_items(
        spec, [GradientLayer("bg"), MovingDotLayer("dot"), DarkenPost("d")]
    )
    probe = FrameCtx._closure_probe(scene.n, scene.sc.fps, scene.sc.w, scene.sc.h)
    assert np.array_equal(scene.render(probe), scene.frame(0))
