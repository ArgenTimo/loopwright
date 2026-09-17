"""``silhouette_band`` visual properties: periodic profile, fill geometry, exact colors, edge
highlight, whole-pixel scrolling that matches ``scroll_offset``/``height_at``, regions."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for
from tests.helpers import make_spec

from loopwright.effects import EffectParamError, get_effect
from loopwright.effects.silhouette import PROFILES, build_profile
from loopwright.engine import SceneCtx, Stack
from loopwright.engine import periodic as P
from loopwright.engine.scene_loader import make_scene_ctx

EFFECT = "silhouette_band"


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_is_integer_and_bounded(profile: str) -> None:
    rng = np.random.Generator(np.random.PCG64(7))
    h = build_profile(profile, 300, 40, 0.5, rng)
    assert h.shape == (300,) and h.dtype == np.int64
    assert h.min() >= 0 and h.max() <= 40
    assert h.max() > 4  # something actually rises above the baseline


def test_city_profile_is_piecewise_constant() -> None:
    rng = np.random.Generator(np.random.PCG64(3))
    h = build_profile("city", 400, 40, 0.5, rng)
    same = (h[1:] == h[:-1]).mean()
    assert same > 0.7  # flat roofs; a few edges and 1 px antennas
    assert len(np.unique(h)) >= 5  # buildings of different heights


def test_forest_has_jagged_treetops() -> None:
    rng = np.random.Generator(np.random.PCG64(3))
    h = build_profile("forest", 400, 40, 0.5, rng)
    assert (h[1:] != h[:-1]).mean() > 0.4


def test_fill_matches_height_at_and_colors_are_exact(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"profile": "hills", "y_base": 120, "height": 40, "edge_index": 3}
    )
    out = item.draw(sc.frame(0))
    surf = item.height_at(np.arange(sc.w), 0)
    rows = np.arange(sc.h)[:, None]
    expect = rows >= surf[None, :]
    assert np.array_equal(out[..., 3] == 1.0, expect)
    assert set(np.unique(out[..., 3]).tolist()) == {0.0, 1.0}
    body, edge = sc.palette.color("hull", 0), sc.palette.color("hull", 3)
    xs = np.arange(sc.w)
    assert (out[surf, xs, :3] == edge).all()  # 1 px top edge
    assert (out[np.minimum(surf + 1, sc.h - 1), xs, :3] == body).all()
    assert (out[sc.h - 1, xs, :3] == body).all()
    # surface never above y_base - height and never below y_base
    assert surf.min() >= 120 - 40 and surf.max() <= 120


def test_no_edge_by_default(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"y_base": 120, "height": 30})
    out = item.draw(sc.frame(0))
    lit = out[out[..., 3] > 0][:, :3]
    assert (lit == sc.palette.color("hull", 0)).all()


def test_scroll_is_whole_pixels_and_matches_scroll_offset(sc: SceneCtx) -> None:
    item = build_effect(
        sc,
        EFFECT,
        {"profile": "mountains", "y_base": 110, "height": 50, "cycles": 2, "tile_w": sc.w},
    )
    ref = item.draw(sc.frame(0))[..., 3].copy()
    prev = -1
    for f in range(0, sc.n // 2, 7):
        fc = sc.frame(f)
        d = item.scroll_offset(fc)
        assert d == P.scroll(fc.phase, sc.w, 2)
        assert d >= prev  # monotonic within the first wrap
        prev = d
        out = item.draw(fc)[..., 3]
        assert np.array_equal(out, np.roll(ref, -d, axis=1))  # pure column shift


def test_direction_right_moves_content_right(sc: SceneCtx) -> None:
    left = build_effect(sc, EFFECT, {"cycles": 1, "tile_w": sc.w, "direction": "left"})
    right = build_effect(sc, EFFECT, {"cycles": 1, "tile_w": sc.w, "direction": "right"})
    f = sc.n // 5
    d = P.scroll(sc.frame(f).phase, sc.w, 1)
    assert left.scroll_offset(sc.frame(f)) == d
    assert right.scroll_offset(sc.frame(f)) == sc.w - d
    a0 = left.draw(sc.frame(0))[..., 3].copy()
    assert np.array_equal(right.draw(sc.frame(f))[..., 3], np.roll(a0, d, axis=1))


def test_static_when_cycles_zero(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"cycles": 0})
    a = item.draw(sc.frame(0)).copy()
    for f in (1, sc.n // 3, sc.n - 1):
        assert item.scroll_offset(sc.frame(f)) == 0
        assert np.array_equal(a, item.draw(sc.frame(f)))


def test_tile_smaller_than_frame_repeats(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"tile_w": 80, "y_base": 100, "height": 30})
    a = item.draw(sc.frame(0))[..., 3]
    assert np.array_equal(a[:, :80], a[:, 80:160])
    assert np.array_equal(a[:, :80], a[:, 160:240])


def test_region_and_y_bottom_clip(sc: SceneCtx) -> None:
    region = (40, 20, 200, 160)
    item = build_effect(sc, EFFECT, {"region": region, "y_base": 100, "y_bottom": 140})
    ys, xs = np.nonzero(item.draw(sc.frame(0))[..., 3])
    assert xs.min() >= 40 and xs.max() < 200
    assert ys.min() >= 20 and ys.max() < 140
    surf = item.height_at(np.arange(40, 200), 0)
    assert ys.min() == surf.min()


def test_bad_indices_and_regions_rejected(sc: SceneCtx) -> None:
    cls = get_effect(EFFECT)
    with pytest.raises(EffectParamError, match="color_index"):
        cls(name="b", color_index=5).setup(sc)
    with pytest.raises(EffectParamError, match="edge_index"):
        cls(name="b", edge_index=-6).setup(sc)
    with pytest.raises(EffectParamError, match="region"):
        cls(name="b", region=(400, 0, 500, 10)).setup(sc)


def test_seed_and_name_change_profile(sc: SceneCtx) -> None:
    other = make_scene_ctx(make_spec(seed=99))
    a = build_effect(sc, EFFECT, {}).profile
    b = build_effect(other, EFFECT, {}).profile
    assert not np.array_equal(a, b)
    cls = get_effect(EFFECT)
    c = cls(name="other_name")
    c.setup(sc)
    assert not np.array_equal(a, c.profile)


def test_allowed_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="b", stack=Stack.INTERIOR)
