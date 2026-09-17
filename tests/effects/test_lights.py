"""``point_lights`` visual properties: counts, region, exact ramp colors, flicker/blink timing,
glow rings, and attachment to a scrolling ``silhouette_band`` (lights ride its surface)."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import SceneCtx, Stack
from loopwright.engine.compositor import setup_items

EFFECT = "point_lights"
STEADY = {"flicker_cycles": 0, "blink_fraction": 0.0}


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _lit(out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.nonzero(out[..., 3] > 0)


def _in_ramp(sc: SceneCtx, out: np.ndarray, ramp: str) -> bool:
    cols = sc.palette.ramp(ramp)
    lit = np.unique(out[out[..., 3] > 0][:, :3], axis=0)
    return all(any(np.array_equal(px, c) for c in cols) for px in lit)


def test_count_region_and_colors(sc: SceneCtx) -> None:
    region = (20, 30, 300, 150)
    item = build_effect(sc, EFFECT, {"count": 50, "region": region, **STEADY})
    out = item.draw(sc.frame(0))
    ys, xs = _lit(out)
    assert 45 <= ys.size <= 50  # a few may coincide
    x0, y0, x1, y1 = region
    assert (xs >= x0).all() and (xs < x1).all() and (ys >= y0).all() and (ys < y1).all()
    assert _in_ramp(sc, out, "city")
    assert set(np.unique(out[..., 3]).tolist()) == {0.0, 1.0}
    # steady lights use the brightest entry and never change
    assert (out[ys, xs, :3] == sc.palette.color("city", -1)).all()
    assert np.array_equal(out, item.draw(sc.frame(sc.n // 2)))


def test_size_two_draws_2x2_blocks(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"count": 6, "size": 2, **STEADY})
    out = item.draw(sc.frame(0))
    ys, _xs = _lit(out)
    assert ys.size == 24
    for y, x in zip(item.ys, item.xs, strict=True):
        assert (out[y : y + 2, x : x + 2, 3] == 1.0).all()


def test_glow_rings_are_darker_entries_with_stepped_alpha(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"count": 5, "glow_rings": 2, "region": (20, 20, 300, 160), **STEADY}
    )
    out = item.draw(sc.frame(0))
    assert set(np.unique(out[..., 3]).tolist()) == {0.0, 0.25, 0.5, 1.0}
    cols = sc.palette.ramp("city")
    for y, x in zip(item.ys, item.xs, strict=True):
        assert out[y, x, 3] == 1.0 and (out[y, x, :3] == cols[-1]).all()
        assert out[y, x + 1, 3] == 0.5 and (out[y, x + 1, :3] == cols[-2]).all()
        assert out[y, x + 2, 3] == 0.25 and (out[y, x + 2, :3] == cols[-3]).all()
    assert _in_ramp(sc, out, "city")


def test_flicker_changes_entries_but_not_positions(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"count": 40, "flicker_cycles": 4, "blink_fraction": 0.0})
    a = item.draw(sc.frame(0)).copy()
    b = item.draw(sc.frame(sc.n // 16)).copy()
    assert np.array_equal(a[..., 3], b[..., 3])
    assert not np.array_equal(a[..., :3], b[..., :3])
    assert _in_ramp(sc, a, "city") and _in_ramp(sc, b, "city")


def test_blink_turns_lights_off_for_part_of_the_loop(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"count": 30, "flicker_cycles": 1, "blink_fraction": 1.0})
    counts = [int((item.draw(sc.frame(f))[..., 3] > 0).sum()) for f in range(0, sc.n, sc.n // 24)]
    assert min(counts) < max(counts)
    assert min(counts) < 30 * 0.9  # some are off in every sampled frame set
    # every lit pixel is the brightest entry (on/off, not dimmed)
    out = item.draw(sc.frame(0))
    lit = out[out[..., 3] > 0][:, :3]
    assert (lit == sc.palette.color("city", -1)).all()


def test_zero_count_is_transparent(sc: SceneCtx) -> None:
    out = build_effect(sc, EFFECT, {"count": 0}).draw(sc.frame(0))
    assert not out.any()


def _attached_pair(sc: SceneCtx, order: str = "band_first", **light_kw):
    band = get_effect("silhouette_band")(
        name="ridge",
        stack=Stack.EXTERIOR_MID,
        profile="city",
        y_base=120,
        height=40,
        cycles=3,
        tile_w=200,
        detail=0.6,
    )
    lights = get_effect(EFFECT)(
        name="windows",
        stack=Stack.EXTERIOR_MID,
        count=40,
        attach_to="ridge",
        depth_px=6,
        **{**STEADY, **light_kw},
    )
    items = [band, lights] if order == "band_first" else [lights, band]
    setup_items(items, sc)
    return band, lights


@pytest.mark.parametrize("order", ["band_first", "lights_first"])
def test_attached_lights_ride_the_scrolling_surface(sc: SceneCtx, order: str) -> None:
    band, lights = _attached_pair(sc, order)
    xs_all = np.arange(sc.w)
    seen_offsets = set()
    for f in (0, 5, sc.n // 7, sc.n // 3, sc.n - 1):
        fc = sc.frame(f)
        d = band.scroll_offset(fc)
        seen_offsets.add(d)
        out = lights.draw(fc)
        ys, xs = _lit(out)
        assert ys.size >= 30  # wrapped copies keep the frame populated
        surf = band.height_at(xs_all, d)
        depth = ys - surf[xs]
        assert (depth >= 1).all() and (depth <= 6).all()
        # lights sit inside the band's opaque body, never floating above its surface
        band_out = band.draw(fc)
        assert (band_out[ys, xs, 3] == 1.0).all()
    assert len(seen_offsets) > 1  # the band actually moved during the test


def test_attached_lights_wrap_with_the_tile(sc: SceneCtx) -> None:
    band, lights = _attached_pair(sc)
    out = lights.draw(sc.frame(0))[..., 3]
    tile = band.tile_w
    overlap = min(tile, sc.w - tile)  # the frame is narrower than two tiles
    assert overlap > 0
    assert np.array_equal(out[:, :overlap], out[:, tile : tile + overlap])
    assert out[:, :overlap].any()


def test_attach_to_errors(sc: SceneCtx) -> None:
    cls = get_effect(EFFECT)
    missing = cls(name="w", attach_to="nope")
    with pytest.raises(EffectParamError, match="attach_to"):
        setup_items([missing], sc)
    stars = get_effect("starfield")(name="stars", stack=Stack.EXTERIOR_MID)
    wrong = cls(name="w2", attach_to="stars")
    with pytest.raises(EffectParamError, match="not a silhouette_band"):
        setup_items([stars, wrong], sc)


def test_allowed_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR, Stack.INTERIOR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="l", stack=Stack.EXTERIOR_FAR)
