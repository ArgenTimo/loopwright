"""``interior_silhouettes`` / ``indicator_leds`` / ``light_spill`` visual properties: shapes stay
inside their region with exact ramp colors, rims sit on the top edge, LEDs blink an integer
number of times per loop, spill tints the hull outside the aperture from a sibling layer."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for
from tests.helpers import make_spec_4k

from loopwright.checks import contracts as C
from loopwright.effects import EffectParamError, get_effect
from loopwright.effects.aperture import distance_outside
from loopwright.engine import Blend, FrameCtx, Layer, PostEffect, SceneCtx, Stack
from loopwright.engine.compositor import setup_items
from loopwright.engine.scene_loader import make_scene_ctx

SIL, LEDS, SPILL = "interior_silhouettes", "indicator_leds", "light_spill"
PRESETS = ["console_edge", "seat_back", "shelf_edge", "plant", "sill"]


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(SIL)


@pytest.fixture(scope="module")
def sc_4k() -> SceneCtx:
    return make_scene_ctx(make_spec_4k())


def _in_ramp(sc: SceneCtx, px: np.ndarray, ramp: str) -> bool:
    return any(np.array_equal(px, c) for c in sc.palette.ramp(ramp))


def _inside(ys: np.ndarray, xs: np.ndarray, region: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = region
    return bool((xs >= x0).all() and (xs < x1).all() and (ys >= y0).all() and (ys < y1).all())


# ======================================================================= interior_silhouettes
@pytest.mark.parametrize("preset", PRESETS)
def test_preset_fills_region_bottom_with_body_color(sc: SceneCtx, preset: str) -> None:
    region = (40, 120, 280, 180)
    item = build_effect(sc, SIL, {"preset": preset, "region": region, "ramp": "hull"})
    out = item.draw(sc.frame(0))
    ys, xs = np.nonzero(out[..., 3])
    assert ys.size > 200
    assert _inside(ys, xs, region)
    assert set(np.unique(out[..., 3]).tolist()) == {0.0, 1.0}
    assert (out[out[..., 3] == 0][:, :3] == 0).all()
    assert np.array_equal(np.unique(out[ys, xs, :3], axis=0)[0], sc.palette.color("hull", 0))
    # props stand on the region bottom: the last row is solid (the plant only under its pot)
    bottom = out[179, 40:280, 3]
    assert (bottom == 1).all() if preset != "plant" else 8 <= bottom.sum() < bottom.size
    # static: identical for every frame
    assert np.array_equal(out, item.draw(sc.frame(sc.n // 2)))


def test_presets_differ_and_are_deterministic(sc: SceneCtx) -> None:
    region = (0, 130, 320, 180)
    masks = {p: build_effect(sc, SIL, {"preset": p, "region": region}).mask for p in PRESETS}
    for a in PRESETS:
        for b in PRESETS:
            if a < b:
                assert not np.array_equal(masks[a], masks[b]), (a, b)
    again = build_effect(sc, SIL, {"preset": "console_edge", "region": region}).mask
    assert np.array_equal(again, masks["console_edge"])


def test_rim_is_one_px_on_top_edge_in_rim_color(sc: SceneCtx) -> None:
    region = (0, 140, 320, 180)
    plain = build_effect(sc, SIL, {"preset": "console_edge", "region": region})
    rimmed = build_effect(
        sc, SIL, {"preset": "console_edge", "region": region, "rim_ramp": "planet_day"}
    )
    assert np.array_equal(plain.mask, rimmed.mask)  # rim never changes the shape
    a, b = plain.draw(sc.frame(0)), rimmed.draw(sc.frame(0))
    diff = np.any(a != b, axis=-1)
    assert diff.sum() > 100
    assert np.array_equal(diff, rimmed.rim)
    top = sc.palette.color("planet_day", -1)
    assert all(np.array_equal(px, top) for px in np.unique(b[diff, :3], axis=0))
    # rim pixels are mask pixels whose upper neighbour is outside the mask, nothing else
    m = rimmed.mask
    ys, xs = np.nonzero(diff)
    assert m[ys, xs].all()
    assert (~m[ys - 1, xs]).all()
    below_top = m.copy()
    below_top[1:, :] &= m[:-1, :]  # mask pixels with a mask pixel above them
    assert not (diff & below_top).any()
    # rim_px=2 grows the rim downwards by one row inside the mask
    r2 = build_effect(
        sc, SIL, {"preset": "console_edge", "region": region, "rim_ramp": "planet_day", "rim_px": 2}
    )
    assert r2.rim.sum() > rimmed.rim.sum()
    assert (r2.rim & ~m).sum() == 0


def test_color_and_rim_indices(sc: SceneCtx) -> None:
    item = build_effect(
        sc,
        SIL,
        {
            "preset": "sill",
            "color_index": 1,
            "rim_ramp": "led",
            "rim_index": 1,
            "region": (0, 150, 320, 180),
        },
    )
    out = item.draw(sc.frame(0))
    body = out[item.mask & ~item.rim, :3]
    assert np.array_equal(np.unique(body, axis=0)[0], sc.palette.color("hull", 1))
    assert np.array_equal(np.unique(out[item.rim, :3], axis=0)[0], sc.palette.color("led", 1))
    # out-of-range indices clamp into the ramp instead of failing
    item = build_effect(sc, SIL, {"preset": "sill", "color_index": 6, "region": (0, 150, 320, 180)})
    assert np.array_equal(item.draw(sc.frame(0))[item.mask][0, :3], sc.palette.color("hull", -1))


def test_detail_adds_secondary_shapes(sc: SceneCtx) -> None:
    region = (0, 140, 320, 180)
    for preset in ("console_edge", "shelf_edge", "plant"):
        lo = build_effect(sc, SIL, {"preset": preset, "region": region, "detail": 0.0}).mask
        hi = build_effect(sc, SIL, {"preset": preset, "region": region, "detail": 1.0}).mask
        # the top profile (first solid row per column) has more distinct heights / more
        # up-down changes with more buttons, objects or leaves
        prof_lo, prof_hi = lo.argmax(axis=0), hi.argmax(axis=0)
        assert np.count_nonzero(np.diff(prof_hi)) > np.count_nonzero(np.diff(prof_lo)), preset


def test_custom_blits_sprite_silhouette_at_region_origin(sc: SceneCtx) -> None:
    region = (100, 150, 320, 180)
    item = build_effect(
        sc, SIL, {"preset": "custom", "sprite": "satellite_small", "region": region}
    )
    spr = sc.sprites.silhouette("satellite_small")
    expect = np.zeros((sc.h, sc.w), dtype=np.bool_)
    expect[150 : 150 + spr.h, 100 : 100 + spr.w] = spr.mask
    assert np.array_equal(item.mask, expect)
    with pytest.raises(EffectParamError):
        build_effect(sc, SIL, {"preset": "custom", "region": region})
    with pytest.raises(EffectParamError):
        build_effect(sc, SIL, {"preset": "custom", "sprite": "nope", "region": region})


def test_default_region_and_validation(sc: SceneCtx) -> None:
    item = build_effect(sc, SIL, {})
    assert item.bbox == (0, sc.h - sc.h // 6, sc.w, sc.h)
    with pytest.raises(EffectParamError):
        build_effect(sc, SIL, {"region": (10, 10, 10, 50)})
    with pytest.raises(EffectParamError):
        build_effect(sc, SIL, {"rim_ramp": "nope"})
    with pytest.raises(EffectParamError):
        get_effect(SIL)(name="s", stack=Stack.EXTERIOR_MID)


def test_golden_console_call(sc_4k: SceneCtx) -> None:
    item = get_effect(SIL)(
        name="console",
        stack=Stack.INTERIOR,
        preset="console_edge",
        region=(0, 226, 480, 270),
        ramp="hull",
        rim_ramp="planet_day",
    )
    item.setup(sc_4k)
    out = item.draw(sc_4k.frame(0))
    assert out.shape == (270, 480, 4)
    assert (out[226:, :, 3] == 1).any() and (out[:226, :, 3] == 0).all()
    assert item.rim.sum() >= 400  # a rim along (nearly) the whole width


# ============================================================================ indicator_leds
def test_led_count_positions_and_colors(sc: SceneCtx) -> None:
    region = (60, 150, 200, 170)
    item = build_effect(sc, LEDS, {"count": 9, "region": region, "glow": False})
    assert item.count == 9
    out = item.draw(sc.frame(0))
    ys, xs = np.nonzero(out[..., 3])
    assert ys.size == 9  # size 1, no glow → one pixel per LED
    assert _inside(ys, xs, region)
    cols = sc.palette.ramp("led")
    for px in np.unique(out[ys, xs, :3], axis=0):
        assert np.array_equal(px, cols[0]) or np.array_equal(px, cols[-1])
    # size 2 → 2×2 blocks
    item = build_effect(sc, LEDS, {"count": 5, "region": region, "glow": False, "size": 2})
    assert int((item.draw(sc.frame(0))[..., 3] > 0).sum()) == 20


def test_blink_transitions_match_integer_cycles(sc: SceneCtx) -> None:
    item = build_effect(
        sc, LEDS, {"count": 8, "region": (0, 150, 320, 180), "blink_cycles": [3, 4, 6, 8]}
    )
    lv = np.stack([item.levels(sc.frame(f)) for f in range(sc.n)])  # (N, count)
    assert set(np.unique(lv).tolist()) == {0, item.kmax}
    on = lv == item.kmax
    duty = on.mean(axis=0)
    assert np.allclose(duty, 0.5, atol=0.05)
    rises = ((~on[:-1]) & on[1:]).sum(axis=0) + ((~on[-1]) & on[0])
    assert np.array_equal(rises, item.k)  # exactly k on-switches per loop
    assert sorted(item.k.tolist()) == [3, 3, 4, 4, 6, 6, 8, 8]  # round-robin assignment
    # closure: φ = 1.0 equals φ = 0
    probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
    assert np.array_equal(item.levels(probe), item.levels(sc.frame(0)))


def test_glow_ring_only_around_lit_leds(sc: SceneCtx) -> None:
    region = (20, 150, 300, 178)
    item = build_effect(sc, LEDS, {"count": 6, "region": region, "glow": True})
    cols = sc.palette.ramp("led")
    seen_lit = seen_off = False
    for f in range(0, sc.n, 7):
        out = item.draw(sc.frame(f))
        lv = item.levels(sc.frame(f))
        for i in range(item.count):
            y, x = int(item.ys[i]), int(item.xs[i])
            ring = out[y - 1 : y + 2, x - 1 : x + 2].copy()
            ring[1, 1] = 0
            if lv[i] > 0:
                seen_lit = True
                assert (ring[..., 3] == 1).sum() == 8
                assert all(np.array_equal(px, cols[1]) for px in ring[ring[..., 3] > 0][:, :3])
            else:
                seen_off = True
                assert (ring[..., 3] == 0).all()
    assert seen_lit and seen_off


def test_breathe_steps_through_ramp_one_entry_at_a_time(sc: SceneCtx) -> None:
    item = build_effect(
        sc,
        LEDS,
        {"count": 4, "region": (0, 150, 320, 180), "mode": "breathe", "blink_cycles": [2, 3]},
    )
    lv = np.stack([item.levels(sc.frame(f)) for f in range(sc.n)])
    assert set(np.unique(lv).tolist()) == set(range(item.kmax + 1))
    assert (np.abs(np.diff(lv, axis=0)) <= 1).all()
    assert (np.abs(lv[0] - lv[-1]) <= 1).all()


def test_random_layout_and_clamping(sc: SceneCtx) -> None:
    region = (10, 150, 110, 170)
    item = build_effect(
        sc, LEDS, {"count": 12, "region": region, "layout": "random", "glow": False}
    )
    assert item.count == 12
    pos = {(int(y), int(x)) for y, x in zip(item.ys, item.xs, strict=True)}
    assert len(pos) == 12
    assert _inside(item.ys, item.xs, region)
    # more LEDs than the region can hold → clamped, never raises
    tiny = build_effect(sc, LEDS, {"count": 64, "region": (0, 160, 12, 172), "size": 2})
    assert 1 <= tiny.count < 64
    with pytest.raises(EffectParamError):
        get_effect(LEDS)(name="l", blink_cycles=[])


def test_golden_leds_call(sc_4k: SceneCtx) -> None:
    item = get_effect(LEDS)(
        name="leds",
        stack=Stack.INTERIOR,
        count=9,
        region=(96, 236, 260, 250),
        blink_cycles=[3, 4, 6, 8],
        ramp="led",
    )
    item.setup(sc_4k)
    out = item.draw(sc_4k.frame(0))
    ys, xs = np.nonzero(out[..., 3])
    assert _inside(ys, xs, (95, 235, 261, 251))  # LEDs + glow ring
    assert item.count == 9


# =============================================================================== light_spill
class _FlatLayer(Layer):
    """Whole-frame flat color with a constant alpha (test source for light_spill)."""

    def __init__(self, name: str, color: np.ndarray, alpha: float = 1.0) -> None:
        super().__init__(name, Stack.EXTERIOR_MID)
        self.color, self.alpha = color, alpha

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = self.color
        self.buf[..., 3] = self.alpha

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.buf


class _NoopPost(PostEffect):
    def apply(self, fc: FrameCtx, rgb: np.ndarray) -> np.ndarray:
        return rgb


def _spill_with_source(sc: SceneCtx, src: Layer | PostEffect, **params):
    spill = get_effect(SPILL)(name="glow", stack=Stack.INTERIOR, source_layer=src.name, **params)
    setup_items([src, spill], sc)
    return spill


def test_standalone_rings_outside_aperture(sc: SceneCtx) -> None:
    strength, fall, steps = 0.4, 30, 4
    item = build_effect(
        sc, SPILL, {"strength": strength, "falloff_px": fall, "steps": steps, "ramp": "city"}
    )
    out = item.draw(sc.frame(0))
    m = sc.aperture.mask
    d = distance_outside(m, fall)
    assert (out[m, 3] == 0).all()
    assert (out[d > fall, 3] == 0).all()
    band = (d >= 1) & (d <= fall)
    assert (out[band, 3] > 0).all()
    want = {round(strength * (1 - k / steps), 5) for k in range(steps)}
    assert {round(float(a), 5) for a in np.unique(out[band, 3])} == want
    # alpha decreases with distance, innermost ring is strongest
    assert np.isclose(out[d == 1, 3].max(), strength)
    assert (out[d == fall, 3] < out[d == 1, 3].min()).all()
    # constant tint = lightest entry of the ramp
    assert np.array_equal(np.unique(out[band, :3], axis=0)[0], sc.palette.color("city", -1))
    # ramp None → the brightest palette color
    item = build_effect(sc, SPILL, {"strength": strength, "falloff_px": fall})
    px = item.draw(sc.frame(0))[band, :3][0]
    assert any(np.array_equal(px, c) for c in sc.palette.colors)


def test_source_sibling_tints_band_and_leaves_opening_transparent(sc: SceneCtx) -> None:
    src_color = sc.palette.color("planet_day", -1)
    spill = _spill_with_source(sc, _FlatLayer("planet", src_color), strength=0.22, falloff_px=40)
    fc = sc.frame(5)
    out = spill.draw(fc)
    m = sc.aperture.mask
    assert (out[m, 3] == 0).all() and (out[m, :3] == 0).all()
    d = distance_outside(m, 40)
    band = (d >= 1) & (d <= 40)
    assert (out[band, 3] > 0).all()
    assert np.array_equal(np.unique(out[band, :3], axis=0), src_color[None, :])
    assert out[..., 3].max() == pytest.approx(0.22)
    # a different source color → a different (still exact) palette tint
    other = _spill_with_source(sc, _FlatLayer("planet", sc.palette.color("city", 0)))
    o2 = other.draw(fc)
    assert np.array_equal(np.unique(o2[band, :3], axis=0), sc.palette.color("city", 0)[None, :])
    # the sibling was never touched
    assert np.array_equal(spill.source.draw(fc)[..., :3][0, 0], src_color)


def test_source_color_snaps_to_ramp_when_ramp_given(sc: SceneCtx) -> None:
    src_color = sc.palette.color("planet_day", -1)  # light cyan-ish
    spill = _spill_with_source(sc, _FlatLayer("planet", src_color), ramp="led")
    out = spill.draw(sc.frame(0))
    band = out[..., 3] > 0
    assert band.any()
    assert _in_ramp(sc, np.unique(out[band, :3], axis=0)[0], "led")


def test_transparent_source_gives_no_spill(sc: SceneCtx) -> None:
    spill = _spill_with_source(sc, _FlatLayer("planet", sc.palette.color("city", -1), alpha=0.0))
    assert (spill.draw(sc.frame(0)) == 0).all()


def test_pulse_modulates_alpha_and_closes(sc: SceneCtx) -> None:
    item = build_effect(sc, SPILL, {"strength": 0.5, "pulse_cycles": 2, "steps": 2})
    a0 = item.draw(sc.frame(0)).copy()
    a1 = item.draw(FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)).copy()
    assert np.array_equal(a0, a1)
    aq = item.draw(sc.frame(sc.n // 8))  # quarter of the first pulse: osc = 1
    assert aq[..., 3].max() == pytest.approx(0.6, abs=1e-5)
    assert a0[..., 3].max() == pytest.approx(0.5, abs=1e-5)
    assert all(item.draw(sc.frame(f))[..., 3].max() <= 1.0 for f in range(0, sc.n, 13))


def test_purity_with_sibling_and_errors(sc: SceneCtx) -> None:
    spill = _spill_with_source(sc, _FlatLayer("planet", sc.palette.color("star", 1)))
    assert C.check_purity(spill, sc).passed
    with pytest.raises(EffectParamError, match="no layer named"):
        setup_items([get_effect(SPILL)(name="g", source_layer="missing")], sc)
    with pytest.raises(EffectParamError, match="not a Layer"):
        _spill_with_source(sc, _NoopPost("post"))


def test_golden_spill_call(sc_4k: SceneCtx) -> None:
    planet = _FlatLayer("planet", sc_4k.palette.color("planet_day", 1))
    spill = get_effect(SPILL)(
        name="planet_glow",
        stack=Stack.INTERIOR,
        source_layer="planet",
        strength=0.22,
        falloff_px=40,
        blend=Blend.SCREEN,
    )
    setup_items([planet, spill], sc_4k)
    assert spill.blend == Blend.SCREEN
    out = spill.draw(sc_4k.frame(3))
    assert (out[sc_4k.aperture.mask, 3] == 0).all()
    assert out[..., 3].max() == pytest.approx(0.22)
