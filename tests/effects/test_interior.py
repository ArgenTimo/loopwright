"""``interior_silhouettes`` / ``indicator_leds`` / ``light_spill`` visual properties: shapes stay
inside their region with exact ramp colors, rims sit on the top edge, LEDs blink an integer
number of times per loop, spill lights the hull outside the aperture with exact ramp entries,
brighter on the side where a sibling layer is bright (sampled once at φ=0)."""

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


def _plateaus(profile: np.ndarray, min_w: int) -> list[tuple[int, int]]:
    """``(height, width)`` of constant runs at least ``min_w`` wide in a top profile."""
    runs: list[tuple[int, int]] = []
    start = 0
    for x in range(1, profile.size + 1):
        if x == profile.size or profile[x] != profile[start]:
            if x - start >= min_w:
                runs.append((int(profile[start]), x - start))
            start = x
    return runs


def test_console_reads_as_console(sc: SceneCtx) -> None:
    x0, y0, x1, y1 = region = (0, 140, 320, 180)
    item = build_effect(sc, SIL, {"preset": "console_edge", "region": region})
    m = item.mask[y0:y1, x0:x1]
    prof = m.argmax(axis=0)  # first solid row per column
    desk = int(np.bincount(prof).argmax())  # the desk top is the most common height
    # 2–3 raised blocks: wide plateaus above the desk with ≥ 3 distinct heights
    blocks = {h for h, w in _plateaus(prof, 8) if h < desk}
    assert len(blocks) >= 3
    # a stepped desk edge: the two lowest well-populated heights are desk levels 1–2 px apart
    counts = np.bincount(prof)
    levels = [h for h in range(counts.size) if counts[h] >= 25][-2:]
    assert len(levels) == 2 and 1 <= levels[1] - levels[0] <= 2
    # an angled panel on one side: a monotonic 1-px-per-2-columns ramp at the left or right end
    edge = np.diff(prof[:32]), np.diff(prof[-32:])
    assert any(np.count_nonzero(d == s) >= 10 and (d * s >= 0).all() for d in edge for s in (1, -1))
    # a couple of 1-px slots: transparent pixels inside the mass with solid rows above and below
    holes = ~m[1:-1] & m[:-2] & m[2:]
    assert 12 <= holes.sum() <= 40
    assert m[-1].all()  # the bottom row stays solid
    # static and deterministic
    again = build_effect(sc, SIL, {"preset": "console_edge", "region": region})
    assert np.array_equal(again.mask, item.mask)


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


class _SplitLayer(Layer):
    """Left half ``left`` color, right half ``right`` color (None = transparent); the split is
    at the aperture centre so left/right sectors see only one side."""

    def __init__(self, name: str, left: np.ndarray | None, right: np.ndarray | None) -> None:
        super().__init__(name, Stack.EXTERIOR_MID)
        self.left, self.right = left, right

    def setup(self, sc: SceneCtx) -> None:
        cx = sc.aperture.center[0]
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        if self.left is not None:
            self.buf[:, :cx, :3] = self.left
            self.buf[:, :cx, 3] = 1.0
        if self.right is not None:
            self.buf[:, cx:, :3] = self.right
            self.buf[:, cx:, 3] = 1.0

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.buf


class _FirstFrameOnly(Layer):
    """Opaque white at frame 0, fully transparent afterwards (light_spill samples once)."""

    def __init__(self, name: str) -> None:
        super().__init__(name, Stack.EXTERIOR_MID)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.ones((sc.h, sc.w, 4), dtype=np.float32)
        self.empty = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.buf if fc.frame == 0 else self.empty


class _NoopPost(PostEffect):
    def apply(self, fc: FrameCtx, rgb: np.ndarray) -> np.ndarray:
        return rgb


def _spill_with_source(sc: SceneCtx, src: Layer | PostEffect, **params):
    spill = get_effect(SPILL)(name="glow", stack=Stack.INTERIOR, source_layer=src.name, **params)
    setup_items([src, spill], sc)
    return spill


def _expected_index(strength: float, k: int, steps: int, ramp_len: int) -> int:
    return int(np.rint(strength * (1 - k / steps) * (ramp_len - 1)))


def _assert_exact(sc: SceneCtx, out: np.ndarray, ramp: str) -> None:
    """Alpha is 0 or 1, lit pixels are exact entries of ``ramp``, unlit pixels are zero."""
    assert set(np.unique(out[..., 3]).tolist()) <= {0.0, 1.0}
    lit = out[..., 3] == 1
    assert (out[~lit] == 0).all()
    for px in np.unique(out[lit, :3], axis=0):
        assert _in_ramp(sc, px, ramp), px


def test_standalone_rings_outside_aperture(sc: SceneCtx) -> None:
    strength, fall, steps = 1.0, 30, 4
    item = build_effect(
        sc, SPILL, {"strength": strength, "falloff_px": fall, "steps": steps, "ramp": "city"}
    )
    out = item.draw(sc.frame(0))
    cols = sc.palette.ramp("city")
    _assert_exact(sc, out, "city")
    m = sc.aperture.mask
    d = distance_outside(m, fall)
    assert (out[m, 3] == 0).all()
    assert (out[d > fall, 3] == 0).all()
    # each ring is one exact ramp entry: round(strength · (1 − k/steps) · (len − 1)), 0 = unlit
    for k in range(steps):
        sel = ((d - 1) * steps // fall == k) & (d >= 1) & (d <= fall)
        want = _expected_index(strength, k, steps, len(cols))
        if want == 0:
            assert (out[sel, 3] == 0).all(), k
        else:
            assert (out[sel, 3] == 1).all(), k
            assert np.array_equal(np.unique(out[sel, :3], axis=0), cols[want][None, :]), k
    assert _expected_index(strength, 0, steps, len(cols)) == len(cols) - 1
    assert _expected_index(strength, steps - 1, steps, len(cols)) == 0  # outer ring unlit
    # ramp None → the hull ramp (hull_ramp), still exact
    item = build_effect(sc, SPILL, {"strength": strength, "falloff_px": fall, "hull_ramp": "hull"})
    out = item.draw(sc.frame(0))
    _assert_exact(sc, out, "hull")
    assert np.array_equal(np.unique(out[d == 1, :3], axis=0), sc.palette.color("hull", -1)[None])
    # strength 0 → nothing at all
    assert (build_effect(sc, SPILL, {"strength": 0.0}).draw(sc.frame(0)) == 0).all()


def test_uniform_source_equals_standalone_and_leaves_opening_transparent(sc: SceneCtx) -> None:
    params = {"strength": 0.7, "falloff_px": 40, "steps": 3}
    alone = build_effect(sc, SPILL, params).draw(sc.frame(0)).copy()
    spill = _spill_with_source(
        sc, _FlatLayer("planet", sc.palette.color("planet_day", -1)), **params
    )
    fc = sc.frame(5)
    out = spill.draw(fc)
    assert np.array_equal(out, alone)  # uniform brightness = standalone (b_s = 1 everywhere)
    m = sc.aperture.mask
    assert (out[m] == 0).all()
    _assert_exact(sc, out, "hull")
    assert (out[..., 3] == 1).sum() > 1000
    # a dim but uniform source gives the same spill: brightness is normalised per scene
    dim = _spill_with_source(sc, _FlatLayer("planet", sc.palette.color("void", 1)), **params)
    assert np.array_equal(dim.draw(fc), alone)
    # the sibling was never touched
    assert np.array_equal(spill.source.draw(fc)[0, 0, :3], sc.palette.color("planet_day", -1))


def test_spill_is_directional_toward_the_bright_sector(sc: SceneCtx) -> None:
    bright, dark = sc.palette.color("city", -1), sc.palette.color("void", 0)
    fall = 30
    spill = _spill_with_source(
        sc, _SplitLayer("planet", dark, bright), strength=1.0, falloff_px=fall, steps=3
    )
    out = spill.draw(sc.frame(0))
    _assert_exact(sc, out, "hull")
    ap = sc.aperture
    cx = ap.center[0]
    d = distance_outside(ap.mask, fall)
    band = (d >= 1) & (d <= fall)
    right = band & (np.arange(sc.w)[None, :] > cx + ap.width // 4)
    left = band & (np.arange(sc.w)[None, :] < cx - ap.width // 4)
    assert (out[right, 3] == 1).sum() > 0.6 * right.sum()  # most of the bright side is lit
    assert (out[left, 3] == 0).all()  # the dark side gets nothing (luma ≈ 3 % of the peak)
    # innermost ring on the bright side is the brightest hull entry
    inner_right = right & (d == 1)
    assert np.array_equal(
        np.unique(out[inner_right, :3], axis=0), sc.palette.color("hull", -1)[None]
    )
    # per-sector brightness: 1 in the bright sectors, ≈ 3.5 % (void luma / city luma) in the dark
    b = spill.sector_brightness
    assert b.max() == 1.0 and b.min() < 0.05 and 0 < (b < 0.05).sum() < (b == 1.0).sum()
    # swapping sides mirrors the spill
    swapped = _spill_with_source(
        sc, _SplitLayer("planet", bright, dark), strength=1.0, falloff_px=fall, steps=3
    ).draw(sc.frame(0))
    assert (swapped[right, 3] == 0).all() and (swapped[left, 3] == 1).sum() > 0.6 * left.sum()
    # a source lit on one side only (transparent elsewhere) behaves the same
    half = _spill_with_source(
        sc, _SplitLayer("planet", None, bright), strength=1.0, falloff_px=fall, steps=3
    ).draw(sc.frame(0))
    assert np.array_equal(half, out)


def test_transparent_source_gives_no_spill(sc: SceneCtx) -> None:
    spill = _spill_with_source(sc, _FlatLayer("planet", sc.palette.color("city", -1), alpha=0.0))
    assert (spill.sector_brightness == 0).all()
    assert (spill.draw(sc.frame(0)) == 0).all()
    black = _spill_with_source(sc, _FlatLayer("planet", np.zeros(3, np.float32)))
    assert (black.draw(sc.frame(0)) == 0).all()


def test_source_sampled_once_at_phase_zero(sc: SceneCtx) -> None:
    spill = _spill_with_source(sc, _FirstFrameOnly("planet"), strength=0.8)
    f0 = spill.draw(sc.frame(0)).copy()
    assert (f0[..., 3] == 1).any()
    for f in (1, sc.n // 3, sc.n - 1):
        assert np.array_equal(spill.draw(sc.frame(f)), f0)  # static: no per-frame sampling


def test_source_listed_after_spill_is_set_up_early(sc: SceneCtx) -> None:
    color = sc.palette.color("planet_day", 1)
    a = _spill_with_source(sc, _FlatLayer("planet", color), strength=0.9)
    src = _FlatLayer("planet", color)
    b = get_effect(SPILL)(name="glow", stack=Stack.INTERIOR, source_layer="planet", strength=0.9)
    setup_items([b, src], sc)  # spill first: it must set the sibling up itself (D-017)
    assert np.array_equal(a.draw(sc.frame(0)), b.draw(sc.frame(0)))


def test_ramp_selects_colors_and_sectors_param(sc: SceneCtx) -> None:
    out = build_effect(sc, SPILL, {"strength": 1.0, "ramp": "led"}).draw(sc.frame(0))
    _assert_exact(sc, out, "led")
    assert (out[..., 3] == 1).any()
    few = build_effect(sc, SPILL, {"sectors": 4})
    assert few.sector_brightness.shape == (4,)
    with pytest.raises(EffectParamError):
        get_effect(SPILL)(name="g", sectors=3)


def test_pulse_moves_index_at_most_one_entry_and_closes(sc: SceneCtx) -> None:
    # hull ramp (4 entries), strength 0.5, 3 rings: ring 0 = 1.5 → 2 (1.2 at ×0.8 → 1),
    # ring 2 = 0.5 → 0 (0.6 at ×1.2 → 1): the pulse moves indices both ways, by one at most
    steady = build_effect(sc, SPILL, {"strength": 0.5, "steps": 3, "falloff_px": 21})
    item = build_effect(
        sc, SPILL, {"strength": 0.5, "pulse_cycles": 2, "steps": 3, "falloff_px": 21}
    )
    a0 = item.draw(sc.frame(0)).copy()
    a1 = item.draw(FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)).copy()
    assert np.array_equal(a0, a1)
    base = steady.indices(sc.frame(0))
    seen_up = seen_down = False
    for f in range(0, sc.n, 5):
        idx = item.indices(sc.frame(f))
        assert (np.abs(idx - base) <= 1).all()
        seen_up |= bool((idx > base).any())
        seen_down |= bool((idx < base).any())
        _assert_exact(sc, item.draw(sc.frame(f)), "hull")
    assert seen_up and seen_down
    # strength 1 with the pulse still clamps into the ramp
    full = build_effect(sc, SPILL, {"strength": 1.0, "pulse_cycles": 1})
    assert full.indices(sc.frame(sc.n // 4)).max() == full.kmax


def test_purity_with_sibling_and_errors(sc: SceneCtx) -> None:
    spill = _spill_with_source(sc, _FlatLayer("planet", sc.palette.color("star", 1)))
    assert C.check_purity(spill, sc).passed
    with pytest.raises(EffectParamError, match="no layer named"):
        setup_items([get_effect(SPILL)(name="g", source_layer="missing")], sc)
    with pytest.raises(EffectParamError, match="not a Layer"):
        _spill_with_source(sc, _NoopPost("post"))
    with pytest.raises(EffectParamError):
        build_effect(sc, SPILL, {"hull_ramp": "nope"})


def test_golden_spill_call(sc_4k: SceneCtx) -> None:
    planet = _FlatLayer("planet", sc_4k.palette.color("planet_day", 1))
    spill = get_effect(SPILL)(
        name="planet_glow",
        stack=Stack.INTERIOR,
        source_layer="planet",
        strength=0.3,
        falloff_px=30,
        blend=Blend.SCREEN,
    )
    setup_items([planet, spill], sc_4k)
    assert spill.blend == Blend.SCREEN  # accepted by the base class (NORMAL is recommended)
    out = spill.draw(sc_4k.frame(3))
    assert (out[sc_4k.aperture.mask, 3] == 0).all()
    _assert_exact(sc_4k, out, "hull")
    d = distance_outside(sc_4k.aperture.mask, 30)
    # 0.3 × 3 = 0.9 → entry 1 on the inner rings, nothing on the outer ones
    assert np.array_equal(np.unique(out[d == 1, :3], axis=0), sc_4k.palette.color("hull", 1)[None])
    assert (out[d == 30, 3] == 0).all()
