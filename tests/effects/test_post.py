"""``camera_sway`` / ``vignette`` / ``bloom_lite`` properties: whole-pixel shifts bounded by the
amplitude and closed at φ=1, banded darkening with wide bands that leaves the centre alone,
stepped glow rings only next to bright pixels."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for
from tests.helpers import make_spec_4k

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import FrameCtx, SceneCtx
from loopwright.engine.palette import luminance
from loopwright.engine.scene_loader import make_scene_ctx

SWAY, VIG, BLOOM = "camera_sway", "vignette", "bloom_lite"


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(VIG)


def _noise_frame(sc: SceneCtx, seed: int = 7) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.uniform(0.05, 0.6, size=(sc.h, sc.w, 3)).astype(np.float32)


# =============================================================================== camera_sway
def test_sway_offset_bounded_and_closed(sc: SceneCtx) -> None:
    item = build_effect(
        sc, SWAY, {"amplitude_px": 2, "cycles": 3, "amplitude_y_px": 1, "cycles_y": 2}
    )
    probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
    assert item.offset(sc.frame(0)) == item.offset(probe) == (0, 0)
    seen_x, seen_y = set(), set()
    for f in range(sc.n):
        dx, dy = item.offset(sc.frame(f))
        assert abs(dx) <= 2 and abs(dy) <= 1
        seen_x.add(dx)
        seen_y.add(dy)
    assert seen_x == {-2, -1, 0, 1, 2} and seen_y == {-1, 0, 1}
    # consecutive frames never jump more than one pixel (no shimmer)
    offs = np.array([item.offset(sc.frame(f)) for f in range(sc.n)])
    assert (np.abs(np.diff(offs, axis=0)) <= 1).all()


def test_sway_shifts_whole_pixels_with_edge_replication(sc: SceneCtx) -> None:
    item = build_effect(
        sc, SWAY, {"amplitude_px": 2, "cycles": 1, "amplitude_y_px": 1, "cycles_y": 1}
    )
    src = _noise_frame(sc)
    keep = src.copy()
    fc = sc.frame(sc.n // 4)  # osc = 1 → (dx, dy) = (2, 1)
    assert item.offset(fc) == (2, 1)
    out = item.apply(fc, src)
    assert out.shape == src.shape and out.dtype == np.float32
    assert np.array_equal(src, keep)  # input untouched
    assert np.array_equal(out[1:, 2:], src[:-1, :-2])
    assert np.array_equal(out[1:, 0], src[:-1, 0]) and np.array_equal(out[1:, 1], src[:-1, 0])
    assert np.array_equal(out[0], out[1])
    # negative direction
    fc = sc.frame(3 * sc.n // 4)
    assert item.offset(fc) == (-2, -1)
    out = item.apply(fc, src).copy()
    assert np.array_equal(out[:-1, :-2], src[1:, 2:])
    assert np.array_equal(out[:-1, -1], src[1:, -1]) and np.array_equal(out[-1], out[-2])
    # zero offset is the identity
    assert np.array_equal(item.apply(sc.frame(0), src), src)
    with pytest.raises(EffectParamError):
        get_effect(SWAY)(name="s", amplitude_px=3)


# ================================================================================== vignette
def _runs(vals: np.ndarray) -> list[tuple[int, int]]:
    """``[(value, run_length)]`` of consecutive equal values."""
    out: list[tuple[int, int]] = []
    for v in vals.tolist():
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1] + 1)
        else:
            out.append((v, 1))
    return out


@pytest.mark.parametrize("shape", ["ellipse", "rect"])
def test_vignette_centre_untouched_corners_stepped(sc: SceneCtx, shape: str) -> None:
    strength, steps = 0.3, 4
    item = build_effect(
        sc, VIG, {"strength": strength, "steps": steps, "radius": 0.6, "shape": shape}
    )
    src = _noise_frame(sc)
    out = item.apply(sc.frame(0), src)
    assert out.shape == src.shape and out.dtype == np.float32
    cy, cx = sc.h // 2, sc.w // 2
    assert np.array_equal(
        out[cy - 10 : cy + 10, cx - 10 : cx + 10], src[cy - 10 : cy + 10, cx - 10 : cx + 10]
    )
    # the stepped factor field has exactly steps+1 levels; darkened pixels are snapped to
    # exact palette colors (no dither speckle on flat hull areas) and are never brighter
    levels = 1.0 - strength * np.arange(steps + 1) / steps
    got = np.unique(np.round(item.factor[..., 0], 3))
    assert got.size == steps + 1
    assert all(np.isclose(levels, g, atol=1e-3).any() for g in got)
    dark = item.band > 0
    pal = sc.palette
    expect = pal.colors[pal.quantize_index(src * item.factor, 0.0)]
    assert np.array_equal(out[dark], expect[dark])
    assert pal.is_palette_only(np.round(out[dark] * 255).astype(np.uint8)[:, None, :])
    ratio = item.factor[..., 0].astype(np.float64)
    # corners darkest, and darkening is monotonic along the diagonal from the centre
    assert np.isclose(ratio[0, 0], levels[-1]) and np.isclose(ratio[-1, -1], levels[-1])
    diag = item.band[np.arange(cy, 0, -1), np.linspace(cx, 0, cy).astype(int)]
    assert (np.diff(diag) >= 0).all()
    # band widths along the diagonal are ≥ 8 px (only the corner band may be cut short)
    runs = _runs(diag)
    assert [v for v, _ in runs] == list(range(steps + 1))
    assert all(n >= 8 for _, n in runs[:-1])
    if shape == "rect":
        row = _runs(item.band[cy, cx:])
        assert [v for v, _ in row] == list(range(steps + 1))
        assert all(n >= 8 for _, n in row[1:-1])


def test_vignette_steps_reduced_to_keep_bands_wide(sc: SceneCtx) -> None:
    item = build_effect(sc, VIG, {"steps": 8, "radius": 0.95})
    assert item.steps == 1  # (1 − 0.95) × half-diagonal ≈ 9 px → a single band
    item = build_effect(sc, VIG, {"steps": 4, "radius": 0.75})
    assert item.steps == 4
    item.apply(sc.frame(0), np.zeros((sc.h, sc.w, 3), np.float32))
    zero = build_effect(sc, VIG, {"strength": 0.0})
    src = _noise_frame(sc)
    assert np.array_equal(zero.apply(sc.frame(0), src), src)


def test_golden_vignette_call() -> None:
    sc4 = make_scene_ctx(make_spec_4k())
    item = get_effect(VIG)(name="vignette", strength=0.3)
    item.setup(sc4)
    src = np.full((sc4.h, sc4.w, 3), 0.4, np.float32)
    out = item.apply(sc4.frame(0), src)
    assert out[135, 240, 0] == pytest.approx(0.4)
    corner = sc4.palette.colors[
        sc4.palette.quantize_index(np.full((1, 1, 3), 0.4 * 0.7, np.float32), 0.0)
    ][0, 0]
    assert np.array_equal(out[0, 0], corner)
    assert item.steps == 4


# ================================================================================ bloom_lite
def _dot_frame(sc: SceneCtx, dots: dict[tuple[int, int], tuple[float, float, float]], bg=0.1):
    f = np.full((sc.h, sc.w, 3), bg, np.float32)
    for (y, x), c in dots.items():
        f[y, x] = c
    return f


def test_bloom_rings_only_around_bright_pixels(sc: SceneCtx) -> None:
    strength = 0.6
    item = build_effect(sc, BLOOM, {"threshold": 0.75, "rings": 2, "strength": strength})
    y, x = 60, 100
    white = (1.0, 1.0, 1.0)
    src = _dot_frame(sc, {(y, x): white, (20, 30): (0.7, 0.7, 0.7)})  # second dot below threshold
    keep = src.copy()
    out = item.apply(sc.frame(0), src)
    assert np.array_equal(src, keep)
    assert out.dtype == np.float32 and out.shape == src.shape
    changed = np.any(out != src, axis=-1)
    ys, xs = np.nonzero(changed)
    # only the 5×5 box minus its corners changed (ring 1: the 4-neighbours, ring 2: 16 px)
    assert ys.size == 20
    ring, _ = item.rings(src)
    assert (ring[y - 2 : y + 3, x - 2 : x + 3] == 1).sum() == 4
    assert (ring[y - 2 : y + 3, x - 2 : x + 3] == 2).sum() == 16
    assert (np.abs(ys - y) <= 2).all() and (np.abs(xs - x) <= 2).all()
    assert not changed[y, x]
    assert not changed[18:23, 28:33].any()
    bg = 0.1
    a1, a2 = strength * (1 - 1 / 3), strength * (1 - 2 / 3)
    for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
        assert out[yy, xx] == pytest.approx(bg + (1 - bg) * a1, abs=1e-6)
    for yy, xx in ((y - 2, x), (y + 2, x), (y - 1, x - 1), (y + 1, x + 1)):
        assert out[yy, xx] == pytest.approx(bg + (1 - bg) * a2, abs=1e-6)
    assert out[y - 3, x] == pytest.approx(bg)
    assert out[y - 2, x - 2] == pytest.approx(bg)  # corners of the 5×5 box are outside ring 2
    assert (out >= 0).all() and (out <= 1).all()


def test_bloom_carries_each_source_color(sc: SceneCtx) -> None:
    item = build_effect(sc, BLOOM, {"threshold": 0.75, "rings": 2, "strength": 0.5})
    warm, cool = (1.0, 0.9, 0.2), (0.6, 0.9, 1.0)
    src = _dot_frame(sc, {(40, 40): warm, (120, 200): cool})
    out = item.apply(sc.frame(0), src)
    ring, color = item.rings(src)
    assert ring[40, 40] == 0 and ring[41, 40] == 1 and ring[42, 40] == 2 and ring[43, 40] == 3
    assert np.allclose(color[41, 40], warm) and np.allclose(color[121, 200], cool)
    # each ring pixel moved toward its own source color: warm ring gets redder, cool ring bluer
    assert out[41, 40, 0] > out[41, 40, 2]
    assert out[121, 200, 2] > out[121, 200, 0]


def test_bloom_ramp_uses_ramp_entries(sc: SceneCtx) -> None:
    strength = 1.0
    item = build_effect(
        sc, BLOOM, {"threshold": 0.75, "rings": 2, "strength": strength, "ramp": "city"}
    )
    src = _dot_frame(sc, {(60, 100): (1.0, 1.0, 1.0)})
    out = item.apply(sc.frame(0), src)
    cols = sc.palette.ramp("city")
    bg = 0.1
    a1, a2 = strength * (1 - 1 / 3), strength * (1 - 2 / 3)
    assert np.allclose(out[61, 100], bg + (cols[-1] - bg) * a1, atol=1e-6)
    assert np.allclose(out[62, 100], bg + (cols[-2] - bg) * a2, atol=1e-6)


def test_bloom_no_bright_pixels_is_identity_and_pure(sc: SceneCtx) -> None:
    item = build_effect(sc, BLOOM, {"threshold": 0.75})
    src = _noise_frame(sc)  # max 0.6 < threshold
    assert luminance(src).max() < 0.75
    assert np.array_equal(item.apply(sc.frame(0), src), src)
    dots = _dot_frame(sc, {(50, 50): (1.0, 1.0, 1.0)})
    a = item.apply(sc.frame(0), dots).copy()
    item.apply(sc.frame(1), src)
    assert np.array_equal(item.apply(sc.frame(0), dots), a)
    with pytest.raises(EffectParamError):
        build_effect(sc, BLOOM, {"ramp": "nope"})
