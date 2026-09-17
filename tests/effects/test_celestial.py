"""``celestial_body`` visual properties: disk geometry (also partly off-frame), exact ramp
colors, lighting direction, seamless stepped rotation, city lights on the night side,
atmosphere rim, rings in front of the near half only, gas-giant bands."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import SceneCtx, Stack

EFFECT = "celestial_body"
BASE = {"center": (160, 90), "radius": 50, "terminator_angle_deg": 0.0}


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _disk(sc: SceneCtx, cx: int, cy: int, r: float) -> np.ndarray:
    ys, xs = np.mgrid[0 : sc.h, 0 : sc.w]
    return (xs - cx) ** 2 + (ys - cy) ** 2 <= r * r


def _colors(out: np.ndarray) -> set[tuple[float, ...]]:
    return {tuple(px) for px in np.unique(out[out[..., 3] > 0][:, :3], axis=0)}


def _ramp_set(sc: SceneCtx, *ramps: str) -> set[tuple[float, ...]]:
    return {tuple(c) for r in ramps for c in sc.palette.ramp(r)}


def test_disk_geometry_and_exact_colors(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, BASE)
    out = item.draw(sc.frame(0))
    assert np.array_equal(out[..., 3] == 1.0, _disk(sc, 160, 90, 50))
    assert set(np.unique(out[..., 3]).tolist()) == {0.0, 1.0}
    assert _colors(out) <= _ramp_set(sc, "planet_day", "planet_night")
    assert len(_colors(out)) >= 4  # shading actually steps through the ramps


def test_partly_off_frame_planet_is_clipped_not_dropped() -> None:
    sc = ctx_for(EFFECT, big=True)  # 480x270 like the golden scene
    item = build_effect(sc, EFFECT, {"center": (318, 236), "radius": 170, "atmosphere_rim": True})
    out = item.draw(sc.frame(0))
    assert np.array_equal(out[..., 3] == 1.0, _disk(sc, 318, 236, 170))
    assert out[sc.h - 1, 318, 3] == 1.0  # runs off the bottom edge
    assert out[60, 318, 3] == 0.0  # sky above the planet


def test_lit_side_follows_terminator_angle(sc: SceneCtx) -> None:
    def lum_halves(angle: float) -> tuple[float, float]:
        out = build_effect(sc, EFFECT, {**BASE, "terminator_angle_deg": angle}).draw(sc.frame(0))
        lum = out[..., :3].mean(-1)
        m = out[..., 3] > 0
        left = lum[m & (np.arange(sc.w)[None, :] < 160)].mean()
        right = lum[m & (np.arange(sc.w)[None, :] > 160)].mean()
        return float(left), float(right)

    left, right = lum_halves(0.0)  # lit from the right
    assert right > left * 1.5
    left, right = lum_halves(180.0)  # lit from the left
    assert left > right * 1.5
    # night side uses the night ramp's darkest entry over most of its area
    out = build_effect(sc, EFFECT, BASE).draw(sc.frame(0))
    dark = sc.palette.color("planet_night", 0)
    night_px = out[_disk(sc, 160, 90, 50) & (np.arange(sc.w)[None, :] < 130)]
    assert (night_px[:, :3] == dark).all(1).mean() > 0.6


def test_rotation_is_seamless_stepped_and_slow(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {**BASE, "rotation_cycles": 1})
    f0 = item.draw(sc.frame(0)).copy()
    fh = item.draw(sc.frame(sc.n // 2)).copy()
    assert np.array_equal(f0[..., 3], fh[..., 3])  # silhouette never changes
    assert not np.array_equal(f0, fh)  # surface turned
    # consecutive frames differ by at most a small fraction of the disk (slow, whole texels)
    f1 = item.draw(sc.frame(1))
    changed = (f0[..., :3] != f1[..., :3]).any(-1).sum()
    assert changed < 0.05 * (f0[..., 3] > 0).sum()
    # φ = 1.0 renders exactly like φ = 0
    from loopwright.engine.ctx import FrameCtx

    assert np.array_equal(f0, item.draw(FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)))


def test_zero_rotation_is_static(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {**BASE, "rotation_cycles": 0, "city_lights": True})
    a = item.draw(sc.frame(0)).copy()
    for f in (1, sc.n // 3, sc.n - 1):
        assert np.array_equal(a, item.draw(sc.frame(f)))


def test_city_lights_only_on_the_night_side_and_rotate(sc: SceneCtx) -> None:
    params = {**BASE, "city_lights": True, "city_count": 400, "rotation_cycles": 1}
    item = build_effect(sc, EFFECT, params)
    city = _ramp_set(sc, "city")
    seen = set()
    for f in (0, sc.n // 4, sc.n // 2):
        out = item.draw(sc.frame(f))
        is_city = np.zeros((sc.h, sc.w), bool)
        for c in city:
            is_city |= (out[..., :3] == np.asarray(c, np.float32)).all(-1)
        ys, xs = np.nonzero(is_city)
        assert ys.size >= 10
        assert (xs < 160).all()  # lit from the right: cities only left of the terminator
        seen.add(tuple(sorted(zip(ys.tolist(), xs.tolist(), strict=True))))
    assert len(seen) == 3  # lights moved with the surface
    off = build_effect(sc, EFFECT, {**BASE, "city_lights": False}).draw(sc.frame(0))
    assert not (_colors(off) & city)


def test_atmosphere_rim_on_lit_limb_only(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {**BASE, "atmosphere_rim": True})
    out = item.draw(sc.frame(0))
    top = sc.palette.color("planet_day", -1)
    ys, xs = np.nonzero((out[..., :3] == top).all(-1) & (out[..., 3] > 0))
    r = np.hypot(xs - 160, ys - 90)
    limb = r > 49.0
    assert limb.sum() >= 40  # a visible arc of rim pixels
    assert (xs[limb] > 160).all()  # only on the lit (right) limb
    plain = build_effect(sc, EFFECT, BASE).draw(sc.frame(0))
    ys2, xs2 = np.nonzero((plain[..., :3] == top).all(-1) & (plain[..., 3] > 0))
    assert (np.hypot(xs2 - 160, ys2 - 90) > 49.0).sum() < limb.sum()


def test_rings_in_front_of_near_half_behind_far_half(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {**BASE, "rings": True, "ring_ramp": "star"})
    out = item.draw(sc.frame(0))
    ring = np.zeros((sc.h, sc.w), bool)
    for c in sc.palette.ramp("star"):
        ring |= (out[..., :3] == c).all(-1) & (out[..., 3] > 0)
    disk = _disk(sc, 160, 90, 50)
    _ys, xs = np.nonzero(ring)
    assert (xs < 110).any() and (xs > 210).any()  # extends well beyond the disk on both sides
    assert (ring & disk & (np.arange(sc.h)[:, None] > 90)).any()  # over the lower half
    assert not (ring & disk & (np.arange(sc.h)[:, None] < 90)).any()  # hidden behind the top
    assert set(np.unique(out[..., 3]).tolist()) <= {0.0, 0.5, 1.0}
    assert _colors(out) <= _ramp_set(sc, "planet_day", "planet_night", "star")


def test_bands_change_texture(sc: SceneCtx) -> None:
    a = build_effect(sc, EFFECT, {**BASE, "bands": 0}).draw(sc.frame(0))
    b = build_effect(sc, EFFECT, {**BASE, "bands": 5}).draw(sc.frame(0))
    assert np.array_equal(a[..., 3], b[..., 3])
    assert not np.array_equal(a, b)
    assert _colors(b) <= _ramp_set(sc, "planet_day", "planet_night")


def test_fully_off_frame_is_transparent(sc: SceneCtx) -> None:
    out = build_effect(sc, EFFECT, {"center": (-500, -500), "radius": 20}).draw(sc.frame(0))
    assert not out.any()


def test_bad_ramp_rejected(sc: SceneCtx) -> None:
    with pytest.raises(EffectParamError, match="ramp"):
        get_effect(EFFECT)(name="p", ramp_day="nope").setup(sc)


def test_allowed_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="p", stack=Stack.EXTERIOR_NEAR)
