"""``rain_streaks`` visual properties: streak geometry, region wrap, depth layers, monotonic
stepped fall, loop-consistent velocity."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.effects import EffectParamError, get_effect
from loopwright.effects.rain import streak_stamp
from loopwright.engine import SceneCtx, Stack

EFFECT = "rain_streaks"
REGION = (40, 20, 280, 160)  # 240 × 140


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _one_streak(sc: SceneCtx, **params):
    """A region small enough that density gives exactly one streak."""
    p = {"density": 1 / (240 * 140), "region": REGION, "layers": 1, **params}
    return build_effect(sc, EFFECT, p)


def test_streak_stamp_geometry() -> None:
    dys, dxs = streak_stamp(6, 0.0)
    assert dxs.tolist() == [0] * 6 and sorted(dys.tolist()) == [-5, -4, -3, -2, -1, 0]
    dys, dxs = streak_stamp(6, 45.0)
    assert (dys == dxs).all() and 4 <= len(dys) <= 6  # diagonal (path length 6), up-left
    dys, dxs = streak_stamp(4, -45.0)
    assert (dys == -dxs).all()


def test_single_vertical_streak(sc: SceneCtx) -> None:
    item = _one_streak(sc, angle_deg=0, length_px=6, speed_cycles=1)
    assert item.k.size == 1
    out = item.draw(sc.frame(sc.n // 2))
    ys, xs = np.nonzero(out[..., 3])
    assert ys.size == 6 and len(set(xs.tolist())) == 1


def test_pixels_inside_region_and_colors_exact(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.01, "region": REGION, "layers": 2})
    cols = sc.palette.ramp("rain")
    x0, y0, x1, y1 = REGION
    for f in (0, sc.n // 3, sc.n - 1):
        out = item.draw(sc.frame(f))
        ys, xs = np.nonzero(out[..., 3])
        assert ys.size > 0
        assert (xs >= x0).all() and (xs < x1).all() and (ys >= y0).all() and (ys < y1).all()
        lit = out[out[..., 3] > 0][:, :3]
        uniq = np.unique(lit, axis=0)
        assert all(any(np.array_equal(px, c) for c in cols) for px in uniq)
        assert set(np.unique(out[..., 3]).tolist()) <= {0.0, 1.0}
        assert len(uniq) == 2  # two depth layers → two ramp entries


def test_layers_use_darker_entries_and_slower_speeds(sc: SceneCtx) -> None:
    item = build_effect(
        sc,
        EFFECT,
        {"density": 0.01, "region": REGION, "layers": 3, "speed_cycles": 24, "length_px": 6},
    )
    ks = [g[1] for g in item.groups]
    cis = [g[4] for g in item.groups]
    lengths = [len(g[2]) for g in item.groups]
    assert ks == [8, 16, 24]
    n = len(sc.palette.ramp("rain"))
    assert cis == [n - 3, n - 2, n - 1]
    assert lengths[0] <= lengths[1] <= lengths[2] == 6


def test_count_matches_density(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"density": 0.005, "region": REGION, "layers": 1, "length_px": 1}
    )
    assert item.k.size == round(0.005 * 240 * 140)
    out = item.draw(sc.frame(0))
    assert 0.9 * item.k.size <= (out[..., 3] > 0).sum() <= item.k.size


def test_fall_is_monotonic_and_stepped(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"density": 0.003, "region": REGION, "layers": 2, "speed_cycles": 12}
    )
    rh = item.rh
    _, prev = item.heads(sc.frame(0))
    max_step = int(np.ceil(12 * rh / sc.n)) + 1
    for f in range(1, sc.n):
        _, cur = item.heads(sc.frame(f))
        d = np.mod(cur - prev, rh)
        assert (d <= max_step).all(), f"frame {f}"
        prev = cur


def test_wrap_around_matches_velocity(sc: SceneCtx) -> None:
    item = build_effect(
        sc,
        EFFECT,
        {"density": 0.003, "region": REGION, "layers": 2, "speed_cycles": 12, "angle_deg": 15},
    )
    xs0, ys0 = item.heads(sc.frame(0))
    xs1, ys1 = item.heads(sc.frame(sc.n - 1))
    v = item.k * item.rh / sc.n
    assert (np.abs(np.mod(ys0 - ys1, item.rh) - v) <= 1).all()
    vx = item.kx * item.rw / sc.n
    assert (np.abs(np.mod(xs0 - xs1, item.rw) - vx) <= 1).all()
    assert (item.kx > 0).all()  # a 15° slant is a positive whole number of widths per loop


def test_streak_wraps_inside_region(sc: SceneCtx) -> None:
    """A streak whose head sits near the region top shows its tail at the region bottom."""
    item = _one_streak(sc, angle_deg=0, length_px=8, speed_cycles=1)
    _, y0, _, y1 = REGION
    found = False
    for f in range(sc.n):
        _, ys = item.heads(sc.frame(f))
        if int(ys[0]) == 2:
            out = item.draw(sc.frame(f))
            rows = set(np.nonzero(out[..., 3])[0].tolist())
            assert rows == {y0, y0 + 1, y0 + 2, y1 - 1, y1 - 2, y1 - 3, y1 - 4, y1 - 5}
            found = True
            break
    assert found


def test_zero_density_is_empty(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.0})
    assert not item.draw(sc.frame(0))[..., 3].any()


def test_frozen_when_speed_zero(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.003, "speed_cycles": 0})
    a = item.draw(sc.frame(0)).copy()
    assert np.array_equal(a, item.draw(sc.frame(sc.n // 2)))


def test_allowed_stacks_and_validation(sc: SceneCtx) -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_NEAR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="r", layers=4)
    with pytest.raises(EffectParamError, match="region"):
        cls(name="r", region=(500, 0, 600, 10)).setup(sc)
