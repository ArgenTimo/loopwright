"""``particles`` visual properties: stamps, region, exact colors, monotonic stepped motion,
loop-consistent velocity, twinkle, orbit/wander bounds."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import SceneCtx, Stack

EFFECT = "particles"


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _lit(out: np.ndarray) -> int:
    return int((out[..., 3] > 0).sum())


def _all_in_ramp(sc: SceneCtx, out: np.ndarray, ramp: str) -> bool:
    cols = sc.palette.ramp(ramp)
    lit = out[out[..., 3] > 0][:, :3]
    return all(any(np.array_equal(px, c) for c in cols) for px in np.unique(lit, axis=0))


def _wrapped_diffs(a: np.ndarray, b: np.ndarray, extent: int) -> np.ndarray:
    """(b - a) mod extent, per particle."""
    return np.mod(b.astype(np.int64) - a.astype(np.int64), extent)


# ----------------------------------------------------------------------------- stamps
@pytest.mark.parametrize(
    ("size", "rings", "pixels"),
    [(1, 0, 1), (2, 0, 4), (3, 0, 5), (1, 1, 5), (1, 2, 13), (2, 1, 12), (3, 1, 13)],
)
def test_single_particle_stamp_size(sc: SceneCtx, size: int, rings: int, pixels: int) -> None:
    item = build_effect(
        sc,
        EFFECT,
        {"count": 1, "size": size, "glow_rings": rings, "region": (40, 40, 200, 140)},
    )
    out = item.draw(sc.frame(0))
    assert _lit(out) == pixels


def test_core_is_lightest_ring_darker(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"count": 1, "glow_rings": 2, "region": (40, 40, 200, 140)})
    out = item.draw(sc.frame(0))
    xs, ys = item.positions(sc.frame(0))
    x, y = int(xs[0]) + item.x0, int(ys[0]) + item.y0
    cols = sc.palette.ramp("star")
    assert np.array_equal(out[y, x, :3], cols[-1])
    assert np.array_equal(out[y, x + 1, :3], cols[-2])
    assert np.array_equal(out[y, x + 2, :3], cols[-3])


def test_count_and_region(sc: SceneCtx) -> None:
    region = (30, 20, 200, 120)
    item = build_effect(sc, EFFECT, {"count": 80, "region": region, "wobble_px": 0})
    for f in (0, sc.n // 3):
        out = item.draw(sc.frame(f))
        ys, xs = np.nonzero(out[..., 3])
        x0, y0, x1, y1 = region
        assert (xs >= x0).all() and (xs < x1).all() and (ys >= y0).all() and (ys < y1).all()
        assert 60 <= ys.size <= 80  # a few random overlaps allowed


def test_colors_exact_and_alpha_binary(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"count": 60, "glow_rings": 1, "twinkle_cycles": 3})
    for f in (0, sc.n // 4, sc.n - 1):
        out = item.draw(sc.frame(f))
        assert _all_in_ramp(sc, out, "star")
        assert set(np.unique(out[..., 3]).tolist()) <= {0.0, 1.0}
        assert (out[out[..., 3] == 0][:, :3] == 0).all()


def test_empty_region_rejected(sc: SceneCtx) -> None:
    item = get_effect(EFFECT)(name="p", region=(400, 0, 500, 10))
    with pytest.raises(EffectParamError, match="region"):
        item.setup(sc)


# ----------------------------------------------------------------------------- motion
def test_fall_is_monotonic_and_stepped(sc: SceneCtx) -> None:
    """(a) y never goes backwards between consecutive frames (no pixel shimmer)."""
    item = build_effect(
        sc, EFFECT, {"kind": "fall", "count": 50, "speed_cycles": 1, "speed_spread": 3}
    )
    _, prev = item.positions(sc.frame(0))
    max_step = int(np.ceil(3 * item.rh / sc.n)) + 1
    for f in range(1, sc.n):
        _, cur = item.positions(sc.frame(f))
        d = _wrapped_diffs(prev, cur, item.rh)
        assert (d <= max_step).all(), f"frame {f}: backwards or jump: {d.max()}"
        prev = cur


def test_wrap_around_matches_per_frame_velocity(sc: SceneCtx) -> None:
    """(b) frame N-1 → frame 0 advances by the same per-frame velocity (no seam jump)."""
    item = build_effect(
        sc,
        EFFECT,
        {"kind": "fall", "count": 50, "speed_cycles": 2, "speed_spread": 2, "wobble_px": 0},
    )
    _, last = item.positions(sc.frame(sc.n - 1))
    _, first = item.positions(sc.frame(0))
    v = item.k * item.rh / sc.n  # px per frame per particle
    d = _wrapped_diffs(last, first, item.rh)
    assert (np.abs(d - v) <= 1.0).all()
    # and each particle actually moved during the loop (total distance = k·rh)
    _, mid = item.positions(sc.frame(sc.n // 4))
    assert (_wrapped_diffs(first, mid, item.rh) > 0).any()


@pytest.mark.parametrize(
    ("kind", "axis", "sign"), [("fall", 1, 1), ("rise", 1, -1), ("drift", 0, 1)]
)
def test_direction(sc: SceneCtx, kind: str, axis: int, sign: int) -> None:
    item = build_effect(sc, EFFECT, {"kind": kind, "count": 20, "wobble_px": 0, "speed_spread": 1})
    extent = item.rh if axis else item.rw
    a = item.positions(sc.frame(0))[axis]
    b = item.positions(sc.frame(sc.n // 8))[axis]
    d = _wrapped_diffs(a, b, extent) if sign > 0 else _wrapped_diffs(b, a, extent)
    expected = extent / 8
    assert (np.abs(d - expected) <= 1).all()


def test_speed_spread_gives_integer_multiples(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"kind": "drift", "count": 200, "speed_cycles": 2, "speed_spread": 3}
    )
    assert set(np.unique(item.k).tolist()) == {2, 4, 6}


def test_zero_speed_is_static(sc: SceneCtx) -> None:
    for kind in ("fall", "orbit", "wander"):
        item = build_effect(
            sc, EFFECT, {"kind": kind, "count": 20, "speed_cycles": 0, "wobble_px": 0}
        )
        a = item.draw(sc.frame(0)).copy()
        assert np.array_equal(a, item.draw(sc.frame(sc.n // 3)))


def test_wobble_changes_lateral_axis_only(sc: SceneCtx) -> None:
    still = build_effect(sc, EFFECT, {"kind": "fall", "count": 20, "wobble_px": 0})
    sway = build_effect(sc, EFFECT, {"kind": "fall", "count": 20, "wobble_px": 4})
    xs_a, ys_a = still.positions(sc.frame(sc.n // 5))
    xs_b, ys_b = sway.positions(sc.frame(sc.n // 5))
    assert np.array_equal(ys_a, ys_b)
    d = np.minimum(_wrapped_diffs(xs_a, xs_b, still.rw), _wrapped_diffs(xs_b, xs_a, still.rw))
    assert (d <= 4).all()
    assert not np.array_equal(xs_a, xs_b)


def test_orbit_stays_within_radius(sc: SceneCtx) -> None:
    item = build_effect(
        sc,
        EFFECT,
        {"kind": "orbit", "count": 30, "orbit_radius_px": 5, "region": (20, 20, 300, 160)},
    )
    seen = np.zeros((30, sc.n // 10, 2), np.int64)
    for i, f in enumerate(range(0, sc.n, 10)):
        xs, ys = item.positions(sc.frame(f))
        seen[:, i, 0], seen[:, i, 1] = xs, ys
    span = seen.max(1) - seen.min(1)
    assert (span <= 2 * 5 + 1).all() and (span.max(1) >= 2).all()


def test_wander_stays_within_excursion(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"kind": "wander", "count": 30, "wander_px": 8, "region": (20, 20, 300, 160)}
    )
    for f in (0, sc.n // 7, sc.n // 2):
        xs, ys = item.positions(sc.frame(f))
        assert (np.abs(xs - item.base_x) <= 8).all() and (np.abs(ys - item.base_y) <= 8).all()
    a = item.positions(sc.frame(0))
    b = item.positions(sc.frame(sc.n // 3))
    assert not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


def test_twinkle_steps_colors_and_hides_at_trough(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"count": 1, "twinkle_cycles": 2, "speed_cycles": 0, "wobble_px": 0}
    )
    cols = sc.palette.ramp("star")
    seen_idx: set[int] = set()
    hidden = 0
    for f in range(0, sc.n, 4):
        out = item.draw(sc.frame(f))
        lit = out[out[..., 3] > 0][:, :3]
        if lit.shape[0] == 0:
            hidden += 1
            continue
        seen_idx.add(next(i for i, c in enumerate(cols) if np.array_equal(lit[0], c)))
    assert seen_idx == set(range(len(cols)))
    assert 0 < hidden < sc.n // 4 // 4


def test_kinds_differ_and_names_seed_positions(sc: SceneCtx) -> None:
    cls = get_effect(EFFECT)
    a, b = cls(name="p_a", count=30), cls(name="p_b", count=30)
    a.setup(sc)
    b.setup(sc)
    assert not np.array_equal(a.draw(sc.frame(0))[..., 3], b.draw(sc.frame(0))[..., 3])


def test_allowed_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset(s for s in Stack if s != Stack.POST) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="p", count=0)
    with pytest.raises(EffectParamError):
        cls(name="p", kind="teleport")
