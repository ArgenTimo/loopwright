"""``light_shafts`` visual properties: count and placement, integer parallelogram geometry,
banded intensity across the shaft, stepped alpha, pulse through ramp entries, integer sway."""

from __future__ import annotations

import numpy as np
import pytest
from tests.helpers import RAMPS, make_spec

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import FrameCtx, SceneCtx
from loopwright.engine.scene_loader import make_scene_ctx

EFFECT = "light_shafts"
SHAFT = ["#123a55", "#4a9ab8", "#a0e0f0"]


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    pal = {"name": "t", "ramps": {**RAMPS, "shaft": SHAFT}}
    return make_scene_ctx(make_spec(palette=pal))


def _build(sc: SceneCtx, **params):
    item = get_effect(EFFECT)(name="rays", **params)
    item.setup(sc)
    return item


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """[(start, end)) of contiguous True runs."""
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def test_count_geometry_and_extent_vertical(sc: SceneCtx) -> None:
    n, w, ln, yt = 4, 10, 60, 20
    item = _build(
        sc,
        count=n,
        x_range=(20, 300),
        angle_deg=0,
        width_px=w,
        length_px=ln,
        y_top=yt,
        pulse_cycles=0,
    )
    out = item.draw(sc.frame(0))
    lit = out[..., 3] > 0
    runs = _runs(lit[yt])
    assert len(runs) == n
    assert all(b - a == w for a, b in runs)
    assert [a for a, _ in runs] == sorted(item.xs.tolist())
    assert not lit[:yt].any()
    ys = np.nonzero(lit.any(axis=1))[0]
    assert ys.max() == yt + item.lengths.max() - 1
    assert item.lengths.min() >= int(0.7 * ln) and item.lengths.max() <= ln
    # vertical shafts: identical columns on every row of the shortest shaft
    for r in range(yt, yt + item.lengths.min()):
        assert np.array_equal(lit[r], lit[yt])


def test_slant_shifts_whole_pixels_per_row(sc: SceneCtx) -> None:
    item = _build(
        sc,
        count=1,
        x_range=(100, 101),
        angle_deg=45,
        width_px=6,
        length_px=40,
        y_top=10,
        pulse_cycles=0,
    )
    lit = item.draw(sc.frame(0))[..., 3] > 0
    x0 = int(item.xs[0])
    for j in range(item.lengths[0]):
        (run,) = _runs(lit[10 + j])
        assert run == (x0 + j, x0 + j + 6)  # tan 45° = 1 px per row, integer


def test_banded_intensity_across_and_stepped_alpha(sc: SceneCtx) -> None:
    steps, strength, w = 3, 0.6, 12
    item = _build(
        sc,
        count=1,
        x_range=(100, 101),
        angle_deg=0,
        width_px=w,
        length_px=50,
        y_top=0,
        steps=steps,
        strength=strength,
        pulse_cycles=0,
    )
    out = item.draw(sc.frame(0))
    x0 = int(item.xs[0])
    a = out[0, x0 : x0 + w, 3]
    lvl = np.rint(a / strength * steps).astype(int)
    assert np.array_equal(lvl, lvl[::-1])  # symmetric across the shaft
    assert lvl.max() == steps and lvl.min() == 1
    assert (np.diff(lvl[: w // 2]) >= 0).all()  # edge → center brightens monotonically
    want = {round(strength * k / steps, 5) for k in range(steps + 1)}
    assert {round(float(v), 5) for v in np.unique(out[..., 3])} <= want
    cols = sc.palette.ramp("shaft")
    for k in range(1, steps + 1):
        m = np.isclose(out[..., 3], strength * k / steps)
        assert np.all(out[m][:, :3] == cols[k - 1])
    # the tail is dimmer than the head (stepped fade along the length)
    tail = out[item.lengths[0] - 1, x0 : x0 + w, 3]
    assert tail.max() < a.max()


def test_pulse_steps_through_levels_and_closes(sc: SceneCtx) -> None:
    w = 9
    item = _build(sc, count=1, x_range=(100, 101), angle_deg=0, width_px=w, y_top=0, pulse_cycles=2)
    cx = int(item.xs[0]) + w // 2
    frames = range(0, sc.n, sc.n // 24)
    head = np.array([item.draw(sc.frame(f))[0, cx, 3] for f in frames])
    assert len(np.unique(head)) >= 2  # the center level steps down and up over the loop
    assert head.max() == np.float32(0.5) and head.min() >= np.float32(0.5 / 3)
    pulses = np.array([item.pulse(sc.frame(f)) for f in frames])
    assert (pulses >= 0.45 - 1e-6).all() and (pulses <= 1.0 + 1e-6).all()
    probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
    assert np.array_equal(item.pulse(probe), item.pulse(sc.frame(0)))
    assert np.array_equal(item.draw(sc.frame(0)).copy(), item.draw(probe))
    still = _build(sc, count=2, pulse_cycles=0)
    assert np.array_equal(still.draw(sc.frame(0)).copy(), still.draw(sc.frame(sc.n // 3)))


def test_sway_is_integer_and_bounded(sc: SceneCtx) -> None:
    amp = 3
    item = _build(sc, count=3, x_range=(20, 300), angle_deg=0, sway_px=amp, sway_cycles=1)
    seen = set()
    for f in range(0, sc.n, sc.n // 16):
        dx = item.shaft_x(sc.frame(f)) - item.xs
        assert dx.dtype.kind == "i" and (np.abs(dx) <= amp).all()
        seen.update(dx.tolist())
    assert len(seen) > 1
    probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
    assert np.array_equal(item.shaft_x(probe), item.shaft_x(sc.frame(0)))
    still = _build(sc, count=2, sway_px=0)
    assert (still.shaft_x(sc.frame(sc.n // 4)) == still.xs).all()


def test_offframe_shafts_are_clipped(sc: SceneCtx) -> None:
    item = _build(sc, count=2, x_range=(-40, 700), angle_deg=-30, length_px=400)
    out = item.draw(sc.frame(0))
    assert out.shape == (sc.h, sc.w, 4)
    assert np.isfinite(out).all()


def test_bad_x_range_rejected(sc: SceneCtx) -> None:
    with pytest.raises(EffectParamError, match="x_range"):
        _build(sc, x_range=(100, 100))
