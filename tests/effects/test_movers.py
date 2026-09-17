"""``moving_silhouette`` visual properties: schedule windows, path geometry, integer monotonic
motion, auto flip, silhouette vs. colored sprites, scaling and parameter validation."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import SceneCtx, Stack

EFFECT = "moving_silhouette"
LINE = {
    "sprite": "satellite_small",
    "path": "line",
    "start": (40, 70),
    "end": (280, 44),
    "schedule_count": 1,
    "duration_frames": 120,
    "min_gap_frames": 60,
}


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _bbox(out: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(out[..., 3] > 0)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _centre(out: np.ndarray) -> tuple[float, float]:
    x0, y0, x1, y1 = _bbox(out)  # type: ignore[misc]
    return (x0 + x1) / 2, (y0 + y1) / 2


def test_visible_exactly_during_the_window(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, LINE)
    start, dur = item.sched.window_frames(0)
    visible = [f for f in range(sc.n) if item.draw(sc.frame(f))[..., 3].any()]
    assert len(visible) == dur == 120
    assert sorted((f - start) % sc.n for f in visible) == list(range(dur))


def test_line_path_positions_and_monotonic_motion(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, LINE)
    start, dur = item.sched.window_frames(0)
    prev_x = -1
    for k in range(0, dur, 3):
        fc = sc.frame((start + k) % sc.n)
        out = item.draw(fc)
        t = k / dur
        ex = 40 + (280 - 40) * t
        ey = 70 + (44 - 70) * t
        cx, cy = _centre(out)
        assert abs(cx - ex) <= 1.5 and abs(cy - ey) <= 1.5
        x0 = _bbox(out)[0]  # type: ignore[index]
        assert x0 >= prev_x  # never steps backwards (stepped, monotonic)
        prev_x = x0
    assert prev_x > 200


def test_silhouette_is_flat_ramp_color_and_shape_matches_sprite(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {**LINE, "ramp": "star", "color_index": 1})
    start, _ = item.sched.window_frames(0)
    out = item.draw(sc.frame((start + 30) % sc.n))
    x0, y0, x1, y1 = _bbox(out)  # type: ignore[misc]
    crop = out[y0 : y1 + 1, x0 : x1 + 1]
    spr = sc.sprites.silhouette("satellite_small")
    assert np.array_equal(crop[..., 3] > 0, spr.mask)
    lit = crop[crop[..., 3] > 0]
    assert (lit[:, :3] == sc.palette.color("star", 1)).all()
    assert set(np.unique(out[..., 3]).tolist()) == {0.0, 1.0}


def test_colored_uses_the_sprites_own_ramps(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {**LINE, "colored": True})
    start, _ = item.sched.window_frames(0)
    out = item.draw(sc.frame((start + 30) % sc.n))
    lit = np.unique(out[out[..., 3] > 0][:, :3], axis=0)
    want = {tuple(sc.palette.color(r, i)) for r, i in (("hull", 1), ("hull", 3), ("led", 2))}
    assert {tuple(px) for px in lit} == want


def test_auto_flip_when_moving_left(sc: SceneCtx) -> None:
    right = build_effect(sc, EFFECT, LINE)
    left = build_effect(sc, EFFECT, {**LINE, "start": (280, 70), "end": (40, 44)})
    forced = build_effect(
        sc, EFFECT, {**LINE, "start": (280, 70), "end": (40, 44), "flip_x": False}
    )
    assert np.array_equal(left.sprite.mask, right.sprite.mask[:, ::-1])
    assert np.array_equal(forced.sprite.mask, right.sprite.mask)


def test_scale_two_quadruples_pixels(sc: SceneCtx) -> None:
    one = build_effect(sc, EFFECT, LINE)
    two = build_effect(sc, EFFECT, {**LINE, "scale": 2})
    start, _ = one.sched.window_frames(0)
    fc = sc.frame((start + 40) % sc.n)
    n1 = int((one.draw(fc)[..., 3] > 0).sum())
    n2 = int((two.draw(fc)[..., 3] > 0).sum())
    assert n2 == 4 * n1 > 0


def test_arc_and_sine_offsets(sc: SceneCtx) -> None:
    flat = {**LINE, "start": (40, 100), "end": (280, 100), "amplitude_px": 20}
    arc = build_effect(sc, EFFECT, {**flat, "path": "arc"})
    sine = build_effect(sc, EFFECT, {**flat, "path": "sine", "sine_cycles": 2})
    line = build_effect(sc, EFFECT, {**flat, "path": "line"})
    assert line.position(0.5) == (160, 100)
    assert arc.position(0.5) == (160, 80)  # bulges upward by amplitude at mid-travel
    assert arc.position(0.0)[1] == 100 and abs(arc.position(0.999)[1] - 100) <= 1
    assert sine.position(0.125) == (70, 120)  # first crest of 2 periods: +amplitude
    assert sine.position(0.375)[1] == 80
    assert sine.position(0.5)[1] in (99, 100)  # back on the line at half travel


def test_no_windows_is_always_transparent(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {**LINE, "schedule_count": 0})
    for f in (0, sc.n // 2, sc.n - 1):
        assert not item.draw(sc.frame(f)).any()


def test_two_passes_do_not_overlap(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {**LINE, "schedule_count": 2, "duration_frames": 100, "min_gap_frames": 50}
    )
    visible = sum(1 for f in range(sc.n) if item.draw(sc.frame(f))[..., 3].any())
    assert visible == 200


def test_invalid_params_rejected(sc: SceneCtx) -> None:
    cls = get_effect(EFFECT)
    with pytest.raises(EffectParamError, match="sprite"):
        cls(name="m", sprite="no_such_sprite").setup(sc)
    with pytest.raises(EffectParamError, match="cannot fit"):
        cls(name="m", schedule_count=3, duration_frames=200, min_gap_frames=100).setup(sc)
    with pytest.raises(EffectParamError, match="color_index"):
        cls(name="m", color_index=6).setup(sc)


def test_allowed_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="m", stack=Stack.GLASS)
