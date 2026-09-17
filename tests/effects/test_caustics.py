"""``caustics`` visual properties: stepped alpha levels, exact ramp colors, region, coverage,
integer-tile drift that closes at φ=1."""

from __future__ import annotations

import numpy as np
import pytest
from tests.helpers import RAMPS, make_spec

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import FrameCtx, SceneCtx, Stack
from loopwright.engine import periodic as P
from loopwright.engine.scene_loader import make_scene_ctx

EFFECT = "caustics"
CAUSTIC = ["#1e5a78", "#4a9ab8", "#a0e0f0"]


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    pal = {"name": "t", "ramps": {**RAMPS, "caustic": CAUSTIC}}
    return make_scene_ctx(make_spec(palette=pal))


def _build(sc: SceneCtx, **params):
    item = get_effect(EFFECT)(name="caus", **params)
    item.setup(sc)
    return item


def test_alpha_is_stepped_and_colors_are_ramp_entries(sc: SceneCtx) -> None:
    steps, strength = 3, 0.6
    item = _build(sc, steps=steps, strength=strength)
    cols = sc.palette.ramp("caustic")
    for f in (0, sc.n // 3):
        out = item.draw(sc.frame(f))
        want = {round(strength * k / steps, 5) for k in range(steps + 1)}
        assert {round(float(a), 5) for a in np.unique(out[..., 3])} <= want
        assert len(np.unique(out[..., 3])) == steps + 1  # every level occurs
        for lvl in range(1, steps + 1):
            m = np.isclose(out[..., 3], strength * lvl / steps)
            assert np.all(out[m][:, :3] == cols[lvl - 1]), lvl  # level ↔ ramp entry
        assert (out[out[..., 3] == 0][:, :3] == 0).all()


def test_coverage_is_moderate(sc: SceneCtx) -> None:
    item = _build(sc)
    for f in (0, sc.n // 2):
        frac = (item.draw(sc.frame(f))[..., 3] > 0).mean()
        assert 0.1 <= frac <= 0.4, frac
    lvl = item.levels(sc.frame(0))
    # brightest level is the rarest, and nested inside the wider ones
    assert (lvl == 3).sum() < (lvl >= 1).sum()


def test_region_confines_output(sc: SceneCtx) -> None:
    region = (40, 20, 200, 120)
    item = _build(sc, region=region)
    out = item.draw(sc.frame(0))
    ys, xs = np.nonzero(out[..., 3])
    x0, y0, x1, y1 = region
    assert (xs >= x0).all() and (xs < x1).all() and (ys >= y0).all() and (ys < y1).all()
    with pytest.raises(EffectParamError, match="empty"):
        _build(sc, region=(100, 100, 100, 150))


def test_drift_is_integer_tile_scroll_and_closed(sc: SceneCtx) -> None:
    item = _build(sc, scale=0.5, cycles=1)
    assert item.period == round(sc.w * 0.5)
    half = sc.frame(sc.n // 2)
    assert item.drift(sc.frame(0)) == (0, 0)
    assert item.drift(half) == (P.scroll(half.phase, item.period, 1), item.period // 2 // 2)
    probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
    assert item.drift(probe) == (0, 0)
    assert np.array_equal(item.draw(sc.frame(0)).copy(), item.draw(probe))
    assert not np.array_equal(item.draw(sc.frame(0)).copy(), item.draw(half))
    still = _build(sc, cycles=0)
    assert still.drift(half) == (0, 0)


def test_single_step_is_binary(sc: SceneCtx) -> None:
    item = _build(sc, steps=1, strength=0.4)
    out = item.draw(sc.frame(0))
    assert set(np.unique(out[..., 3]).tolist()) == {0.0, np.float32(0.4)}
    lit = out[out[..., 3] > 0][:, :3]
    assert np.all(lit == sc.palette.color("caustic", -1))


def test_stacks_and_unknown_ramp(sc: SceneCtx) -> None:
    cls = get_effect(EFFECT)
    assert Stack.INTERIOR in cls.STACKS and Stack.EXTERIOR_FAR in cls.STACKS
    with pytest.raises(EffectParamError, match="nope"):
        _build(sc, ramp="nope")
