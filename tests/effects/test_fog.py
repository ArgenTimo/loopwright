"""``fog_band`` visual properties: band rows, stepped alpha levels, exact colors, drift and
exact closure for non-integer scales."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.checks import contracts as C
from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import SceneCtx, Stack
from loopwright.engine.ctx import FrameCtx

EFFECT = "fog_band"


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def test_only_band_rows_are_touched(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"y_range": (60, 120), "density": 0.8})
    for f in (0, sc.n // 3):
        out = item.draw(sc.frame(f))
        assert not out[:60].any() and not out[120:].any()
        assert out[60:120, :, 3].max() > 0
        assert out[60:120, :, 3].mean() > 0.05


def test_alpha_levels_are_stepped(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"y_range": (40, 140), "density": 0.6, "steps": 4})
    allowed = {0.0, 0.15, 0.3, 0.45, 0.6}
    seen: set[float] = set()
    for f in (0, sc.n // 5, sc.n // 2):
        vals = set(
            np.round(np.unique(item.draw(sc.frame(f))[..., 3]).astype(np.float64), 5).tolist()
        )
        assert vals <= allowed, vals
        seen |= vals
    assert len(seen) >= 4


def test_colors_exact_ramp_entries_and_transparent_black(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"y_range": (40, 140), "density": 0.9, "steps": 6})
    cols = sc.palette.ramp("fog")
    out = item.draw(sc.frame(11))
    lit = out[out[..., 3] > 0][:, :3]
    uniq = np.unique(lit, axis=0)
    assert all(any(np.array_equal(px, c) for c in cols) for px in uniq)
    assert len(uniq) >= 2  # denser fog uses lighter entries
    assert (out[out[..., 3] == 0][:, :3] == 0).all()


def test_zero_density_is_transparent(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.0})
    assert not item.draw(sc.frame(0)).any()


def test_drift_moves_the_band(sc: SceneCtx) -> None:
    still = build_effect(sc, EFFECT, {"y_range": (40, 140), "drift_cycles": 0})
    drift = build_effect(sc, EFFECT, {"y_range": (40, 140), "drift_cycles": 2})
    f0, f1 = sc.frame(0), sc.frame(sc.n // 4)
    assert np.array_equal(still.draw(f0), drift.draw(f0))  # same field at φ=0
    assert not np.array_equal(still.draw(f1).copy(), drift.draw(f1))
    assert not np.array_equal(drift.draw(f0).copy(), drift.draw(f1))


@pytest.mark.parametrize("scale", [0.37, 1.0, 2.63])
def test_non_integer_scale_still_closes_exactly(sc: SceneCtx, scale: float) -> None:
    item = build_effect(sc, EFFECT, {"scale": scale, "drift_cycles": 3})
    assert item.period_px == max(60, round(sc.w * scale))
    a = item.draw(sc.frame(0)).copy()
    b = item.draw(FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h))
    assert np.array_equal(a, b)
    assert C.check_purity(item, sc).passed


def test_scale_changes_blob_size(sc: SceneCtx) -> None:
    fine = build_effect(sc, EFFECT, {"y_range": (40, 140), "scale": 0.5, "density": 1.0})
    coarse = build_effect(sc, EFFECT, {"y_range": (40, 140), "scale": 2.0, "density": 1.0})
    fc = sc.frame(0)
    a = fine.draw(fc)[90, :, 3].copy()
    b = coarse.draw(fc)[90, :, 3]
    # more level changes along a row for the finer field
    assert np.count_nonzero(np.diff(a)) > np.count_nonzero(np.diff(b))


def test_bad_y_range_rejected(sc: SceneCtx) -> None:
    with pytest.raises(EffectParamError, match="y_range"):
        get_effect(EFFECT)(name="f", y_range=(100, 100)).setup(sc)
    with pytest.raises(EffectParamError, match="y_range"):
        get_effect(EFFECT)(name="f", y_range=(500, 600)).setup(sc)


def test_allowed_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="f", stack=Stack.INTERIOR)
