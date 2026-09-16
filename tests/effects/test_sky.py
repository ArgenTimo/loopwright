"""``sky_gradient`` visual properties (rows are exact ramp entries, stops/banding/drift)."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import SceneCtx, Stack

EFFECT = "sky_gradient"


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _rows_in_ramp(sc: SceneCtx, rgb: np.ndarray, ramp: str) -> bool:
    cols = sc.palette.ramp(ramp)
    flat = rgb.reshape(-1, 3)
    return bool(all(any(np.array_equal(px, c) for c in cols) for px in np.unique(flat, axis=0)))


def test_top_and_bottom_rows_match_stops(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "void", "stops": [0.0, 1.0]})
    out = item.draw(sc.frame(0))
    assert np.array_equal(out[0, :, :3], np.tile(sc.palette.shade("void", 0.0), (sc.w, 1)))
    assert np.array_equal(out[-1, :, :3], np.tile(sc.palette.shade("void", 1.0), (sc.w, 1)))
    assert (out[..., 3] == 1.0).all()
    assert _rows_in_ramp(sc, out[..., :3], "void")
    # every row is uniform and the sequence is dark → light (luminance non-decreasing)
    assert (out[:, :, :3] == out[:, :1, :3]).all()
    lum = out[:, 0, :3].sum(axis=1)
    assert (np.diff(lum) >= 0).all()


def test_reversed_stops_light_at_top(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [1.0, 0.0]})
    out = item.draw(sc.frame(0))
    assert np.array_equal(out[0, 0, :3], sc.palette.color("planet_day", -1))
    assert np.array_equal(out[-1, 0, :3], sc.palette.color("planet_day", 0))
    lum = out[:, 0, :3].sum(axis=1)
    assert (np.diff(lum) <= 0).all()


def test_narrow_stops_use_subset_of_ramp(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 0.3]})
    out = item.draw(sc.frame(0))
    uniq = np.unique(out[:, 0, :3], axis=0)
    assert len(uniq) == 2  # entries 0 and 1 of a 4-entry ramp only
    assert _rows_in_ramp(sc, out[..., :3], "planet_day")


def test_banding_limits_distinct_rows(sc: SceneCtx) -> None:
    smooth = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0]})
    banded = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0], "banding": 2})
    a = smooth.draw(sc.frame(0))[:, 0, :3]
    b = banded.draw(sc.frame(0))[:, 0, :3]
    assert len(np.unique(a, axis=0)) == 4
    assert len(np.unique(b, axis=0)) == 2
    # band boundaries are whole rows: each color forms one contiguous block
    changes = int((np.abs(np.diff(b, axis=0)).sum(axis=1) > 0).sum())
    assert changes == 1


def test_static_without_drift(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "void"})
    a = item.draw(sc.frame(0)).copy()
    b = item.draw(sc.frame(sc.n // 3))
    assert np.array_equal(a, b)


def test_drift_shifts_whole_rows_within_amplitude(sc: SceneCtx) -> None:
    px = 6
    item = build_effect(
        sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0], "drift_cycles": 1, "drift_px": px}
    )
    base = item.draw(sc.frame(0))[:, 0, :3].copy()
    quarter = item.draw(sc.frame(sc.n // 4))[:, 0, :3].copy()  # osc peak → shifted down by px
    assert not np.array_equal(base, quarter)
    assert np.array_equal(quarter[px:], base[:-px])
    three_q = item.draw(sc.frame(3 * sc.n // 4))[:, 0, :3].copy()  # trough → shifted up
    assert np.array_equal(three_q[:-px], base[px:])
    # the shift is always a whole number of rows: every frame's column is a slice of a
    # single dark→light sequence, so each row stays an exact ramp entry
    for f in range(0, sc.n, sc.n // 16):
        out = item.draw(sc.frame(f))
        assert _rows_in_ramp(sc, out[..., :3], "planet_day")
        assert (out[..., 3] == 1.0).all()


def test_unknown_ramp_rejected_at_setup(sc: SceneCtx) -> None:
    item = get_effect(EFFECT)(name="sky", ramp="nope")
    with pytest.raises(EffectParamError, match="nope"):
        item.setup(sc)


def test_only_exterior_far() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_FAR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="sky", stack=Stack.INTERIOR)


def test_stops_validation() -> None:
    cls = get_effect(EFFECT)
    with pytest.raises(EffectParamError):
        cls(name="sky", stops=[0.0])
    with pytest.raises(EffectParamError):
        cls(name="sky", stops=[0.0, 1.5])
