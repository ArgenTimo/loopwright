"""``sky_gradient`` visual properties: hard bands (dither=False / banding) are exact ramp
entries; the default dither mode emits in-between values that the quantizer dithers."""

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


@pytest.mark.parametrize("dither", [False, True])
def test_top_and_bottom_rows_match_stops(sc: SceneCtx, dither: bool) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "void", "stops": [0.0, 1.0], "dither": dither})
    out = item.draw(sc.frame(0))
    assert np.array_equal(out[0, :, :3], np.tile(sc.palette.shade("void", 0.0), (sc.w, 1)))
    assert np.array_equal(out[-1, :, :3], np.tile(sc.palette.shade("void", 1.0), (sc.w, 1)))
    assert (out[..., 3] == 1.0).all()
    assert _rows_in_ramp(sc, out[..., :3], "void") is not dither
    # every row is uniform and the sequence is dark → light (luminance non-decreasing)
    assert (out[:, :, :3] == out[:, :1, :3]).all()
    lum = out[:, 0, :3].sum(axis=1)
    assert (np.diff(lum) >= 0).all()


@pytest.mark.parametrize("dither", [False, True])
def test_reversed_stops_light_at_top(sc: SceneCtx, dither: bool) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [1.0, 0.0], "dither": dither})
    out = item.draw(sc.frame(0))
    assert np.array_equal(out[0, 0, :3], sc.palette.color("planet_day", -1))
    assert np.array_equal(out[-1, 0, :3], sc.palette.color("planet_day", 0))
    lum = out[:, 0, :3].sum(axis=1)
    assert (np.diff(lum) <= 0).all()


def test_narrow_stops_use_subset_of_ramp(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 0.3], "dither": False})
    out = item.draw(sc.frame(0))
    uniq = np.unique(out[:, 0, :3], axis=0)
    assert len(uniq) == 2  # entries 0 and 1 of a 4-entry ramp only
    assert _rows_in_ramp(sc, out[..., :3], "planet_day")


def _segment_position(cols: np.ndarray, c: np.ndarray) -> float | None:
    """Fraction f in [0, 1] such that ``c`` lies on the segment between consecutive ramp
    entries i and i+1 (for some i), or None if it does not lie on the ramp polyline."""
    for i in range(len(cols) - 1):
        a, b = cols[i], cols[i + 1]
        d = b - a
        j = int(np.argmax(np.abs(d)))
        if d[j] == 0:
            continue
        f = float((c[j] - a[j]) / d[j])
        if 0.0 <= f <= 1.0 and np.allclose(a + f * d, c, atol=1e-5):
            return f
    return None


def test_dither_mode_interpolates_and_quantizes_to_palette(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0]})  # default dither
    out = item.draw(sc.frame(0))
    cols = sc.palette.ramp("planet_day")
    column = out[:, 0, :3]
    # every row sits on the ramp polyline; most rows are strictly between two entries
    fs = [_segment_position(cols, c) for c in column]
    assert all(f is not None for f in fs)
    between = sum(1 for f in fs if 0.0 < f < 1.0)
    assert between > 0.8 * sc.h
    # dark → light down the frame
    lum = column.sum(axis=1)
    assert (np.diff(lum) >= 0).all()

    # the quantized frame is palette-only and the ordered dither mixes two colors in
    # transition rows, whereas hard bands give uniform rows
    q = sc.palette.quantize(out[..., :3], 0.3)
    assert sc.palette.is_palette_only(q)
    mixed_rows = sum(1 for r in range(sc.h) if len(np.unique(q[r], axis=0)) > 1)
    assert mixed_rows > 0
    hard = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0], "dither": False})
    qh = sc.palette.quantize(hard.draw(sc.frame(0))[..., :3], 0.3)
    assert all(len(np.unique(qh[r], axis=0)) == 1 for r in range(sc.h))
    # both agree on the pure-band rows in the middle of each band
    assert len(np.unique(q.reshape(-1, 3), axis=0)) == 4


def test_banding_forces_snapping_even_with_dither(sc: SceneCtx) -> None:
    item = build_effect(
        sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0], "banding": 3, "dither": True}
    )
    out = item.draw(sc.frame(0))
    assert _rows_in_ramp(sc, out[..., :3], "planet_day")
    assert len(np.unique(out[:, 0, :3], axis=0)) == 3


def test_banding_limits_distinct_rows(sc: SceneCtx) -> None:
    smooth = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0], "dither": False})
    banded = build_effect(sc, EFFECT, {"ramp": "planet_day", "stops": [0.0, 1.0], "banding": 2})
    a = smooth.draw(sc.frame(0))[:, 0, :3]
    b = banded.draw(sc.frame(0))[:, 0, :3]
    assert len(np.unique(a, axis=0)) == 4
    assert len(np.unique(b, axis=0)) == 2
    # band boundaries are whole rows: each color forms one contiguous block
    changes = int((np.abs(np.diff(b, axis=0)).sum(axis=1) > 0).sum())
    assert changes == 1


@pytest.mark.parametrize("dither", [False, True])
def test_static_without_drift(sc: SceneCtx, dither: bool) -> None:
    item = build_effect(sc, EFFECT, {"ramp": "void", "dither": dither})
    a = item.draw(sc.frame(0)).copy()
    b = item.draw(sc.frame(sc.n // 3))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("dither", [False, True])
def test_drift_shifts_whole_rows_within_amplitude(sc: SceneCtx, dither: bool) -> None:
    px = 6
    item = build_effect(
        sc,
        EFFECT,
        {
            "ramp": "planet_day",
            "stops": [0.0, 1.0],
            "drift_cycles": 1,
            "drift_px": px,
            "dither": dither,
        },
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
        assert _rows_in_ramp(sc, out[..., :3], "planet_day") is not dither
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
