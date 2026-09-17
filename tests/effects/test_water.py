"""``water_surface`` visual properties: opaque fill below the horizon, stepped depth bands,
1-px ripple highlights that move with integer cycles, and broken reflections of sibling layers
aligned with their source columns."""

from __future__ import annotations

import numpy as np
import pytest
from tests.helpers import RAMPS, make_spec

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import FrameCtx, Layer, SceneCtx, Stack
from loopwright.engine.compositor import setup_items
from loopwright.engine.scene_loader import make_scene_ctx

EFFECT = "water_surface"
WATER = ["#0a1a2e", "#123a55", "#1e5a78", "#4a9ab8", "#a0e0f0"]  # 5 entries: base 0..2, hi 3..4


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    pal = {"name": "t", "ramps": {**RAMPS, "water": WATER}}
    return make_scene_ctx(make_spec(palette=pal))


def _water(sc: SceneCtx, **params):
    item = get_effect(EFFECT)(name="sea", stack=Stack.EXTERIOR_MID, **params)
    setup_items([item], sc)
    return item


def _ramp_index(sc: SceneCtx, rgb: np.ndarray) -> np.ndarray:
    """(H, W) index of each pixel's color in the water ramp; -1 if not an exact entry."""
    cols = sc.palette.ramp("water")
    out = np.full(rgb.shape[:2], -1, dtype=np.int32)
    for i, c in enumerate(cols):
        out[np.all(rgb == c, axis=-1)] = i
    return out


class BrightBlock(Layer):
    """Opaque bright block (top star entry) at ``box``; transparent elsewhere."""

    def __init__(self, name: str, box: tuple[int, int, int, int], alpha: float = 1.0) -> None:
        super().__init__(name, Stack.EXTERIOR_FAR)
        self.box = box
        self.alpha = alpha

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        x0, y0, x1, y1 = self.box
        self.buf[y0:y1, x0:x1, :3] = sc.palette.color("star", -1)
        self.buf[y0:y1, x0:x1, 3] = self.alpha

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.buf


def test_opaque_from_horizon_to_bottom(sc: SceneCtx) -> None:
    item = _water(sc, horizon_y=100)
    out = item.draw(sc.frame(0))
    assert (out[100:, :, 3] == 1.0).all()
    assert (out[:100, :, 3] == 0.0).all()
    assert (out[:100, :, :3] == 0.0).all()
    assert (_ramp_index(sc, out[100:, :, :3]) >= 0).all()


def test_region_confines_water_and_horizon_above_region(sc: SceneCtx) -> None:
    item = _water(sc, horizon_y=40, region=(50, 90, 200, 160))
    out = item.draw(sc.frame(0))
    lit = out[..., 3] > 0
    ys, xs = np.nonzero(lit)
    assert ys.min() == 90 and ys.max() == 159 and xs.min() == 50 and xs.max() == 199
    assert lit[90:160, 50:200].all()


def test_depth_bands_darken_toward_bottom(sc: SceneCtx) -> None:
    item = _water(sc, horizon_y=90, bands=4, highlight_density=0.0)
    out = item.draw(sc.frame(0))
    idx = _ramp_index(sc, out[90:, :, :3])
    # no highlights → every row is uniform and equals its base band entry
    assert (idx == idx[:, :1]).all()
    col = idx[:, 0]
    assert col[0] == 2  # middle entry of a 5-entry ramp at the horizon
    assert col[-1] == 0  # darkest at the bottom
    assert (np.diff(col) <= 0).all()
    assert len(np.unique(col)) == 3
    # band edges are whole rows: exactly two color changes down the column
    assert int((np.diff(col) != 0).sum()) == 2


def test_highlights_are_lighter_entries_with_expected_coverage(sc: SceneCtx) -> None:
    dens = 0.04
    item = _water(sc, horizon_y=80, highlight_density=dens, ripple_cycles=2)
    for f in (0, sc.n // 3, sc.n // 2):
        out = item.draw(sc.frame(f))
        idx = _ramp_index(sc, out[80:, :, :3])
        base = item.base_idx[:, None]
        assert (idx >= base).all()  # highlights only ever lighten
        hi = idx > base
        assert (idx[hi] >= 3).all()
        frac = hi.mean()
        assert 0.3 * dens <= frac <= 2.5 * dens, frac


def test_ripples_move_with_cycles_and_freeze_at_zero(sc: SceneCtx) -> None:
    moving = _water(sc, horizon_y=80, ripple_cycles=2)
    a = moving.draw(sc.frame(0)).copy()
    b = moving.draw(sc.frame(sc.n // 7))
    assert not np.array_equal(a, b)
    frozen = _water(sc, horizon_y=80, ripple_cycles=0)
    a = frozen.draw(sc.frame(0)).copy()
    for f in (1, sc.n // 3, sc.n - 1):
        assert np.array_equal(a, frozen.draw(sc.frame(f)))


def test_swell_and_break_shift_are_integer_and_closed(sc: SceneCtx) -> None:
    item = _water(sc, horizon_y=80, ripple_cycles=1, swell_px=2)
    probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
    assert item.swell_rows(sc.frame(0)) == 0
    assert item.swell_rows(sc.frame(sc.n // 4)) == 2  # osc peak → full amplitude, whole rows
    assert item.swell_rows(sc.frame(3 * sc.n // 4)) == -2
    assert item.swell_rows(probe) == item.swell_rows(sc.frame(0))
    assert item.break_shift(probe) == item.break_shift(sc.frame(0))
    assert item.ripple_phase(probe) == 0.0
    assert np.array_equal(item.draw(sc.frame(0)).copy(), item.draw(probe))


def test_reflection_mirrors_bright_sibling_in_source_columns(sc: SceneCtx) -> None:
    horizon = 100
    block = (120, 70, 140, 90)  # 20 px wide, rows 70..89 above the horizon
    plain = _water(sc, horizon_y=horizon)
    base = plain.draw(sc.frame(0)).copy()

    bright = BrightBlock("bright", block)
    sea = get_effect(EFFECT)(
        name="sea", stack=Stack.EXTERIOR_MID, horizon_y=horizon, reflect_layers=["bright"]
    )
    setup_items([bright, sea], sc)
    out = sea.draw(sc.frame(0))
    diff = np.any(out != base, axis=-1)
    ys, xs = np.nonzero(diff)
    assert ys.size > 0
    # mirrored rows: source rows 70..89 → distances 10..29 → water rows 110..129
    assert ys.min() >= 2 * horizon - block[3] and ys.max() <= 2 * horizon - 1 - block[1]
    # column-aligned with the source, every source column gets some reflection
    assert set(xs.tolist()) == set(range(block[0], block[2]))
    # broken columns: never the full mirrored block
    assert ys.size < (block[2] - block[0]) * (block[3] - block[1])
    # reflected pixels use the light end of the ramp
    idx = _ramp_index(sc, out[..., :3])
    assert (idx[diff] >= 3).all()

    # a transparent source reflects nothing
    ghost = BrightBlock("bright", block, alpha=0.0)
    sea2 = get_effect(EFFECT)(
        name="sea", stack=Stack.EXTERIOR_MID, horizon_y=horizon, reflect_layers=["bright"]
    )
    setup_items([ghost, sea2], sc)
    assert np.array_equal(sea2.draw(sc.frame(0)), base)


def test_reflection_stretch_elongates_columns(sc: SceneCtx) -> None:
    horizon = 100
    block = (60, 95, 70, 97)  # 2 rows just above the horizon
    bright = BrightBlock("bright", block)
    sea = get_effect(EFFECT)(
        name="sea",
        stack=Stack.EXTERIOR_MID,
        horizon_y=horizon,
        reflect_layers=["bright"],
        reflect_stretch=3,
        column_break_px=1,
    )
    setup_items([bright, sea], sc)
    plain = _water(sc, horizon_y=horizon)
    diff = np.any(sea.draw(sc.frame(0)) != plain.draw(sc.frame(0)), axis=-1)
    ys = np.nonzero(diff)[0]
    # source distances 3..4 above the horizon → water distances 9..14 (each row ×3)
    assert ys.min() >= horizon + 9 and ys.max() <= horizon + 14
    assert ys.max() - ys.min() >= 3


def test_unknown_reflect_layer_rejected_at_setup(sc: SceneCtx) -> None:
    sea = get_effect(EFFECT)(name="sea", horizon_y=100, reflect_layers=["moon"])
    with pytest.raises(EffectParamError, match="moon"):
        setup_items([sea], sc)


def test_no_water_rows_rejected(sc: SceneCtx) -> None:
    with pytest.raises(EffectParamError, match="no water rows"):
        _water(sc, horizon_y=sc.h)
    with pytest.raises(EffectParamError, match="no water rows"):
        _water(sc, horizon_y=150, region=(0, 0, 320, 120))


def test_only_mid_and_near_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="sea", stack=Stack.INTERIOR)
