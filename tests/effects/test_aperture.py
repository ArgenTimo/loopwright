"""``aperture_frame`` visual properties: transparent opening, opaque hull, bevel rings,
rivets, mullions, every aperture shape."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for
from tests.helpers import make_spec

from loopwright.effects import EffectParamError, get_effect
from loopwright.effects.aperture import distance_outside
from loopwright.engine import SceneCtx, Stack
from loopwright.engine.scene_loader import make_scene_ctx

EFFECT = "aperture_frame"
SHAPES = ["rect", "rounded_rect", "circle", "arched", "train_window"]


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _ctx(shape: str, bbox=(30, 12, 300, 150), radius: int = 12) -> SceneCtx:
    ap = {"shape": shape, "bbox": None if shape == "none" else list(bbox), "corner_radius": radius}
    return make_scene_ctx(make_spec(aperture=ap))


def test_distance_outside_rect() -> None:
    m = np.zeros((20, 30), dtype=np.bool_)
    m[5:15, 10:20] = True
    d = distance_outside(m, 3)
    assert (d[m] == 0).all()
    assert d[10, 9] == 1 and d[10, 8] == 2 and d[10, 7] == 3 and d[10, 6] == 4
    assert d[4, 10] == 1 and d[15, 19] == 1
    assert d[0, 0] == 4  # far away → max_d + 1
    # octagonal metric: the diagonal neighbour of a corner is reached on the 8-step (d=2)
    assert d[4, 9] == 2


def test_alpha_zero_inside_opening_one_outside(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"thickness": 12})
    out = item.draw(sc.frame(0))
    m = sc.aperture.mask
    assert (out[m, 3] == 0).all()
    assert (out[~m, 3] == 1).all()
    assert (out[m, :3] == 0).all()


def test_fill_false_leaves_far_hull_transparent(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"thickness": 6, "fill": False})
    out = item.draw(sc.frame(0))
    d = distance_outside(sc.aperture.mask, 6)
    assert (out[d > 6, 3] == 0).all()
    assert (out[(d >= 1) & (d <= 6), 3] == 1).all()


def test_hull_is_darkest_ramp_entry_and_bevel_lightest_near_opening(sc: SceneCtx) -> None:
    thick, steps = 12, 3
    item = build_effect(sc, EFFECT, {"thickness": thick, "bevel_steps": steps, "ramp": "hull"})
    out = item.draw(sc.frame(0))
    cols = sc.palette.ramp("hull")
    d = distance_outside(sc.aperture.mask, thick)
    far = d > thick
    assert np.array_equal(out[far, :3], np.tile(cols[0], (int(far.sum()), 1)))
    band = (d >= 1) & (d <= thick)
    # nearest ring = lightest entry, then one darker per ring
    ring_colors = []
    for r in range(steps):
        sel = band & ((d - 1) * steps // thick == r)
        u = np.unique(out[sel, :3], axis=0)
        assert len(u) == 1
        assert np.array_equal(u[0], cols[len(cols) - 1 - r])
        ring_colors.append(tuple(u[0]))
    assert len(set(ring_colors)) == steps
    # nothing in the band uses the fill entry
    assert not any(np.array_equal(px, cols[0]) for px in np.unique(out[band, :3], axis=0))


def test_bevel_steps_clamped_to_ramp(sc: SceneCtx) -> None:
    # hull ramp has 4 entries → at most 3 bevel colors even with 6 steps
    item = build_effect(sc, EFFECT, {"thickness": 24, "bevel_steps": 6})
    out = item.draw(sc.frame(0))
    d = distance_outside(sc.aperture.mask, 24)
    band = (d >= 1) & (d <= 24)
    assert len(np.unique(out[band, :3], axis=0)) == 3


def test_zero_thickness_is_flat_hull(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"thickness": 0})
    out = item.draw(sc.frame(0))
    m = sc.aperture.mask
    assert len(np.unique(out[~m, :3], axis=0)) == 1
    assert (out[m, 3] == 0).all()


def test_rivets_add_dots_of_top_entry_on_middle_ring(sc: SceneCtx) -> None:
    base = build_effect(sc, EFFECT, {"thickness": 12, "rivets": False}).draw(sc.frame(0)).copy()
    riv = build_effect(sc, EFFECT, {"thickness": 12, "rivets": True, "rivet_spacing": 16}).draw(
        sc.frame(0)
    )
    diff = np.any(base != riv, axis=-1)
    assert diff.sum() > 20
    top = sc.palette.color("hull", -1)
    assert all(np.array_equal(px, top) for px in np.unique(riv[diff, :3], axis=0))
    d = distance_outside(sc.aperture.mask, 12)
    assert (d[diff] >= 5).all() and (d[diff] <= 8).all()  # middle ring (6) + 2×2 dot
    # rivets are deterministic
    again = build_effect(sc, EFFECT, {"thickness": 12, "rivets": True, "rivet_spacing": 16})
    assert np.array_equal(again.draw(sc.frame(0)), riv)


@pytest.mark.parametrize("size", [1, 2, 3])
def test_rivet_size(sc: SceneCtx, size: int) -> None:
    base = build_effect(sc, EFFECT, {"thickness": 12, "rivets": False}).draw(sc.frame(0)).copy()
    params = {"thickness": 12, "rivets": True, "rivet_spacing": 16, "rivet_size": size}
    riv = build_effect(sc, EFFECT, params).draw(sc.frame(0))
    diff = np.any(base != riv, axis=-1)
    d = distance_outside(sc.aperture.mask, 12)
    ring = d == 6  # thickness // 2
    top = sc.palette.color("hull", -1)
    assert all(np.array_equal(px, top) for px in np.unique(riv[diff, :3], axis=0))
    n_rivets = int((diff & ring).sum()) if size == 1 else None
    if size == 1:
        assert (d[diff] == 6).all()  # single pixels exactly on the middle ring
        assert n_rivets * 1 == diff.sum()
    elif size == 2:
        assert (d[diff] >= 5).all() and (d[diff] <= 8).all()
    else:
        assert (d[diff] >= 4).all() and (d[diff] <= 8).all()  # centred 3×3 straddles the ring
    # the default is 2 px so rivets read at ×8
    default = build_effect(sc, EFFECT, {"thickness": 12, "rivets": True, "rivet_spacing": 16})
    two = build_effect(sc, EFFECT, {**params, "rivet_size": 2})
    assert np.array_equal(default.draw(sc.frame(0)), two.draw(sc.frame(0)))
    # bigger rivets cover more pixels
    counts = [
        np.any(
            base != build_effect(sc, EFFECT, {**params, "rivet_size": s}).draw(sc.frame(0)), -1
        ).sum()
        for s in (1, 2, 3)
    ]
    assert counts[0] < counts[1] < counts[2]
    with pytest.raises(EffectParamError):
        get_effect(EFFECT)(name="f", rivet_size=4)


def test_mullions_cross_the_opening(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"thickness": 8, "mullions": 2, "mullion_w": 4})
    out = item.draw(sc.frame(0))
    m = sc.aperture.mask
    inside_lit = (out[..., 3] > 0) & m
    assert inside_lit.any()
    # bars are full-height columns inside the mask, mullion_w wide, in ramp entry 1
    cols_lit = np.flatnonzero(inside_lit.any(axis=0))
    assert cols_lit.size == 2 * 4
    assert np.array_equal(inside_lit[:, cols_lit], m[:, cols_lit])
    assert all(
        np.array_equal(px, sc.palette.color("hull", 1))
        for px in np.unique(out[inside_lit, :3], axis=0)
    )
    # panes are roughly equal: bars at thirds of the aperture width
    ap = sc.aperture
    assert abs(cols_lit[0] + 2 - (ap.x0 + ap.width // 3)) <= 2
    assert abs(cols_lit[4] + 2 - (ap.x0 + 2 * ap.width // 3)) <= 2
    # outside the mullion columns the opening is still transparent
    other = m.copy()
    other[:, cols_lit] = False
    assert (out[other, 3] == 0).all()


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape(shape: str) -> None:
    sc = _ctx(shape)
    item = build_effect(sc, EFFECT, {"thickness": 10, "rivets": True, "mullions": 1})
    out = item.draw(sc.frame(0))
    m = sc.aperture.mask
    assert out.shape == (sc.h, sc.w, 4) and out.dtype == np.float32
    assert (out[~m, 3] == 1).all()
    d = distance_outside(m, 10)
    assert len(np.unique(out[(d >= 1) & (d <= 10), :3], axis=0)) >= 3  # rings + rivets
    inside = out[m, 3]
    assert (inside == 0).sum() > 0.8 * inside.size  # only a mullion bar inside


def test_shape_none_draws_nothing_but_mullions() -> None:
    sc = _ctx("none")
    out = build_effect(sc, EFFECT, {"rivets": True}).draw(sc.frame(0))
    assert (out == 0).all()
    out = build_effect(sc, EFFECT, {"mullions": 3, "mullion_w": 2}).draw(sc.frame(0))
    lit = out[..., 3] > 0
    assert lit.any()
    cols_lit = np.flatnonzero(lit.any(axis=0))
    assert cols_lit.size == 6
    assert lit[:, cols_lit].all()  # full frame height


def test_interior_only_and_validation() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.INTERIOR}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="f", stack=Stack.EXTERIOR_FAR)
    with pytest.raises(EffectParamError):
        cls(name="f", thickness=-1)
    with pytest.raises(EffectParamError):
        cls(name="f", bevel_steps=0)
