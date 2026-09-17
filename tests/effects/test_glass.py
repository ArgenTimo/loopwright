"""``glass_droplets`` / ``glass_reflection`` visual properties: stepped alpha set, lifecycle
stages, staggering, monotonic slide, trails, static reflections."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for

from loopwright.effects import EffectParamError, get_effect
from loopwright.effects.glass import ALPHA_LEVELS
from loopwright.engine import SceneCtx, Stack

DROPS = "glass_droplets"
REFL = "glass_reflection"


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(DROPS)


def _all_in_ramp(sc: SceneCtx, out: np.ndarray, ramp: str) -> bool:
    cols = sc.palette.ramp(ramp)
    lit = out[out[..., 3] > 0][:, :3]
    return all(any(np.array_equal(px, c) for c in cols) for px in np.unique(lit, axis=0))


# --------------------------------------------------------------------------- droplets
def test_alpha_values_only_from_stepped_set(sc: SceneCtx) -> None:
    """(c) every emitted alpha is one of ALPHA_LEVELS (or 0)."""
    item = build_effect(sc, DROPS, {"count": 120, "lifetime_frames": 60, "max_size": 4})
    allowed = {0.0, *ALPHA_LEVELS}
    for f in range(0, sc.n, 7):
        out = item.draw(sc.frame(f))
        vals = set(np.unique(out[..., 3]).tolist())
        assert vals <= allowed, vals
        assert _all_in_ramp(sc, out, "glass")
    # over a lifecycle every level appears
    seen: set[float] = set()
    for f in range(60):
        seen |= set(np.unique(item.draw(sc.frame(f))[..., 3]).tolist())
    assert seen == allowed


def test_lifetime_must_divide_n(sc: SceneCtx) -> None:
    item = get_effect(DROPS)(name="d", lifetime_frames=7)
    with pytest.raises(EffectParamError, match="divide"):
        item.setup(sc)


def test_lifecycles_are_staggered(sc: SceneCtx) -> None:
    item = build_effect(sc, DROPS, {"count": 40, "lifetime_frames": 120})
    f = np.mod(0 - item.stagger, 120)
    assert len(set(f.tolist())) > 20
    _, _, _, alpha, _ = item.state(sc.frame(0))
    assert len(set(alpha.tolist())) >= 3  # several stages present at once


def test_slide_is_monotonic_and_returns_home(sc: SceneCtx) -> None:
    item = build_effect(sc, DROPS, {"count": 10, "lifetime_frames": 120, "slide_px": 20})
    L = 120
    ys = np.stack([item.state(sc.frame(f))[1] for f in range(L)])  # (L, count)
    # within one lifecycle (aligned per droplet) y never decreases
    for i in range(10):
        start = int(item.stagger[i])
        local = np.roll(ys[:, i], -start)  # local frame 0 first
        assert (np.diff(local) >= 0).all()
        assert local[-1] - local[0] == item.slide[i]
        assert 10 <= item.slide[i] <= 20
    # next lifecycle restarts at home
    assert np.array_equal(item.state(sc.frame(L))[1], item.state(sc.frame(0))[1])


def test_no_slide_when_zero(sc: SceneCtx) -> None:
    item = build_effect(sc, DROPS, {"count": 10, "slide_px": 0})
    for f in (0, 50, 100, 200):
        assert np.array_equal(item.state(sc.frame(f))[1], item.home_y)


def test_stage_sizes_and_alphas(sc: SceneCtx) -> None:
    item = build_effect(sc, DROPS, {"count": 1, "lifetime_frames": 120, "max_size": 4})
    start = int(item.stagger[0])
    full = int(item.size[0])
    stages = {}
    for local in (0, 12, 30, 80, 105, 119):
        _, y, size, alpha, trail = item.state(sc.frame((start + local) % sc.n))
        stages[local] = (int(size[0]), float(alpha[0]), int(trail[0]), int(y[0]))
    assert stages[0][0] == 1 and stages[0][1] == 0.5  # grow starts tiny
    assert stages[30] == (full, 0.75, 0, item.home_y[0])  # sit
    assert stages[80][1] == 1.0 and stages[80][2] > 0  # sliding with a trail
    assert stages[105][0] == full - 1 and stages[105][1] == 0.75  # vanish (from 102)
    assert stages[119][1] == 0.25


def test_trails_add_pixels_only_when_enabled(sc: SceneCtx) -> None:
    on = build_effect(
        sc, DROPS, {"count": 20, "lifetime_frames": 120, "trails": True, "ramp": "hull"}
    )
    off = build_effect(
        sc, DROPS, {"count": 20, "lifetime_frames": 120, "trails": False, "ramp": "hull"}
    )
    more = 0
    for f in range(0, 120, 5):
        a = (on.draw(sc.frame(f))[..., 3] > 0).sum()
        b = (off.draw(sc.frame(f))[..., 3] > 0).sum()
        assert a >= b
        more += a > b
    assert more > 10
    # trail alpha is only 0.25 / 0.5
    out = on.draw(sc.frame(60))
    trail_col = sc.palette.ramp("hull")[0]  # 4-entry ramp: trail color ≠ body color
    trail_px = np.all(out[..., :3] == trail_col, axis=-1) & (out[..., 3] > 0)
    assert set(np.unique(out[..., 3][trail_px]).tolist()) <= {0.25, 0.5}


def test_region_confines_droplets(sc: SceneCtx) -> None:
    region = (50, 30, 150, 90)
    item = build_effect(sc, DROPS, {"count": 60, "region": region})
    x0, y0, x1, y1 = region
    for f in (0, 80, 200):
        out = item.draw(sc.frame(f))
        ys, xs = np.nonzero(out[..., 3])
        assert (xs >= x0).all() and (xs < x1).all() and (ys >= y0).all() and (ys < y1).all()


def test_droplet_stacks() -> None:
    cls = get_effect(DROPS)
    assert frozenset({Stack.GLASS}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="d", max_size=5)


# ------------------------------------------------------------------------- reflection
@pytest.mark.parametrize("pattern", ["bands", "panel", "soft"])
def test_reflection_is_static_and_exact(sc: SceneCtx, pattern: str) -> None:
    item = build_effect(sc, REFL, {"pattern": pattern, "strength": 0.3, "color_index": 2})
    a = item.draw(sc.frame(0)).copy()
    for f in (1, sc.n // 2, sc.n - 1):
        assert np.array_equal(a, item.draw(sc.frame(f)))
    lit = a[..., 3] > 0
    assert lit.any()
    col = sc.palette.color("hull", 2)
    assert (a[lit][:, :3] == col).all()
    assert (a[~lit][:, :3] == 0).all()
    vals = set(np.round(np.unique(a[..., 3]).astype(np.float64), 5).tolist())
    if pattern == "soft":
        assert vals == {0.0, 0.1, 0.2, 0.3}
    else:
        assert vals == {0.0, 0.3}


def test_reflection_bands_are_thin_diagonals(sc: SceneCtx) -> None:
    item = build_effect(sc, REFL, {"pattern": "bands", "strength": 0.5})
    a = item.draw(sc.frame(0))[..., 3] > 0
    ys, xs = np.nonzero(a)
    sums = np.unique(xs + ys)
    assert 3 <= len(sums) <= 10  # 3–5 bands of 1–2 px on x+y = const
    assert a.mean() < 0.05


def test_reflection_panel_outline(sc: SceneCtx) -> None:
    item = build_effect(
        sc, REFL, {"pattern": "panel", "strength": 0.5, "region": (20, 20, 120, 80)}
    )
    a = item.draw(sc.frame(0))[..., 3] > 0
    ys, xs = np.nonzero(a)
    assert xs.min() >= 20 and xs.max() < 120 and ys.min() >= 20 and ys.max() < 80
    # outline: the bounding rectangle's four edges are fully lit
    assert a[ys.min(), xs.min() : xs.max() + 1].all() and a[ys.max(), xs.min() : xs.max() + 1].all()
    assert a[ys.min() : ys.max() + 1, xs.min()].all() and a[ys.min() : ys.max() + 1, xs.max()].all()
    assert a.sum() < (xs.max() - xs.min()) * (ys.max() - ys.min()) / 2  # hollow


def test_reflection_zero_strength_is_transparent(sc: SceneCtx) -> None:
    item = build_effect(sc, REFL, {"strength": 0.0})
    assert not item.draw(sc.frame(0))[..., 3].any()
