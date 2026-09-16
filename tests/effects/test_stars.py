"""``starfield`` visual properties (density, region, exact ramp colors, twinkle, plus shapes)."""

from __future__ import annotations

import numpy as np
import pytest
from tests.effects.conftest import build_effect, ctx_for
from tests.helpers import make_spec

from loopwright.effects import EffectParamError, get_effect
from loopwright.engine import SceneCtx, Stack
from loopwright.engine.scene_loader import make_scene_ctx

EFFECT = "starfield"


@pytest.fixture(scope="module")
def sc() -> SceneCtx:
    return ctx_for(EFFECT)


def _star_pixels(out: np.ndarray) -> int:
    return int((out[..., 3] > 0).sum())


def _all_in_ramp(sc: SceneCtx, out: np.ndarray, ramp: str) -> bool:
    cols = sc.palette.ramp(ramp)
    lit = out[out[..., 3] > 0][:, :3]
    return all(any(np.array_equal(px, c) for c in cols) for px in np.unique(lit, axis=0))


@pytest.mark.parametrize("density", [0.001, 0.003, 0.01])
def test_star_count_matches_density(sc: SceneCtx, density: float) -> None:
    item = build_effect(sc, EFFECT, {"density": density, "bright_fraction": 0.0})
    n = _star_pixels(item.draw(sc.frame(0)))
    expected = density * sc.w * sc.h
    assert 0.7 * expected <= n <= 1.3 * expected
    assert n == round(expected)  # exact: distinct pixels, no arms


def test_colors_are_exact_ramp_entries_and_alpha_binary(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.01, "bright_fraction": 0.2})
    for f in (0, sc.n // 5, sc.n // 2):
        out = item.draw(sc.frame(f))
        assert _all_in_ramp(sc, out, "star")
        assert set(np.unique(out[..., 3]).tolist()) <= {0.0, 1.0}
        # transparent pixels carry no color
        assert (out[out[..., 3] == 0][:, :3] == 0).all()


def test_region_restricts_placement(sc: SceneCtx) -> None:
    region = (40, 10, 200, 60)
    item = build_effect(sc, EFFECT, {"density": 0.02, "region": region, "bright_fraction": 0.0})
    out = item.draw(sc.frame(0))
    ys, xs = np.nonzero(out[..., 3])
    x0, y0, x1, y1 = region
    assert ys.size == round(0.02 * (x1 - x0) * (y1 - y0))
    assert (xs >= x0).all() and (xs < x1).all() and (ys >= y0).all() and (ys < y1).all()


def test_region_is_clipped_to_frame(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.02, "region": (-50, -50, 60, 60)})
    out = item.draw(sc.frame(0))
    ys, xs = np.nonzero(out[..., 3])
    assert xs.max() < 61 and ys.max() < 61  # 60 + 1 px arm
    assert ys.size > 0


def test_empty_region_rejected(sc: SceneCtx) -> None:
    item = get_effect(EFFECT)(name="s", region=(400, 0, 500, 10))
    with pytest.raises(EffectParamError, match="region"):
        item.setup(sc)


def test_twinkle_changes_over_time_but_positions_stay(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.005, "twinkle_cycles": 4, "twinkle_depth": 0.8})
    a = item.draw(sc.frame(0)).copy()
    b = item.draw(sc.frame(sc.n // 8)).copy()
    assert np.array_equal(a[..., 3], b[..., 3])  # same pixels lit
    assert not np.array_equal(a[..., :3], b[..., :3])  # different brightness levels


def test_zero_depth_is_static(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.005, "twinkle_depth": 0.0})
    a = item.draw(sc.frame(0)).copy()
    for f in (1, sc.n // 3, sc.n - 1):
        assert np.array_equal(a, item.draw(sc.frame(f)))


def test_zero_cycles_is_static(sc: SceneCtx) -> None:
    item = build_effect(sc, EFFECT, {"density": 0.005, "twinkle_cycles": 0})
    a = item.draw(sc.frame(0)).copy()
    assert np.array_equal(a, item.draw(sc.frame(sc.n // 2)))


def test_bright_stars_are_plus_shaped(sc: SceneCtx) -> None:
    dim = build_effect(sc, EFFECT, {"density": 0.002, "bright_fraction": 0.0})
    bright = build_effect(sc, EFFECT, {"density": 0.002, "bright_fraction": 1.0})
    d = dim.draw(sc.frame(0)).copy()
    b = bright.draw(sc.frame(0)).copy()
    n_dim, n_bright = _star_pixels(d), _star_pixels(b)
    assert n_bright > 3 * n_dim  # ≈ 5× minus overlaps / clipping
    # every dim star centre is still lit in the bright field (same positions)
    assert (b[..., 3][d[..., 3] > 0] == 1.0).all()
    # each centre has its four neighbours lit (where inside the frame)
    ys, xs = np.nonzero(d[..., 3])
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < sc.h) & (xx >= 0) & (xx < sc.w)
        assert (b[yy[ok], xx[ok], 3] == 1.0).all()
    # at peak twinkle a bright centre is the top ramp entry
    top = sc.palette.color("star", -1)
    lit = b[b[..., 3] > 0][:, :3]
    assert any(np.array_equal(px, top) for px in lit)


def test_seed_changes_positions(sc: SceneCtx) -> None:
    other = make_scene_ctx(make_spec(seed=99))
    a = build_effect(sc, EFFECT, {"density": 0.003}).draw(sc.frame(0))[..., 3].copy()
    b = build_effect(other, EFFECT, {"density": 0.003}).draw(other.frame(0))[..., 3]
    assert not np.array_equal(a, b)


def test_layer_name_changes_positions(sc: SceneCtx) -> None:
    cls = get_effect(EFFECT)
    a, b = cls(name="stars_a", density=0.003), cls(name="stars_b", density=0.003)
    a.setup(sc)
    b.setup(sc)
    assert not np.array_equal(a.draw(sc.frame(0))[..., 3], b.draw(sc.frame(0))[..., 3])


def test_allowed_stacks() -> None:
    cls = get_effect(EFFECT)
    assert frozenset({Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID}) == cls.STACKS
    with pytest.raises(EffectParamError):
        cls(name="s", stack=Stack.GLASS)
    with pytest.raises(EffectParamError):
        cls(name="s", density=0.2)
