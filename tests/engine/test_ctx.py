"""Contexts, stable hashing, seeded RNG and aperture masks (ARCHITECTURE §7.1–§7.3, I3)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.helpers import RAMPS

from loopwright.engine.ctx import ApertureMask, FrameCtx, SceneCtx, make_rng, stable_hash
from loopwright.engine.palette import Palette
from loopwright.engine.sprite import SpriteBank

W, H = 320, 180
BBOX = (30, 12, 300, 150)
SHAPES = ["rect", "rounded_rect", "circle", "arched", "train_window"]


# ------------------------------------------------------------------------------ stable_hash
def test_stable_hash_fixed_values() -> None:
    """These values are part of the reproducibility record (I8): they must never change."""
    assert stable_hash("loopwright") == 1837409147140910328
    assert stable_hash("") == 16476032584258269876


def test_stable_hash_distinct_and_unsigned() -> None:
    assert stable_hash("a") != stable_hash("b")
    assert stable_hash("stars") != stable_hash("stars ")
    assert 0 <= stable_hash("anything") < 2**64


@settings(max_examples=40, deadline=None)
@given(s=st.text(max_size=40))
def test_stable_hash_is_a_pure_64bit_function(s: str) -> None:
    v = stable_hash(s)
    assert isinstance(v, int) and 0 <= v < 2**64
    assert stable_hash(s) == v


# --------------------------------------------------------------------------------- make_rng
def test_make_rng_deterministic() -> None:
    a = make_rng(1234, "stars").random(8)
    b = make_rng(1234, "stars").random(8)
    assert np.array_equal(a, b)


def test_make_rng_independent_between_names_and_seeds() -> None:
    a = make_rng(1234, "stars").random(8)
    b = make_rng(1234, "dust").random(8)
    c = make_rng(1235, "stars").random(8)
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_make_rng_is_pcg64() -> None:
    assert isinstance(make_rng(1, "x").bit_generator, np.random.PCG64)


# --------------------------------------------------------------------------------- FrameCtx
def test_frame_ctx_at_wraps_mod_n() -> None:
    n = 480
    assert FrameCtx.at(0, n, 8, W, H) == FrameCtx.at(n, n, 8, W, H)
    assert FrameCtx.at(n + 5, n, 8, W, H).frame == 5
    assert FrameCtx.at(-1, n, 8, W, H).frame == n - 1
    fc = FrameCtx.at(120, n, 8, W, H)
    assert fc.phase == 120 / n and 0.0 <= fc.phase < 1.0
    assert (fc.w, fc.h, fc.fps, fc.n) == (W, H, 8, n)
    assert fc.loop_seconds == 60.0


def test_frame_ctx_is_frozen() -> None:
    fc = FrameCtx.at(3, 480, 8, W, H)
    with pytest.raises(AttributeError):
        fc.frame = 4  # type: ignore[misc]


def test_closure_probe() -> None:
    fc = FrameCtx._closure_probe(480, 8, W, H)
    assert fc.phase == 1.0 and fc.frame == 480 and fc.n == 480
    assert FrameCtx.at(0, 480, 8, W, H).phase == 0.0


# ----------------------------------------------------------------------------- ApertureMask
@pytest.mark.parametrize("shape", [*SHAPES, "none"])
def test_mask_dtype_shape_and_geometry(shape: str) -> None:
    m = ApertureMask.build(W, H, shape, BBOX, 12)
    assert m.mask.dtype == np.bool_ and m.mask.shape == (H, W)
    assert m.maskf.dtype == np.float32 and m.maskf.shape == (H, W)
    assert m.shape == shape
    if shape == "none":
        assert m.mask.all()
        assert m.bbox == (0, 0, W, H)
        return
    assert m.bbox == BBOX
    assert (m.x0, m.y0, m.x1, m.y1) == BBOX
    assert m.width == 270 and m.height == 138
    assert m.center == (165, 81)
    assert m.area_fraction == pytest.approx(m.mask.mean())
    # nothing outside the bbox
    outside = m.mask.copy()
    outside[BBOX[1] : BBOX[3], BBOX[0] : BBOX[2]] = False
    assert not outside.any()
    # the bbox centre is always inside
    assert m.mask[81, 165]


def test_rect_fills_bbox_exactly() -> None:
    m = ApertureMask.build(W, H, "rect", BBOX)
    assert int(m.mask.sum()) == 270 * 138
    assert m.mask[12, 30] and m.mask[149, 299]
    assert not m.mask[11, 30] and not m.mask[12, 29] and not m.mask[150, 299]


def test_rounded_rect_carves_corners() -> None:
    m = ApertureMask.build(W, H, "rounded_rect", BBOX, 12)
    x0, y0, x1, y1 = BBOX
    for y, x in ((y0, x0), (y0, x1 - 1), (y1 - 1, x0), (y1 - 1, x1 - 1)):
        assert not m.mask[y, x]
    # edges' midpoints and the centre are kept
    assert m.mask[y0, 165] and m.mask[y1 - 1, 165] and m.mask[81, x0] and m.mask[81, x1 - 1]
    assert m.mask[81, 165]
    carved = 270 * 138 - int(m.mask.sum())
    # four quarter-circle corners of r=12: about 4·(r² − πr²/4) ≈ 124 px carved
    assert 60 < carved < 200
    # radius 0 is a plain rect
    assert np.array_equal(
        ApertureMask.build(W, H, "rounded_rect", BBOX, 0).mask,
        ApertureMask.build(W, H, "rect", BBOX).mask,
    )


def test_circle_area_is_pi_over_four_of_bbox() -> None:
    m = ApertureMask.build(W, H, "circle", BBOX)
    ratio = m.mask.sum() / (270 * 138)
    assert ratio == pytest.approx(np.pi / 4, rel=0.03)
    x0, y0, x1, y1 = BBOX
    assert not m.mask[y0, x0] and not m.mask[y1 - 1, x1 - 1]


def test_arched_is_narrower_at_top_than_body() -> None:
    m = ApertureMask.build(W, H, "arched", BBOX)
    x0, y0, x1, y1 = BBOX
    widths = m.mask.sum(axis=1)
    assert widths[y0 + 5] < widths[y0 + 40] < widths[y1 - 5]
    assert widths[y1 - 5] == 270  # the body is the full bbox width
    assert widths[y0 : y0 + 135].tolist() == sorted(widths[y0 : y0 + 135].tolist())
    assert not m.mask[y0, x0] and not m.mask[y0, x1 - 1]


def test_train_window_bottom_corners_rounded_less_than_top() -> None:
    m = ApertureMask.build(W, H, "train_window", BBOX, 12)
    x0, y0, _x1, y1 = BBOX
    top_kept = int(m.mask[y0, x0 : x0 + 15].sum())
    bot_kept = int(m.mask[y1 - 1, x0 : x0 + 15].sum())
    assert top_kept < bot_kept
    assert not m.mask[y0, x0] and not m.mask[y1 - 1, x0]
    # default radius when corner_radius=0 is still rounded
    m0 = ApertureMask.build(W, H, "train_window", BBOX, 0)
    assert not m0.mask[y0, x0]


@pytest.mark.parametrize(
    "bbox",
    [
        (30, 12, 400, 150),
        (30, 12, 300, 200),
        (-1, 12, 300, 150),
        (300, 12, 30, 150),
        (30, 150, 300, 150),
    ],
)
def test_invalid_bbox_raises(bbox: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError, match="bbox"):
        ApertureMask.build(W, H, "rect", bbox)


def test_bbox_required_unless_none() -> None:
    with pytest.raises(ValueError, match="requires a bbox"):
        ApertureMask.build(W, H, "circle", None)
    m = ApertureMask.build(W, H, "none", None)
    assert m.mask.all() and m.area_fraction == 1.0


# ---------------------------------------------------------------------------------- SceneCtx
def test_scene_ctx_rng_and_frame(tmp_path) -> None:
    pal = Palette(RAMPS)
    sc = SceneCtx(
        w=W,
        h=H,
        fps=8,
        n=480,
        seed=99,
        palette=pal,
        aperture=ApertureMask.build(W, H, "none", None),
        sprites=SpriteBank(pal, tmp_path),
    )
    assert np.array_equal(sc.rng("stars").random(5), make_rng(99, "stars").random(5))
    assert not np.array_equal(sc.rng("stars").random(5), sc.rng("dust").random(5))
    assert sc.frame(481) == FrameCtx.at(1, 480, 8, W, H)
    assert sc.loop_seconds == 60.0
