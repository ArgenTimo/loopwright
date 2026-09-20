"""Thumbnail rendering (ARCHITECTURE §14.1): exact size, nearest-neighbour, ≤ 2 MB."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.helpers import spec_dict

from loopwright.engine.render import render_single
from loopwright.engine.source import SceneSource
from loopwright.publish.thumbnail import (
    MAX_BYTES,
    THUMB_H,
    THUMB_W,
    encode_jpeg,
    make_thumbnail,
    thumbnail_frame,
)
from loopwright.schema.spec import SceneSpec

# Two layers with per-frame movement, so a wrong frame index is visible as a different image.
SCENE_SRC = """
from loopwright.engine import Stack
from loopwright.effects import get_effect as E


def build(spec, sc):
    return [
        E("sky_gradient")(name="space", stack=Stack.EXTERIOR_FAR, ramp="void", stops=[0.0, 1.0]),
        E("starfield")(name="stars", stack=Stack.EXTERIOR_FAR, density=0.004, twinkle_cycles=3,
                       ramp="star", bright_fraction=0.12),
        E("aperture_frame")(name="viewport", stack=Stack.INTERIOR, thickness=10, ramp="hull",
                            rivets=True),
    ]
"""


def make_job(tmp_path: Path, **spec_overrides: object) -> Path:
    job = tmp_path / "jobs" / "20260919-thumb-0001"
    (job / "scene").mkdir(parents=True)
    d = spec_dict(**spec_overrides)
    d["publish"] = {
        "title": "Orbital Observatory — 8 Hours of Deep Focus Ambience",
        "description": "d",
        "tags": ["pixel art"],
        "thumbnail_phase": d.pop("_phase", 0.0),  # type: ignore[arg-type]
    }
    (job / "spec.json").write_text(json.dumps(d))
    (job / "scene" / "scene.py").write_text(SCENE_SRC)
    return job


@pytest.mark.parametrize(
    ("base_w", "base_h", "scale", "factor"),
    [(480, 270, 8, 4), (320, 180, 12, 6)],
)
def test_thumbnail_is_exactly_1920x1080_for_both_base_sizes(
    tmp_path: Path, lw_root: Path, base_w: int, base_h: int, scale: int, factor: int
) -> None:
    job = make_job(
        tmp_path,
        render={"base_w": base_w, "base_h": base_h, "scale": scale, "fps": 8, "loop_seconds": 60},
        aperture={"shape": "rounded_rect", "bbox": [20, 10, base_w - 20, base_h - 10]},
    )
    out = make_thumbnail(job)

    assert out == job / "render" / "thumbnail.jpg"
    with Image.open(out) as img:
        assert img.size == (THUMB_W, THUMB_H)
        assert (THUMB_W // base_w, THUMB_H // base_h) == (factor, factor)
    assert out.stat().st_size <= MAX_BYTES
    assert not list((job / "render").glob("*.part*")), "no temp file survives"


def test_upscale_is_nearest_neighbour(tmp_path: Path, lw_root: Path) -> None:
    """Every base pixel must become a uniform factor×factor block (I4)."""
    job = make_job(tmp_path)
    spec = SceneSpec.load(job / "spec.json")
    factor = THUMB_W // spec.render.base_w

    out = make_thumbnail(job, spec)

    base = render_single(SceneSource.job(job), thumbnail_frame(spec)).astype(np.int16)
    with Image.open(out) as img:
        big = np.asarray(img.convert("RGB"), dtype=np.int16)

    # 1. every base pixel is at the centre of its block
    centre = big[factor // 2 :: factor, factor // 2 :: factor, :]
    assert np.abs(centre - base).mean() < 4.0

    # 2. blocks whose base 3×3 neighbourhood is flat must be flat in the output too. (Blocks at a
    #    hard edge carry JPEG ringing from the 8×8 DCT grid, which says nothing about the scaler.)
    blocks = big.reshape(spec.render.base_h, factor, spec.render.base_w, factor, 3)
    spread = (blocks.max(axis=(1, 3)) - blocks.min(axis=(1, 3))).max(axis=2)
    flat = np.ones_like(spread, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            flat &= (
                np.roll(np.roll(base, dy, axis=0), dx, axis=1)
                .astype(np.int16)
                .__eq__(base)
                .all(axis=2)
            )
    assert flat.mean() > 0.2, "the test scene must have enough flat area to judge"
    assert spread[flat].max() <= 6, f"flat block spread {spread[flat].max()}: not nearest-neighbour"

    # 3. the image is blocky on the factor grid: a smooth upscale would spread the steps evenly.
    gray = big.mean(axis=2)
    d = np.abs(np.diff(gray, axis=1))
    cols = np.arange(d.shape[1])
    on_grid = d[:, (cols + 1) % factor == 0].mean()
    inside = d[:, (cols + 1) % factor != 0].mean()
    assert on_grid > 5 * max(inside, 1e-6), (
        f"steps inside blocks ({inside:.3f}) vs on the grid ({on_grid:.3f})"
    )


def test_thumbnail_phase_picks_the_frame(tmp_path: Path, lw_root: Path) -> None:
    job = make_job(tmp_path)
    spec = SceneSpec.load(job / "spec.json")
    assert spec.publish is not None
    assert thumbnail_frame(spec) == 0

    half = spec.model_copy(
        update={"publish": spec.publish.model_copy(update={"thumbnail_phase": 0.5})}
    )
    assert thumbnail_frame(half) == spec.n // 2

    a = make_thumbnail(job, spec, job / "render" / "a.jpg")
    b = make_thumbnail(job, half, job / "render" / "b.jpg")
    with Image.open(a) as ia, Image.open(b) as ib:
        assert np.asarray(ia).shape == np.asarray(ib).shape
        assert not np.array_equal(np.asarray(ia), np.asarray(ib)), "φ=0.5 renders another frame"


def test_thumbnail_phase_defaults_to_zero_without_a_publish_plan(tmp_path: Path) -> None:
    spec = SceneSpec.model_validate(spec_dict())
    assert spec.publish is None
    assert thumbnail_frame(spec) == 0


def gradient_image() -> Image.Image:
    """A pixel-art-ish frame: broad flat bands, a little dither noise. Compresses like a scene."""
    rng = np.random.default_rng(7)
    y = np.linspace(0, 255, THUMB_H, dtype=np.float32)[:, None]
    x = np.linspace(0, 64, THUMB_W, dtype=np.float32)[None, :]
    band = ((y + x) // 16 * 16 + rng.integers(0, 6, size=(THUMB_H, THUMB_W))).clip(0, 255)
    return Image.fromarray(np.stack([band] * 3, axis=2).astype(np.uint8), mode="RGB")


def test_quality_steps_down_until_the_image_fits() -> None:
    image = gradient_image()

    at_90, q90 = encode_jpeg(image, max_bytes=MAX_BYTES)
    assert q90 == 90 and len(at_90) <= MAX_BYTES

    small, quality = encode_jpeg(image, max_bytes=len(at_90) - 1)
    assert quality < 90 and len(small) < len(at_90)


def test_encode_returns_the_smallest_it_can_even_when_nothing_fits() -> None:
    rng = np.random.default_rng(11)
    noise = rng.integers(0, 255, size=(THUMB_H, THUMB_W, 3), dtype=np.uint8)
    data, quality = encode_jpeg(Image.fromarray(noise, mode="RGB"), max_bytes=1)
    assert quality == 70 and data, "the caller still gets the best effort, not an exception"
