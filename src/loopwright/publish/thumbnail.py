"""Thumbnail rendering (ARCHITECTURE §14.1).

One frame of the scene at ``spec.publish.thumbnail_phase``, nearest-neighbour upscaled to
1920×1080 (×4 from 480×270, ×6 from 320×180 — I4: integer pixels only) and saved as JPEG at
quality 90, stepping the quality down until the file fits YouTube's 2 MB limit. 4:4:4 chroma
(``subsampling=0``) keeps single-pixel details from bleeding, which 4:2:0 would smear.
Text overlays are off in v1.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from loopwright.engine.export import upscale_nearest
from loopwright.engine.render import render_single
from loopwright.engine.source import SceneSource
from loopwright.pipeline.jobs import write_atomic
from loopwright.schema.spec import SceneSpec

THUMB_W = 1920
THUMB_H = 1080
MAX_BYTES = 2 * 1024 * 1024
QUALITY_STEPS: tuple[int, ...] = (90, 85, 80, 75, 70)


def thumbnail_frame(spec: SceneSpec) -> int:
    """Frame index for ``publish.thumbnail_phase`` (φ=0 when no publish plan exists yet)."""
    phase = spec.publish.thumbnail_phase if spec.publish is not None else 0.0
    return round(float(phase) * spec.n) % spec.n


def encode_jpeg(image: Image.Image, max_bytes: int = MAX_BYTES) -> tuple[bytes, int]:
    """JPEG bytes at the highest quality in ``QUALITY_STEPS`` that fits ``max_bytes``."""
    data = b""
    quality = QUALITY_STEPS[0]
    for quality in QUALITY_STEPS:
        buf = io.BytesIO()
        # No `optimize=True`: Pillow's optimizing encoder needs a buffer larger than MAXBLOCK for
        # an incompressible 1920×1080 frame and raises "broken data stream" instead. The few
        # percent it would save are not worth a failure mode that depends on the image content.
        image.save(buf, format="JPEG", quality=quality, subsampling=0)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            return data, quality
    return data, quality


def make_thumbnail(
    job_dir: Path,
    spec: SceneSpec | None = None,
    out: Path | None = None,
    *,
    sprites_dir: Path | None = None,
) -> Path:
    """Render ``render/thumbnail.jpg`` for a job workspace and return its path."""
    job_dir = Path(job_dir)
    spec = spec if spec is not None else SceneSpec.load(job_dir / "spec.json")
    out = Path(out) if out is not None else job_dir / "render" / "thumbnail.jpg"

    frame = thumbnail_frame(spec)
    rgb = render_single(SceneSource.job(job_dir, sprites_dir), frame)
    factor = THUMB_W // spec.render.base_w
    big = upscale_nearest(rgb, factor)
    if big.shape[:2] != (THUMB_H, THUMB_W):
        raise ValueError(
            f"thumbnail would be {big.shape[1]}x{big.shape[0]}, expected {THUMB_W}x{THUMB_H}"
        )
    data, _quality = encode_jpeg(Image.fromarray(big, mode="RGB"))
    write_atomic(out, data)
    return out


__all__ = [
    "MAX_BYTES",
    "QUALITY_STEPS",
    "THUMB_H",
    "THUMB_W",
    "encode_jpeg",
    "make_thumbnail",
    "thumbnail_frame",
]
