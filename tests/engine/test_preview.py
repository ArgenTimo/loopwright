"""make_previews: contact / motion / seam sheets with exact layout dimensions, per-keyframe PNGs
that equal the rendered frames, and (slow) a 20 s ×2 preview.mp4."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.helpers import make_spec

from loopwright.engine.export import ffprobe_info, part_path
from loopwright.engine.preview import (
    LABEL_H,
    PAD,
    TILE_SCALE,
    diff_heatmap,
    make_previews,
    sheet_size,
)
from loopwright.engine.render import render_single, wait_for_children
from loopwright.engine.source import SceneSource
from loopwright.errors import JobCancelled

# Self-contained scene: imported by file path inside spawned workers, so no test imports here.
SCENE_PY = """
import numpy as np
from loopwright.engine import FrameCtx, Layer, PostEffect, SceneCtx, Stack
from loopwright.engine import periodic as P


class Gradient(Layer):
    def __init__(self, name, stack=Stack.EXTERIOR_FAR, ramp="void"):
        super().__init__(name, stack)
        self.ramp = ramp

    def setup(self, sc):
        t = np.linspace(1.0, 0.0, sc.h, dtype=np.float32)
        self.buf = np.ones((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = sc.palette.shade(self.ramp, t)[:, None, :]

    def draw(self, fc):
        return self.buf


class Dot(Layer):
    def __init__(self, name, stack=Stack.EXTERIOR_MID, cycles=2):
        super().__init__(name, stack)
        self.cycles = cycles

    def setup(self, sc):
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.color = sc.palette.color("star", -1)
        self.y = sc.h // 3

    def draw(self, fc):
        self.buf[:] = 0.0
        x = P.scroll(fc.phase, fc.w, self.cycles)
        y = self.y + P.step(P.osc(fc.phase, 1) * 6)
        for dx in (-1, 0, 1):
            xx = (x + dx) % fc.w
            self.buf[y - 1 : y + 2, xx, :3] = self.color
            self.buf[y - 1 : y + 2, xx, 3] = 1.0
        return self.buf


def build(spec, sc):
    return [Gradient("bg"), Dot("dot"), Gradient("frame", Stack.INTERIOR, "hull")]
"""


def write_job(tmp_path: Path) -> Path:
    job = tmp_path / "20260916-test-scene-abcd"
    (job / "scene").mkdir(parents=True)
    (job / "spec.json").write_text(make_spec().dump())
    (job / "scene" / "scene.py").write_text(SCENE_PY)
    return job


def _png_size(p: Path) -> tuple[int, int]:
    with Image.open(p) as im:
        return im.size


def test_sheet_size_formula() -> None:
    assert TILE_SCALE == 2
    assert sheet_size(4, 2, 320, 180) == (4 + 4 * (640 + 4), 4 + 2 * (360 + LABEL_H + PAD))
    assert sheet_size(1, 1, 10, 10) == (PAD + 20 + PAD, PAD + 20 + LABEL_H + PAD)


def test_diff_heatmap_ramp() -> None:
    a = np.zeros((2, 4, 3), dtype=np.uint8)
    b = a.copy()
    b[0, 1] = 255  # max luminance diff
    b[0, 2] = 16  # small diff, amplified x4 -> ~64 -> blue-ish
    hm = diff_heatmap(a, b)
    assert hm.shape == (2, 4, 3) and hm.dtype == np.uint8
    assert tuple(hm[0, 0]) == (0, 0, 0)  # no diff -> black
    assert tuple(hm[0, 1]) == (255, 255, 0)  # saturated -> yellow
    assert hm[0, 2, 2] > 100 and hm[0, 2, 0] == 0  # in the blue segment
    assert np.array_equal(hm[1], np.zeros((4, 3), dtype=np.uint8))


def test_make_previews_sheets_and_keyframes(tmp_path: Path) -> None:
    job = write_job(tmp_path)
    stages: list[tuple[str, int, int]] = []
    out = make_previews(job, workers=4, with_video=False, progress=lambda *a: stages.append(a))
    pv = job / "preview"
    assert set(out) == {"contact", "motion", "seam", *(f"key_{k}" for k in range(8))}
    assert out["contact"] == pv / "contact.png"
    assert _png_size(pv / "contact.png") == (2580, 760)
    assert _png_size(pv / "motion.png") == (1936, 1516)
    assert _png_size(pv / "seam.png") == (3224, 382)
    assert not (pv / "preview.mp4").exists()

    # keyframes are the actual rendered frames k*N/8 at base size
    src = SceneSource.job(job)
    n = 480
    for k in range(8):
        p = pv / f"key_{k}.png"
        assert out[f"key_{k}"] == p
        with Image.open(p) as im:
            assert im.size == (320, 180)
            got = np.asarray(im.convert("RGB"))
        assert np.array_equal(got, render_single(src, k * n // 8)), f"key_{k}"

    # the contact sheet's first tile is key_0 upscaled x2 at (PAD, PAD)
    with Image.open(pv / "contact.png") as im:
        sheet = np.asarray(im.convert("RGB"))
    key0 = np.asarray(Image.open(pv / "key_0.png").convert("RGB"))
    tile = sheet[PAD : PAD + 360, PAD : PAD + 640]
    assert np.array_equal(tile[::2, ::2], key0)
    # a label strip exists under the tile (some light pixels on the dark background)
    strip = sheet[PAD + 360 : PAD + 360 + LABEL_H, PAD : PAD + 640]
    assert (strip.max(axis=2) > 150).any()

    # progress covered rendering and the three sheets
    render_steps = [s for s in stages if s[0] == "render"]
    assert render_steps and render_steps[-1][1] == render_steps[-1][2]
    assert [s for s in stages if s[0] == "sheets"] == [
        ("sheets", 1, 3),
        ("sheets", 2, 3),
        ("sheets", 3, 3),
    ]
    assert wait_for_children() == []


def test_make_previews_cancel(tmp_path: Path) -> None:
    job = write_job(tmp_path)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        make_previews(job, workers=2, with_video=False, cancel=cancel)
    assert not (job / "preview" / "contact.png").exists()
    assert wait_for_children() == []


@pytest.mark.slow
def test_make_previews_video(tmp_path: Path) -> None:
    job = write_job(tmp_path)
    t0 = time.perf_counter()
    out = make_previews(job, workers=8, with_video=True)
    print(f"\nmake_previews (with video): {time.perf_counter() - t0:.1f}s")
    mp4 = job / "preview" / "preview.mp4"
    assert out["preview"] == mp4 and mp4.is_file() and not part_path(mp4).exists()
    info = ffprobe_info(mp4)
    assert (info["width"], info["height"]) == (640, 360)
    assert info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p"
    assert abs(info["duration"] - 20.0) <= 0.2
    assert info["nb_frames"] == 160
    assert "audio_codec" not in info
