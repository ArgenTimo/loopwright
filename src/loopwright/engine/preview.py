"""Preview artifacts (ARCHITECTURE §7.8, `lw preview`): contact sheet, motion sheet, seam sheet,
per-keyframe PNGs and a 20 s ×2 preview clip, all written to ``<job>/preview/``.

Layout (all tiles are base frames upscaled ×2 nearest, each with a label strip beneath):

* ``contact.png`` — 8 keyframes at φ = k/8, 4 columns × 2 rows.
* ``motion.png``  — 4 rows (φ = 0, ¼, ½, ¾): frame t, frame t + fps/2, heat-mapped |Δ|.
* ``seam.png``    — frames N-2, N-1, 0, 1 and heat-mapped |frame(N-1) − frame(0)|.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from loopwright.engine.export import (
    BT709_TAGS,
    FFMPEG,
    _rawvideo_input,
    part_path,
    run_ffmpeg_piped,
    upscale_nearest,
    write_png,
)
from loopwright.engine.render import render_frames
from loopwright.engine.source import SceneSource

U8 = NDArray[np.uint8]
Progress = Callable[[str, int, int], None]

TILE_SCALE = 2
PAD = 4
LABEL_H = 14
BG = (18, 18, 22)
FG = (215, 215, 220)
PREVIEW_SECONDS = 20
MOTION_PHASES = (0.0, 0.25, 0.5, 0.75)
KEYFRAMES = 8
DIFF_GAIN = 4.0


# ------------------------------------------------------------------------------- layout math
def sheet_size(cols: int, rows: int, base_w: int, base_h: int) -> tuple[int, int]:
    """Pixel size of a ``cols × rows`` sheet of ×2 tiles with label strips."""
    tw, th = base_w * TILE_SCALE, base_h * TILE_SCALE
    return PAD + cols * (tw + PAD), PAD + rows * (th + LABEL_H + PAD)


def _heat_lut() -> U8:
    """256-entry ramp black → blue → red → yellow."""
    stops = np.array([[0, 0, 0], [0, 0, 255], [255, 0, 0], [255, 255, 0]], dtype=np.float32)
    x = np.linspace(0.0, 3.0, 256, dtype=np.float32)
    i = np.minimum(x.astype(np.int32), 2)
    t = (x - i)[:, None]
    lut = stops[i] * (1 - t) + stops[i + 1] * t
    out: U8 = np.clip(np.round(lut), 0, 255).astype(np.uint8)
    return out


_HEAT = _heat_lut()


def diff_heatmap(a: U8, b: U8, gain: float = DIFF_GAIN) -> U8:
    """Colorized absolute luminance difference of two RGB frames, amplified by ``gain``."""
    la = a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lb = b.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    d = np.clip(np.abs(la - lb) * gain, 0, 255).astype(np.uint8)
    out: U8 = _HEAT[d]
    return out


def make_sheet(rows: list[list[tuple[U8, str]]], base_w: int, base_h: int) -> Image.Image:
    """Arrange ``rows`` of ``(rgb_u8, label)`` tiles on a dark sheet with labels underneath."""
    cols = max(len(r) for r in rows)
    w, h = sheet_size(cols, len(rows), base_w, base_h)
    tw, th = base_w * TILE_SCALE, base_h * TILE_SCALE
    sheet = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for r, row in enumerate(rows):
        y = PAD + r * (th + LABEL_H + PAD)
        for c, (tile, label) in enumerate(row):
            x = PAD + c * (tw + PAD)
            if tile.shape[0] != base_h or tile.shape[1] != base_w:
                raise ValueError(f"tile {label!r} is {tile.shape[:2]}, want {(base_h, base_w)}")
            sheet.paste(Image.fromarray(upscale_nearest(tile, TILE_SCALE), "RGB"), (x, y))
            draw.text((x + 2, y + th + 1), label, fill=FG, font=font)
    return sheet


# ------------------------------------------------------------------------------ frame plan
def _plan(n: int, fps: int, with_video: bool) -> dict[str, list[int]]:
    keys = [k * n // KEYFRAMES for k in range(KEYFRAMES)]
    motion: list[int] = []
    for p in MOTION_PHASES:
        t = round(p * n) % n
        motion += [t, (t + fps // 2) % n]
    seam = [(n - 2) % n, (n - 1) % n, 0, 1 % n]
    video = list(range(min(n, PREVIEW_SECONDS * fps))) if with_video else []
    return {"keys": keys, "motion": motion, "seam": seam, "video": video}


def _video_command(w: int, h: int, fps: int, out: Path, audio_path: Path | None) -> list[str]:
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *_rawvideo_input(w, h, fps)]
    if audio_path is not None:
        cmd += ["-i", str(audio_path), "-map", "0:v", "-map", "1:a", "-shortest"]
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += [
        "-vf",
        f"scale=iw*{TILE_SCALE}:ih*{TILE_SCALE}:flags=neighbor:out_color_matrix=bt709:"
        "out_range=tv,format=yuv420p",
        *BT709_TAGS,
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-tune",
        "animation",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(out),
    ]
    return cmd


def make_previews(
    job_dir: Path,
    *,
    workers: int | None = None,
    with_video: bool = True,
    audio_path: Path | None = None,
    cancel: threading.Event | None = None,
    progress: Progress | None = None,
) -> dict[str, Path]:
    """Render every preview artifact for ``job_dir`` (``spec.json`` + ``scene/scene.py``).

    Returns ``{artifact name: path}`` for ``contact``, ``motion``, ``seam``, ``key_0``…``key_7``
    and, when ``with_video``, ``preview``. Progress is reported as
    ``progress(stage, done, total)`` with stages ``render``, ``sheets``, ``video``.
    """
    job_dir = Path(job_dir)
    src = SceneSource.job(job_dir)
    spec = src.spec()
    n, fps, w, h = spec.n, spec.render.fps, spec.render.base_w, spec.render.base_h
    out_dir = job_dir / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    if workers is None:
        workers = max(1, min(8, os.cpu_count() or 1))

    plan = _plan(n, fps, with_video)
    needed = sorted({f for fs in plan.values() for f in fs})
    frames: dict[int, U8] = {}

    def _render_progress(done: int, total: int) -> None:
        if progress is not None:
            progress("render", done, total)

    for f, rgb in render_frames(src, needed, workers, cancel=cancel, progress=_render_progress):
        frames[f] = rgb

    out: dict[str, Path] = {}

    # keyframes + contact sheet
    tiles: list[tuple[U8, str]] = []
    for k, f in enumerate(plan["keys"]):
        out[f"key_{k}"] = write_png(out_dir / f"key_{k}.png", frames[f])
        tiles.append((frames[f], f"phi={k / KEYFRAMES:.3f}  f={f}"))
    contact = make_sheet([tiles[:4], tiles[4:]], w, h)
    out["contact"] = out_dir / "contact.png"
    contact.save(out["contact"], format="PNG")
    if progress is not None:
        progress("sheets", 1, 3)

    # motion sheet
    rows: list[list[tuple[U8, str]]] = []
    m = plan["motion"]
    for i, p in enumerate(MOTION_PHASES):
        a, b = m[2 * i], m[2 * i + 1]
        rows.append(
            [
                (frames[a], f"phi={p:.2f}  f={a}"),
                (frames[b], f"f={b}  (+{fps // 2} = {fps // 2 / fps:.2f}s)"),
                (diff_heatmap(frames[a], frames[b]), f"|f{b} - f{a}| x{DIFF_GAIN:g}"),
            ]
        )
    out["motion"] = out_dir / "motion.png"
    make_sheet(rows, w, h).save(out["motion"], format="PNG")
    if progress is not None:
        progress("sheets", 2, 3)

    # seam sheet
    s = plan["seam"]
    seam_row: list[tuple[U8, str]] = [
        (frames[s[0]], f"f={s[0]}  (N-2)"),
        (frames[s[1]], f"f={s[1]}  (N-1)"),
        (frames[s[2]], "f=0"),
        (frames[s[3]], f"f={s[3]}"),
        (diff_heatmap(frames[s[1]], frames[s[2]]), f"|f{s[1]} - f0| x{DIFF_GAIN:g}"),
    ]
    out["seam"] = out_dir / "seam.png"
    make_sheet([seam_row], w, h).save(out["seam"], format="PNG")
    if progress is not None:
        progress("sheets", 3, 3)

    if with_video:
        video_frames = plan["video"]
        video_path = out_dir / "preview.mp4"
        cmd = _video_command(w, h, fps, part_path(video_path), audio_path)

        def chunks() -> Iterable[bytes]:
            total = len(video_frames)
            for i, f in enumerate(video_frames, start=1):
                yield np.ascontiguousarray(frames[f]).tobytes()
                if progress is not None:
                    progress("video", i, total)

        out["preview"] = run_ffmpeg_piped(cmd, video_path, chunks(), cancel=cancel)
    return out
