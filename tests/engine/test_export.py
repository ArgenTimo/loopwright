"""ffmpeg export: loop-clip command/encode, concat mux, ffprobe, cancellation and cleanup.

Fast tests use tiny synthetic clips; the 4K encode of the real small spec is ``slow``.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import numpy as np
import psutil
import pytest
from tests.helpers import make_spec

from loopwright.engine.export import (
    FFMPEG,
    concat_mux,
    encode_loop_clip,
    ffprobe_info,
    loop_clip_command,
    part_path,
    run_ffmpeg_piped,
    upscale_nearest,
    write_png,
)
from loopwright.engine.source import SceneSource
from loopwright.errors import JobCancelled


def _ffmpeg_children() -> list[str]:
    return [p.name() for p in psutil.Process().children(recursive=True) if "ffmpeg" in p.name()]


def _tiny_loop(path: Path, seconds: int = 2, fps: int = 8) -> Path:
    """A 64×36 loop clip with the §7.8 GOP structure, made from a synthetic pattern."""
    cmd = loop_clip_command(64, 36, fps, 1, part_path(path), preset="ultrafast", crf=30)
    n = seconds * fps

    def chunks() -> Iterable[bytes]:
        for i in range(n):
            frame = np.zeros((36, 64, 3), dtype=np.uint8)
            frame[:, : (i * 4) % 64] = (200, 40, 40)
            yield frame.tobytes()

    return run_ffmpeg_piped(cmd, path, chunks())


# ------------------------------------------------------------------------------- pure helpers
def test_upscale_nearest_repeats_pixels() -> None:
    a = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    b = upscale_nearest(a, 3)
    assert b.shape == (6, 9, 3)
    assert np.array_equal(b[::3, ::3], a)
    assert np.array_equal(b[1::3, 2::3], a)
    assert upscale_nearest(a, 1) is a
    with pytest.raises(ValueError):
        upscale_nearest(a, 0)


def test_write_png_roundtrip(tmp_path: Path) -> None:
    from PIL import Image

    rgb = np.random.default_rng(1).integers(0, 255, size=(9, 13, 3), dtype=np.uint8)
    p = write_png(tmp_path / "sub" / "a.png", rgb)
    assert p.is_file()
    back = np.asarray(Image.open(p).convert("RGB"))
    assert np.array_equal(back, rgb)


def test_loop_clip_command_matches_spec_7_8() -> None:
    cmd = loop_clip_command(480, 270, 12, 8, Path("x.mp4.part"))
    s = " ".join(cmd)
    assert cmd[0] == FFMPEG
    assert "-f rawvideo -pix_fmt rgb24 -s 480x270 -r 12 -i -" in s
    assert "scale=iw*8:ih*8:flags=neighbor:out_color_matrix=bt709:out_range=tv,format=yuv420p" in s
    assert "-colorspace bt709 -color_primaries bt709 -color_trc bt709" in s
    assert "-c:v libx264 -preset slow -crf 16 -tune animation" in s
    assert "-g 24 -keyint_min 24 -sc_threshold 0 -bf 2 -flags +cgop" in s
    assert "-movflags +faststart" in s
    assert cmd[-1] == "x.mp4.part"


# ----------------------------------------------------------------------- ffmpeg process semantics
def test_tiny_loop_probe_and_gop(tmp_path: Path) -> None:
    out = _tiny_loop(tmp_path / "loop.mp4", seconds=2, fps=8)
    assert out.is_file() and not part_path(out).exists()
    info = ffprobe_info(out)
    assert (info["width"], info["height"]) == (64, 36)
    assert info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p"
    assert info["color_space"] == info["color_primaries"] == info["color_transfer"] == "bt709"
    assert Fraction(info["r_frame_rate"]) == 8
    assert abs(info["duration"] - 2.0) < 0.05
    assert info["nb_frames"] == 16
    assert "audio_codec" not in info
    # closed GOP of 2*fps: keyframes at 0 and 16 frames -> exactly 1 IDR per second
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "frame=key_frame",
            "-of",
            "csv=p=0",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    flags = [line.split(",")[0] for line in probe.stdout.split()]
    assert len(flags) == 16
    keys = [i for i, flag in enumerate(flags) if flag == "1"]
    assert keys == [0], keys  # 16 frames, GOP 16 -> only frame 0 is a keyframe


def test_ffmpeg_failure_raises_with_stderr_and_no_part(tmp_path: Path) -> None:
    out = tmp_path / "bad.mp4"
    cmd = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "8x8",
        "-r",
        "8",
        "-i",
        "-",
        "-c:v",
        "no_such_codec",
        str(part_path(out)),
    ]
    with pytest.raises(RuntimeError, match=r"no_such_codec|ffmpeg"):
        run_ffmpeg_piped(cmd, out, [bytes(8 * 8 * 3)] * 4)
    assert not out.exists() and not part_path(out).exists()
    assert _ffmpeg_children() == []


def test_cancel_during_pipe_kills_ffmpeg_and_removes_part(tmp_path: Path) -> None:
    out = tmp_path / "c.mp4"
    cancel = threading.Event()
    cmd = loop_clip_command(64, 36, 8, 1, part_path(out), preset="ultrafast", crf=30)

    def chunks() -> Iterable[bytes]:
        for i in range(200):
            if i == 10:
                cancel.set()
            yield bytes(64 * 36 * 3)

    t0 = time.perf_counter()
    with pytest.raises(JobCancelled):
        run_ffmpeg_piped(cmd, out, chunks(), cancel=cancel)
    assert time.perf_counter() - t0 < 10
    assert not out.exists() and not part_path(out).exists()
    assert _ffmpeg_children() == []


def test_concat_mux_video_only_and_progress(tmp_path: Path) -> None:
    loop = _tiny_loop(tmp_path / "loop.mp4", seconds=2, fps=8)
    fracs: list[float] = []
    final = concat_mux(loop, None, 5.0, tmp_path / "final.mp4", progress=fracs.append)
    info = ffprobe_info(final)
    assert abs(info["duration"] - 5.0) < 0.3
    assert info["codec_name"] == "h264" and (info["width"], info["height"]) == (64, 36)
    assert "audio_codec" not in info
    assert fracs == sorted(fracs) and fracs[-1] == 1.0
    assert not (tmp_path / "final.concat.txt").exists()
    assert not part_path(final).exists()


def test_concat_mux_with_audio(tmp_path: Path) -> None:
    loop = _tiny_loop(tmp_path / "loop.mp4", seconds=2, fps=8)
    wav = tmp_path / "a.wav"
    subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=9",
            "-ar",
            "44100",
            str(wav),
        ],
        check=True,
    )
    final = concat_mux(loop, wav, 7.0, tmp_path / "final.mp4")
    info = ffprobe_info(final)
    assert abs(info["duration"] - 7.0) < 0.3
    assert info["audio_codec"] == "aac"
    assert info["sample_rate"] == 48000
    assert info["channels"] == 1
    assert info["bit_rate"] is None or info["bit_rate"] > 100_000


def test_concat_mux_cancel(tmp_path: Path) -> None:
    loop = _tiny_loop(tmp_path / "loop.mp4", seconds=2, fps=8)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        concat_mux(loop, None, 5.0, tmp_path / "final.mp4", cancel=cancel)
    assert not (tmp_path / "final.mp4").exists()
    assert not (tmp_path / "final.mp4.part").exists()
    assert _ffmpeg_children() == []


# ------------------------------------------------------------------------------------- slow
@pytest.mark.slow
def test_encode_loop_clip_4k_and_mux(tmp_path: Path) -> None:
    spec = make_spec()  # 320x180 ×12 -> 3840x2160, 8 fps, 60 s, N=480
    src = SceneSource.from_factory("tests.helpers:simple_items", spec)
    loop = tmp_path / "render" / "loop.mp4"
    seen: list[int] = []
    t0 = time.perf_counter()
    out = encode_loop_clip(src, loop, workers=8, progress=lambda d, t: seen.append(d))
    enc_s = time.perf_counter() - t0
    print(
        f"\nencode_loop_clip: {spec.n} frames -> {out.stat().st_size / 1e6:.1f} MB in {enc_s:.1f}s"
    )
    assert out == loop and loop.is_file() and not part_path(loop).exists()
    assert seen[-1] == spec.n and seen == sorted(seen)
    info = ffprobe_info(loop)
    assert (info["width"], info["height"]) == (3840, 2160)
    assert info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p"
    assert info["color_space"] == info["color_primaries"] == info["color_transfer"] == "bt709"
    assert Fraction(info["r_frame_rate"]) == 8
    assert abs(info["duration"] - 60.0) <= 0.2
    assert info["nb_frames"] == spec.n

    t0 = time.perf_counter()
    fracs: list[float] = []
    final = concat_mux(loop, None, 130.0, tmp_path / "render" / "final.mp4", progress=fracs.append)
    mux_s = time.perf_counter() - t0
    print(f"concat_mux 130 s: {mux_s:.1f}s")
    finfo = ffprobe_info(final)
    assert abs(finfo["duration"] - 130.0) <= 1.0
    assert finfo["codec_name"] == "h264" and (finfo["width"], finfo["height"]) == (3840, 2160)
    # stream copy cuts on packet DTS, so up to the B-frame reorder depth (-bf 2) may leak past -t
    assert 130 * 8 <= finfo["nb_frames"] <= 130 * 8 + 2, finfo["nb_frames"]
    assert fracs[-1] == 1.0


@pytest.mark.slow
def test_encode_loop_clip_cancel_leaves_nothing(tmp_path: Path) -> None:
    src = SceneSource.from_factory("tests.helpers:simple_items", make_spec())
    loop = tmp_path / "loop.mp4"
    cancel = threading.Event()

    def progress(done: int, total: int) -> None:
        if done == 40:
            cancel.set()

    t0 = time.perf_counter()
    with pytest.raises(JobCancelled):
        encode_loop_clip(src, loop, workers=4, cancel=cancel, progress=progress)
    assert time.perf_counter() - t0 < 30
    assert not loop.exists() and not part_path(loop).exists()
    assert _ffmpeg_children() == []
