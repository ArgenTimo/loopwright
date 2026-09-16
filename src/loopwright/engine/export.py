"""ffmpeg export (ARCHITECTURE §7.8): loop clip, concat + audio mux, ffprobe, PNG helpers.

Every encoder call writes to ``<out>.part`` first and renames atomically on success. ffmpeg runs
in its own session/process group so that a cancel (or a failure) can kill it and any children
cleanly: SIGTERM, then SIGKILL after a grace period. Partial files never survive a failure.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from loopwright.engine.render import render_frames
from loopwright.engine.source import SceneSource
from loopwright.errors import JobCancelled

U8 = NDArray[np.uint8]

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

#: Seconds to wait after SIGTERM before SIGKILL.
KILL_GRACE_S = 3.0
#: Bytes of ffmpeg stderr kept for error messages.
STDERR_TAIL = 4000


# ------------------------------------------------------------------------------ small helpers
def upscale_nearest(rgb_u8: U8, factor: int) -> U8:
    """Integer nearest-neighbour upscale (I4) via ``np.repeat`` on both axes."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return rgb_u8
    return np.repeat(np.repeat(rgb_u8, factor, axis=0), factor, axis=1)


def write_png(path: Path, rgb_u8: U8) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb_u8), mode="RGB").save(path, format="PNG")
    return path


def part_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".part")


def _tail(f: IO[bytes]) -> str:
    try:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - STDERR_TAIL))
        return f.read().decode("utf-8", "replace").strip()
    except (OSError, ValueError):
        return ""


class FfmpegProc:
    """A running ffmpeg in its own process group, with stderr captured to a temp file."""

    def __init__(self, cmd: list[str], *, stdin: bool, stdout_pipe: bool = False) -> None:
        self.cmd = cmd
        self.stderr_file: IO[bytes] = tempfile.TemporaryFile()  # noqa: SIM115 — closed in cleanup()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
            stdout=subprocess.PIPE if stdout_pipe else subprocess.DEVNULL,
            stderr=self.stderr_file,
            start_new_session=True,
        )

    def kill_group(self) -> None:
        """SIGTERM the process group, then SIGKILL after ``KILL_GRACE_S``."""
        p = self.proc
        if p.poll() is not None:
            return
        for sig, wait in ((signal.SIGTERM, KILL_GRACE_S), (signal.SIGKILL, 5.0)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                return
            try:
                p.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def close_stdin(self) -> None:
        if self.proc.stdin is not None:
            with contextlib.suppress(OSError):
                self.proc.stdin.close()

    def stderr_tail(self) -> str:
        return _tail(self.stderr_file)

    def cleanup(self) -> None:
        self.close_stdin()
        if self.proc.stdout is not None:
            self.proc.stdout.close()
        self.stderr_file.close()


def _finish_or_raise(ff: FfmpegProc, part: Path, out_path: Path) -> Path:
    """Wait for ffmpeg; on success rename ``part`` → ``out_path``, else delete and raise."""
    ff.close_stdin()
    rc = ff.proc.wait()
    if rc != 0:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg exited with {rc} ({' '.join(ff.cmd[:3])} …):\n{ff.stderr_tail()}"
        )
    if not part.is_file():
        raise RuntimeError(f"ffmpeg exited 0 but produced no file: {part}")
    part.replace(out_path)
    return out_path


def _abort(ff: FfmpegProc, part: Path) -> None:
    ff.kill_group()
    part.unlink(missing_ok=True)


def run_ffmpeg_piped(
    cmd: list[str],
    out_path: Path,
    chunks: Iterable[bytes],
    *,
    cancel: threading.Event | None = None,
) -> Path:
    """Run ``cmd`` (which must end with the ``.part`` output path) feeding ``chunks`` to stdin.

    ``chunks`` may raise :class:`JobCancelled`; it and any other failure kills the ffmpeg process
    group and removes the partial file before re-raising.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(out_path)
    part.unlink(missing_ok=True)
    ff = FfmpegProc(cmd, stdin=True)
    stdin = ff.proc.stdin
    assert stdin is not None
    try:
        for chunk in chunks:
            if cancel is not None and cancel.is_set():
                raise JobCancelled("export cancelled")
            try:
                stdin.write(chunk)
            except (BrokenPipeError, OSError) as exc:
                ff.close_stdin()
                rc = ff.proc.wait()
                part.unlink(missing_ok=True)
                raise RuntimeError(
                    f"ffmpeg closed its input early (exit {rc}):\n{ff.stderr_tail()}"
                ) from exc
        if cancel is not None and cancel.is_set():
            raise JobCancelled("export cancelled")
        return _finish_or_raise(ff, part, out_path)
    except BaseException:
        _abort(ff, part)
        raise
    finally:
        ff.cleanup()


def _rawvideo_input(w: int, h: int, fps: int) -> list[str]:
    return ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]


BT709_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


def loop_clip_command(
    w: int, h: int, fps: int, scale: int, out: Path, *, preset: str = "slow", crf: int = 16
) -> list[str]:
    """The §7.8 loop-clip command: rawvideo rgb24 on stdin, nearest upscale in ffmpeg, closed
    GOPs of ``2·fps`` so the concat demuxer can repeat the clip without re-encoding."""
    gop = 2 * fps
    return [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        *_rawvideo_input(w, h, fps),
        "-vf",
        f"scale=iw*{scale}:ih*{scale}:flags=neighbor:out_color_matrix=bt709:out_range=tv,"
        "format=yuv420p",
        *BT709_TAGS,
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-tune",
        "animation",
        "-g",
        str(gop),
        "-keyint_min",
        str(gop),
        "-sc_threshold",
        "0",
        "-bf",
        "2",
        "-flags",
        "+cgop",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(out),
    ]


def encode_loop_clip(
    src: SceneSource,
    out_path: Path,
    *,
    workers: int = 8,
    cancel: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
    preset: str = "slow",
    crf: int = 16,
) -> Path:
    """Render all ``N`` frames and encode ``render/loop.mp4`` at 3840×2160 (§7.8)."""
    spec = src.spec()
    r = spec.render
    out_path = Path(out_path)
    cmd = loop_clip_command(
        r.base_w, r.base_h, r.fps, r.scale, part_path(out_path), preset=preset, crf=crf
    )

    def chunks() -> Iterable[bytes]:
        for _f, rgb in render_frames(src, range(spec.n), workers, cancel=cancel, progress=progress):
            yield np.ascontiguousarray(rgb).tobytes()

    return run_ffmpeg_piped(cmd, out_path, chunks(), cancel=cancel)


# ------------------------------------------------------------------------------------ ffprobe
def ffprobe_info(path: Path) -> dict[str, Any]:
    """Container/stream facts via ``ffprobe -show_streams -show_format -of json``.

    Keys: width, height, codec_name, pix_fmt, color_space, color_primaries, color_transfer,
    r_frame_rate, duration (float s), nb_frames (int | None), and if an audio stream exists:
    audio_codec, sample_rate, channels, bit_rate. ``raw`` holds the full ffprobe document.
    """
    cmd = [
        FFPROBE,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {res.stderr.strip()[-STDERR_TAIL:]}")
    doc = json.loads(res.stdout or "{}")
    streams: list[dict[str, Any]] = doc.get("streams", [])
    fmt: dict[str, Any] = doc.get("format", {})
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    info: dict[str, Any] = {"raw": doc}
    dur = fmt.get("duration") or (video or {}).get("duration")
    info["duration"] = float(dur) if dur is not None else None
    if video is not None:
        info.update(
            width=int(video.get("width", 0)),
            height=int(video.get("height", 0)),
            codec_name=video.get("codec_name"),
            pix_fmt=video.get("pix_fmt"),
            color_space=video.get("color_space"),
            color_primaries=video.get("color_primaries"),
            color_transfer=video.get("color_transfer"),
            r_frame_rate=video.get("r_frame_rate"),
            nb_frames=int(video["nb_frames"]) if "nb_frames" in video else None,
        )
    if audio is not None:
        info.update(
            audio_codec=audio.get("codec_name"),
            sample_rate=int(audio.get("sample_rate", 0)),
            channels=int(audio.get("channels", 0)),
            bit_rate=int(audio["bit_rate"]) if "bit_rate" in audio else None,
        )
    return info


# --------------------------------------------------------------------------------- concat mux
def _parse_out_time_us(line: str) -> int | None:
    key, _, val = line.strip().partition("=")
    if key in ("out_time_us", "out_time_ms"):  # both are microseconds in ffmpeg 6
        try:
            return int(val)
        except ValueError:
            return None
    return None


def _quote_concat(path: Path) -> str:
    return "file '" + str(path.resolve()).replace("'", "'\\''") + "'"


def concat_mux(
    loop_mp4: Path,
    audio_path: Path | None,
    duration_s: float,
    out_path: Path,
    *,
    cancel: threading.Event | None = None,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Repeat ``loop_mp4`` with the concat demuxer (stream copy) and mux ``audio_path`` (AAC
    256k / 48 kHz) into ``out_path`` cut at ``duration_s``. ``progress(fraction)`` from
    ``-progress pipe:1``."""
    loop_mp4 = Path(loop_mp4)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    loop_seconds = ffprobe_info(loop_mp4)["duration"]
    if not loop_seconds or loop_seconds <= 0:
        raise RuntimeError(f"cannot determine duration of {loop_mp4}")
    repeats = max(1, math.ceil(duration_s / loop_seconds))
    list_txt = out_path.with_name(out_path.stem + ".concat.txt")
    list_txt.write_text("\n".join([_quote_concat(loop_mp4)] * repeats) + "\n")
    part = part_path(out_path)
    part.unlink(missing_ok=True)

    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-progress", "pipe:1"]
    cmd += ["-f", "concat", "-safe", "0", "-i", str(list_txt)]
    if audio_path is not None:
        cmd += ["-i", str(audio_path), "-map", "0:v", "-map", "1:a"]
        cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    else:
        cmd += ["-map", "0:v", "-c:v", "copy"]
    cmd += ["-t", f"{duration_s:.3f}", "-movflags", "+faststart", "-f", "mp4", str(part)]

    ff = FfmpegProc(cmd, stdin=False, stdout_pipe=True)
    latest_us = 0
    lock = threading.Lock()

    def reader() -> None:
        nonlocal latest_us
        assert ff.proc.stdout is not None
        for raw in ff.proc.stdout:
            us = _parse_out_time_us(raw.decode("utf-8", "replace"))
            if us is not None:
                with lock:
                    latest_us = max(latest_us, us)

    t = threading.Thread(target=reader, name="ffmpeg-progress", daemon=True)
    t.start()
    reported = -1.0
    try:
        while ff.proc.poll() is None:
            if cancel is not None and cancel.is_set():
                raise JobCancelled("mux cancelled")
            if progress is not None:
                with lock:
                    frac = min(1.0, latest_us / 1e6 / duration_s) if duration_s > 0 else 1.0
                if frac > reported:
                    reported = frac
                    progress(frac)
            time.sleep(0.1)
        t.join(timeout=5)
        out = _finish_or_raise(ff, part, out_path)
        if progress is not None and reported < 1.0:
            progress(1.0)
        return out
    except BaseException:
        _abort(ff, part)
        raise
    finally:
        ff.cleanup()
        list_txt.unlink(missing_ok=True)
