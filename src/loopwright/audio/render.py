"""Streaming audio render (ARCHITECTURE §8.1, §8.4): blocks from ``Mix`` → optional
``MasterChain`` → FLAC via soundfile, atomically renamed on completion. Memory stays flat
(one block plus filter state) whatever the duration."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from loopwright.audio.base import Mix, Stereo
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.master import MasterChain
from loopwright.errors import JobCancelled

__all__ = ["RenderInfo", "render_audio", "render_to_array"]

_FLAC_COMPRESSION = 0.35  # libsndfile level ≈ 3: fast, still ~50 % smaller than PCM


@dataclass(frozen=True)
class RenderInfo:
    samples: int
    seconds: float
    peak: float  # max |sample| written (after mastering, before clipping)
    rms: float
    blocks: int
    wall_s: float

    @property
    def realtime_factor(self) -> float:
        return self.seconds / self.wall_s if self.wall_s > 0 else float("inf")

    def as_dict(self) -> dict[str, float | int]:
        d: dict[str, float | int] = dict(asdict(self))
        d["realtime_factor"] = self.realtime_factor
        return d


def _blocks(total: int, block_s: float, sr: int) -> tuple[int, int]:
    block = max(1, round(block_s * sr))
    return block, -(-total // block)


def render_audio(
    mix: Mix,
    ac: AudioCtx,
    out_path: Path,
    *,
    block_s: float = 10.0,
    master: MasterChain | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: threading.Event | None = None,
) -> RenderInfo:
    """Render ``ac.duration_s`` of ``mix`` to ``out_path`` (48 kHz stereo FLAC, 24-bit).

    Writes ``<out_path>.part`` and renames on success. ``progress(block_index, n_blocks)`` is
    called after each block (1-based index). If ``cancel`` is set before a block, the partial
    file is deleted and ``JobCancelled`` is raised. The ``Mix`` is set up here and must be fresh.
    """
    out_path = Path(out_path)
    part = out_path.with_name(out_path.name + ".part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mix.setup(ac)
    total = ac.total_samples
    block, n_blocks = _blocks(total, block_s, ac.sr)
    t0 = time.perf_counter()
    peak = 0.0
    sumsq = 0.0
    written = 0
    try:
        with sf.SoundFile(
            str(part),
            "w",
            samplerate=ac.sr,
            channels=2,
            format="FLAC",
            subtype="PCM_24",
            compression_level=_FLAC_COMPRESSION,
        ) as fh:
            for i in range(n_blocks):
                if cancel is not None and cancel.is_set():
                    raise JobCancelled("audio render cancelled")
                n = min(block, total - written)
                x = mix.render(n)
                if master is not None:
                    x = master.process(x)
                x64 = x.astype(np.float64)
                peak = max(peak, float(np.abs(x64).max()) if n else 0.0)
                sumsq += float(np.sum(x64 * x64))
                fh.write(np.clip(x, -1.0, 1.0))
                written += n
                if progress is not None:
                    progress(i + 1, n_blocks)
        part.replace(out_path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    wall = time.perf_counter() - t0
    rms = float(np.sqrt(sumsq / (2 * written))) if written else 0.0
    return RenderInfo(
        samples=written, seconds=written / ac.sr, peak=peak, rms=rms, blocks=n_blocks, wall_s=wall
    )


def render_to_array(
    mix: Mix,
    ac: AudioCtx,
    seconds: float,
    block_s: float = 10.0,
    *,
    master: MasterChain | None = None,
) -> Stereo:
    """In-memory render of the first ``seconds`` (capped at ``ac.duration_s``) for tests and QC
    samples, block by block like ``render_audio`` (optionally through ``master``)."""
    mix.setup(ac)
    total = min(round(seconds * ac.sr), ac.total_samples)
    block, _ = _blocks(total, block_s, ac.sr)
    parts: list[Stereo] = []
    pos = 0
    while pos < total:
        n = min(block, total - pos)
        x = mix.render(n)
        if master is not None:
            x = master.process(x)
        parts.append(x)
        pos += n
    if not parts:
        return np.zeros((0, 2), dtype=np.float32)
    return np.concatenate(parts, axis=0)
