"""Streaming primitives shared by every audio component (ARCHITECTURE §8, audio-engine skill).

Everything is a **stateful block generator consumed strictly in order**; determinism = same seed +
same call order, and the output MUST NOT depend on how the stream is cut into blocks (tests split
the same render at different block sizes and compare samples).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from loopwright.audio.ctx import AudioCtx

Mono = NDArray[np.float32]  # (n,)
Stereo = NDArray[np.float32]  # (n, 2)


def db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def gain_to_db(g: float) -> float:
    return float(20.0 * np.log10(max(g, 1e-12)))


def pan_gains(pan: float) -> tuple[float, float]:
    """Equal-power pan; pan in [-1, 1]."""
    t = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * 0.25 * np.pi
    return float(np.cos(t)), float(np.sin(t))


def widen(mono: Mono, width: float, pan: float = 0.0) -> Stereo:
    """Mono → stereo with ``width`` in [0, 1] (0 = dual mono, 1 = full decorrelated-looking width
    via a fixed short delay on one side) and an equal-power pan."""
    lg, rg = pan_gains(pan)
    out = np.empty((mono.shape[0], 2), dtype=np.float32)
    out[:, 0] = mono * np.float32(lg)
    out[:, 1] = mono * np.float32(rg)
    return out


class Source(ABC):
    """Mono block generator. ``setup`` receives the ctx once; ``render`` is called in order."""

    def setup(self, ac: AudioCtx, name: str) -> None:  # noqa: B027
        """Bind rng / sample rate. Called exactly once before the first ``render``."""

    @abstractmethod
    def render(self, n: int) -> Mono: ...


class Filter(ABC):
    """Stateful in-order block processor; works on mono (n,) or stereo (n, 2) float32."""

    def setup(self, sr: int) -> None:  # noqa: B027
        """Design coefficients for ``sr``; called once."""

    @abstractmethod
    def process(self, x: NDArray[np.float32]) -> NDArray[np.float32]: ...


class Modulator(ABC):
    """Slow control-rate signal (one value per sample, block-wise), e.g. a non-periodic LFO."""

    def setup(self, ac: AudioCtx, name: str) -> None:  # noqa: B027
        """Bind rng / sample rate."""

    @abstractmethod
    def render(self, n: int) -> Mono:
        """Linear gain multiplier per sample (1.0 = unity)."""


class Track(ABC):
    """Named stereo block generator; the unit ``Mix`` sums."""

    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def setup(self, ac: AudioCtx) -> None: ...

    @abstractmethod
    def render(self, n: int) -> Stereo: ...

    def describe(self) -> dict[str, object]:
        """Declared parameters relevant to QC (e.g. ``rate_per_min`` for event tracks)."""
        return {"name": self.name, "kind": type(self).__name__}


class Mix:
    """Top-level object returned by ``build_audio(spec, ac)`` (ARCHITECTURE §8.2)."""

    def __init__(
        self,
        target_lufs: float,
        tracks: list[Track],
        true_peak_dbtp: float = -1.5,
        lowcut_hz: float = 25.0,
        highshelf: tuple[float, float] = (10000.0, -3.0),
    ) -> None:
        if not tracks:
            raise ValueError("Mix needs at least one track")
        names = [t.name for t in tracks]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate track names: {names}")
        self.target_lufs = float(target_lufs)
        self.tracks = list(tracks)
        self.true_peak_dbtp = float(true_peak_dbtp)
        self.lowcut_hz = float(lowcut_hz)
        self.highshelf = (float(highshelf[0]), float(highshelf[1]))
        self._ac: AudioCtx | None = None

    def setup(self, ac: AudioCtx) -> None:
        self._ac = ac
        for t in self.tracks:
            t.setup(ac)

    def render(self, n: int) -> Stereo:
        """Unmastered sum of all tracks for the next ``n`` samples."""
        out = np.zeros((n, 2), dtype=np.float32)
        for t in self.tracks:
            out += t.render(n)
        return out

    def describe(self) -> list[dict[str, object]]:
        return [t.describe() for t in self.tracks]
