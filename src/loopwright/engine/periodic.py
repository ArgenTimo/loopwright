"""Periodic primitives (ARCHITECTURE §7.5). Every helper is loop-closed by construction (I2):
its value at phase 1.0 equals its value at phase 0.0, and non-integer cycle counts raise
``LoopClosureError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from loopwright.engine.ctx import FrameCtx, make_rng, stable_hash
from loopwright.errors import LoopClosureError

if TYPE_CHECKING:
    from loopwright.engine.ctx import SceneCtx

F32 = NDArray[np.float32]
TWO_PI = 2.0 * np.pi

__all__ = [
    "NoiseField",
    "Schedule",
    "check_int_cycles",
    "divisors",
    "loop_noise_field",
    "osc",
    "saw",
    "schedule",
    "scroll",
    "smooth_loop_noise",
    "step",
    "tri",
]


def check_int_cycles(k: Any, what: str = "cycles") -> Any:
    """Return ``k`` as int / int array, or raise ``LoopClosureError``."""
    if isinstance(k, bool):
        raise LoopClosureError(f"{what} must be an integer, got bool")
    if isinstance(k, (int, np.integer)):
        return int(k)
    arr = np.asarray(k)
    if arr.dtype.kind in "iu":
        return arr
    if arr.dtype.kind == "f" and np.all(np.equal(np.mod(arr, 1), 0)):
        return arr.astype(np.int64)
    raise LoopClosureError(f"{what} must be an integer number of cycles per loop, got {k!r}")


def _frac(phase: Any, k: Any, offset: float) -> Any:
    return np.mod(np.asarray(phase, dtype=np.float64) * k + offset, 1.0)


def osc(phase: Any, k: Any, offset: float = 0.0) -> Any:
    """``sin(2π(kφ + offset))`` with integer ``k`` (scalar or int array)."""
    k = check_int_cycles(k)
    out = np.sin(TWO_PI * _frac(phase, k, offset))
    return float(out) if np.ndim(out) == 0 else out.astype(np.float32)


def tri(phase: Any, k: Any, offset: float = 0.0) -> Any:
    """Triangle wave in [-1, 1]; starts at -1 at φ=0 when offset=0."""
    k = check_int_cycles(k)
    f = _frac(phase, k, offset)
    out = 1.0 - 4.0 * np.abs(f - 0.5)
    return float(out) if np.ndim(out) == 0 else out.astype(np.float32)


def saw(phase: Any, k: Any, offset: float = 0.0) -> Any:
    """Sawtooth in [0, 1)."""
    k = check_int_cycles(k)
    out = _frac(phase, k, offset)
    return float(out) if np.ndim(out) == 0 else out.astype(np.float32)


def scroll(phase: float, period_px: int, cycles: int) -> int:
    """Integer pixel offset in ``[0, period_px)`` completing ``cycles`` wraps per loop."""
    cycles = check_int_cycles(cycles)
    period_px = int(period_px)
    if period_px <= 0:
        raise ValueError("period_px must be positive")
    # round-to-nearest of an exact product keeps φ=1.0 → 0 and avoids float drift at edges
    return int(np.floor(float(phase) * cycles * period_px + 1e-9)) % period_px


def step(value: Any, quantum: int = 1) -> Any:
    """Floor to integer pixels (multiples of ``quantum``); monotonic-safe."""
    q = int(quantum)
    if q <= 0:
        raise ValueError("quantum must be positive")
    v = np.floor(np.asarray(value, dtype=np.float64) / q) * q
    return int(v) if np.ndim(v) == 0 else v.astype(np.int64)


@lru_cache(maxsize=256)
def _noise_coeffs(seed_key: str, harmonics: int, rolloff: float) -> tuple[F32, F32]:
    rng = make_rng(0, f"smooth_loop_noise:{seed_key}")
    hs = np.arange(1, harmonics + 1, dtype=np.float32)
    amps = rng.uniform(0.5, 1.0, harmonics).astype(np.float32) / hs**rolloff
    phases = rng.uniform(0.0, 1.0, harmonics).astype(np.float32)
    # normalize so the max absolute value over a fine grid is 1
    grid = np.linspace(0, 1, 2048, endpoint=False, dtype=np.float32)
    v = (amps[None, :] * np.sin(TWO_PI * (grid[:, None] * hs[None, :] + phases[None, :]))).sum(1)
    peak = float(np.max(np.abs(v))) or 1.0
    return (amps / peak).astype(np.float32), phases


def smooth_loop_noise(phase: Any, seed_key: str, harmonics: int = 6, rolloff: float = 1.5) -> Any:
    """Sum of integer harmonics with amplitudes/phases drawn from ``rng(seed_key)``; in [-1, 1].

    Coefficients depend only on ``seed_key`` (include the scene seed in the key if you want
    per-seed variation). Periodic in φ by construction.
    """
    if harmonics < 1:
        raise ValueError("harmonics must be ≥ 1")
    amps, phases = _noise_coeffs(str(seed_key), int(harmonics), float(rolloff))
    hs = np.arange(1, harmonics + 1, dtype=np.float64)
    p = np.asarray(phase, dtype=np.float64)
    v = (amps * np.sin(TWO_PI * np.mod(p[..., None] * hs + phases, 1.0))).sum(-1)
    return float(v) if np.ndim(v) == 0 else v.astype(np.float32)


@dataclass(frozen=True)
class NoiseField:
    """Spatio-temporal noise volume (T, h, w), periodic in every axis, values in [0, 1]."""

    volume: F32
    grid: tuple[int, int]
    t_slices: int

    def sample(self, fc: FrameCtx, scale: float = 1.0, offset_px: tuple[int, int] = (0, 0)) -> F32:
        """(H, W) float32 in [0, 1]: linear wrap-interpolation in time, bilinear (wrapped) in space.

        ``scale`` = frame widths per grid tile (1.0 → the grid spans the whole frame once).
        ``offset_px`` = (dx, dy) integer pixel offset applied before sampling (wraps).
        """
        t_pos = (fc.phase % 1.0) * self.t_slices
        t0 = int(np.floor(t_pos)) % self.t_slices
        t1 = (t0 + 1) % self.t_slices
        ft = np.float32(t_pos - np.floor(t_pos))
        slice_ = self.volume[t0] * (1 - ft) + self.volume[t1] * ft
        gh, gw = self.grid
        dx, dy = int(offset_px[0]), int(offset_px[1])
        xs = (np.arange(fc.w, dtype=np.float32) + dx) * (gw / (fc.w * scale))
        ys = (np.arange(fc.h, dtype=np.float32) + dy) * (gh / (fc.w * scale))
        return _bilinear_wrap(slice_, xs, ys)


def _bilinear_wrap(img: F32, xs: F32, ys: F32) -> F32:
    gh, gw = img.shape
    xs = np.mod(xs, gw)
    ys = np.mod(ys, gh)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = (xs - x0).astype(np.float32)
    fy = (ys - y0).astype(np.float32)
    x1 = (x0 + 1) % gw
    y1 = (y0 + 1) % gh
    top = (
        img[y0[:, None], x0[None, :]] * (1 - fx)[None, :]
        + img[y0[:, None], x1[None, :]] * fx[None, :]
    )
    bot = (
        img[y1[:, None], x0[None, :]] * (1 - fx)[None, :]
        + img[y1[:, None], x1[None, :]] * fx[None, :]
    )
    out: F32 = (top * (1 - fy)[:, None] + bot * fy[:, None]).astype(np.float32)
    return out


def loop_noise_field(
    sc: SceneCtx,
    key: str,
    grid: tuple[int, int] = (68, 120),
    t_slices: int = 48,
    octaves: int = 3,
    persistence: float = 0.5,
) -> NoiseField:
    """FFT spectral synthesis of a (T, h, w) volume with wrap-around in all axes (I2 + I3)."""
    gh, gw = int(grid[0]), int(grid[1])
    T = int(t_slices)
    if min(gh, gw, T) < 4:
        raise ValueError("grid and t_slices must be ≥ 4")
    rng = sc.rng(f"noise_field:{key}")
    ft = np.fft.fftfreq(T)[:, None, None]
    fy = np.fft.fftfreq(gh)[None, :, None]
    fx = np.fft.fftfreq(gw)[None, None, :]
    freq = np.sqrt(ft**2 + fy**2 + fx**2)
    amp = np.zeros((T, gh, gw), dtype=np.float64)
    base = 1.0 / max(gh, gw)  # lowest usable spatial frequency
    for o in range(max(1, int(octaves))):
        lo, hi = base * (2**o), base * (2 ** (o + 1))
        band = (freq >= lo) & (freq < hi * 1.0000001)
        amp[band] += persistence**o
    amp[0, 0, 0] = 0.0
    phase = rng.uniform(0, TWO_PI, size=(T, gh, gw))
    spec = amp * np.exp(1j * phase) / np.maximum(freq, base) ** 1.0
    vol = np.fft.ifftn(spec).real
    vol -= vol.min()
    rngv = vol.max()
    if rngv > 0:
        vol /= rngv
    return NoiseField(vol.astype(np.float32), (gh, gw), T)


@dataclass(frozen=True)
class Schedule:
    """Deterministic event windows inside one loop, in phase units."""

    starts: tuple[float, ...]  # start phases in [0, 1)
    duration: float  # window length in phase units
    duration_frames: int
    n: int

    def active(self, fc: FrameCtx) -> list[tuple[int, float]]:
        """``[(event_idx, local_t)]`` for windows containing ``fc``; local_t in [0, 1).

        Decided in integer frames (never float phase) so a window of ``d`` frames is active for
        exactly ``d`` frames and adjacent windows never overlap.
        """
        frame = round((fc.phase % 1.0) * self.n) % self.n
        out: list[tuple[int, float]] = []
        for i, s in enumerate(self.starts):
            start = round(s * self.n)
            k = (frame - start) % self.n
            if k < self.duration_frames:
                out.append((i, k / self.duration_frames))
        return out

    def window_frames(self, i: int) -> tuple[int, int]:
        start = round(self.starts[i] * self.n)
        return start, self.duration_frames


def schedule(
    sc: SceneCtx, key: str, count: int, duration_frames: int, min_gap_frames: int
) -> Schedule:
    """Place ``count`` non-overlapping windows with ≥ ``min_gap_frames`` between them (wrap-aware)."""
    n = sc.n
    count = int(count)
    d, g = int(duration_frames), int(min_gap_frames)
    if count <= 0:
        return Schedule((), d / n, d, n)
    if d <= 0 or d > n:
        raise ValueError("duration_frames must be in 1..N")
    slack = n - count * (d + g)
    if slack < 0:
        raise ValueError(f"cannot fit {count} windows of {d} frames with gap {g} into N={n} frames")
    rng = sc.rng(f"schedule:{key}")
    # distribute the slack randomly between windows, keep a random rotation for the first start
    cuts = np.sort(rng.integers(0, slack + 1, size=count))
    extra = np.diff(np.concatenate([[0], cuts]))
    rot = int(rng.integers(0, n))
    starts: list[float] = []
    pos = rot
    for i in range(count):
        pos += int(extra[i])
        starts.append((pos % n) / n)
        pos += d + g
    return Schedule(tuple(starts), d / n, d, n)


def divisors(n: int) -> list[int]:
    n = int(n)
    small = [i for i in range(1, int(np.sqrt(n)) + 1) if n % i == 0]
    large = [n // i for i in reversed(small) if n // i not in small]
    return small + large


def stable_key(*parts: Any) -> int:
    """Convenience for callers that want an int from a string key (never ``hash()``)."""
    return stable_hash("|".join(str(p) for p in parts))
