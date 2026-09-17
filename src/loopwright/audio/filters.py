"""Filters and modulators (ARCHITECTURE §8.2).

Every class here is a stateful block processor: the output never depends on how the stream is
cut into blocks. IIR filters keep scipy ``zi``; the wandering LFO counts integer samples inside
the current cycle and redraws its period only at a cycle end; the reverb keeps its delay-line
history between calls.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import signal
from scipy.ndimage import minimum_filter1d

from loopwright.audio.base import Filter, Modulator, Mono
from loopwright.audio.ctx import AudioCtx

F64 = NDArray[np.float64]

__all__ = [
    "BandPass",
    "HighPass",
    "LowPass",
    "Reverb",
    "Shelf",
    "SlowLFO",
    "SosCascade",
    "WanderSine",
    "sliding_min",
]


# --------------------------------------------------------------------------- SOS IIR filters


class _SosFilter(Filter):
    """Base for IIR filters expressed as second-order sections with per-channel state."""

    def __init__(self) -> None:
        self._sos: F64 | None = None
        self._zi: F64 | None = None
        self._channels: int = 0

    def _design(self, sr: int) -> F64:  # pragma: no cover - abstract
        raise NotImplementedError

    def setup(self, sr: int) -> None:
        self._sos = np.asarray(self._design(sr), dtype=np.float64)
        self._zi = None

    def process(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.asarray(self.process64(np.asarray(x, dtype=np.float64)), dtype=np.float32)

    def process64(self, xs: F64) -> F64:
        """Same as ``process`` but stays in float64 (used inside the master chain)."""
        if self._sos is None:
            raise RuntimeError(f"{type(self).__name__}.setup(sr) must be called before process")
        stereo = xs.ndim == 2
        channels = xs.shape[1] if stereo else 1
        if self._zi is None or self._channels != channels:
            self._channels = channels
            shape = (self._sos.shape[0], channels, 2) if stereo else (self._sos.shape[0], 2)
            self._zi = np.zeros(shape, dtype=np.float64)
        y, self._zi = signal.sosfilt(self._sos, xs, axis=0, zi=self._zi)
        return np.asarray(y, dtype=np.float64)


class LowPass(_SosFilter):
    """Butterworth low-pass at ``hz`` (``order`` poles)."""

    def __init__(self, hz: float, order: int = 2) -> None:
        super().__init__()
        self.hz = float(hz)
        self.order = int(order)

    def _design(self, sr: int) -> F64:
        return np.asarray(signal.butter(self.order, self.hz, btype="low", fs=sr, output="sos"))


class HighPass(_SosFilter):
    """Butterworth high-pass at ``hz`` (``order`` poles)."""

    def __init__(self, hz: float, order: int = 2) -> None:
        super().__init__()
        self.hz = float(hz)
        self.order = int(order)

    def _design(self, sr: int) -> F64:
        return np.asarray(signal.butter(self.order, self.hz, btype="high", fs=sr, output="sos"))


class BandPass(_SosFilter):
    """Butterworth band-pass between ``lo`` and ``hi`` Hz (``order`` poles per edge)."""

    def __init__(self, lo: float, hi: float, order: int = 2) -> None:
        super().__init__()
        if not 0.0 < lo < hi:
            raise ValueError(f"BandPass needs 0 < lo < hi, got {lo}, {hi}")
        self.lo = float(lo)
        self.hi = float(hi)
        self.order = int(order)

    def _design(self, sr: int) -> F64:
        return np.asarray(
            signal.butter(self.order, [self.lo, self.hi], btype="band", fs=sr, output="sos")
        )


class Shelf(_SosFilter):
    """RBJ cookbook shelving biquad: ``kind="low"`` boosts/cuts below ``hz``, ``"high"`` above."""

    def __init__(self, hz: float, gain_db: float, kind: Literal["low", "high"]) -> None:
        super().__init__()
        if kind not in ("low", "high"):
            raise ValueError(f"Shelf kind must be 'low' or 'high', got {kind!r}")
        self.hz = float(hz)
        self.gain_db = float(gain_db)
        self.kind: Literal["low", "high"] = kind

    def _design(self, sr: int) -> F64:
        a = 10.0 ** (self.gain_db / 40.0)
        w0 = 2.0 * np.pi * self.hz / sr
        cw, sw = np.cos(w0), np.sin(w0)
        alpha = sw / 2.0 * np.sqrt(2.0)  # shelf slope S = 1
        sqa = 2.0 * np.sqrt(a) * alpha
        if self.kind == "low":
            b0 = a * ((a + 1) - (a - 1) * cw + sqa)
            b1 = 2 * a * ((a - 1) - (a + 1) * cw)
            b2 = a * ((a + 1) - (a - 1) * cw - sqa)
            a0 = (a + 1) + (a - 1) * cw + sqa
            a1 = -2 * ((a - 1) + (a + 1) * cw)
            a2 = (a + 1) + (a - 1) * cw - sqa
        else:
            b0 = a * ((a + 1) + (a - 1) * cw + sqa)
            b1 = -2 * a * ((a - 1) + (a + 1) * cw)
            b2 = a * ((a + 1) + (a - 1) * cw - sqa)
            a0 = (a + 1) - (a - 1) * cw + sqa
            a1 = 2 * ((a - 1) - (a + 1) * cw)
            a2 = (a + 1) - (a - 1) * cw - sqa
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class SosCascade(_SosFilter):
    """Several ``_SosFilter`` designs stacked into one ``sosfilt`` call (same output as running
    them in sequence, fewer passes over the block)."""

    def __init__(self, stages: list[_SosFilter]) -> None:
        super().__init__()
        if not stages:
            raise ValueError("SosCascade needs at least one stage")
        self.stages = list(stages)

    def _design(self, sr: int) -> F64:
        return np.vstack([st._design(sr) for st in self.stages])


# --------------------------------------------------------------------------- wandering sine


_CTRL_GRID = 32  # control-rate grid (samples) for wandering LFOs: 0.67 ms at 48 kHz
_CTRL_RAMP = np.arange(_CTRL_GRID, dtype=np.float64) / _CTRL_GRID


class WanderSine:
    """Slow unit sine whose period is redrawn from ``rng`` at every cycle end (non-periodic).

    The sine ``sin(2π·i/P)`` (``i`` = integer sample index inside the current cycle, ``P`` =
    cycle length in samples) is evaluated on a 32-sample grid, optionally mapped through ``fn``
    (e.g. dB → linear gain) at grid resolution, and linearly interpolated per sample. Every
    value is an exact function of absolute time, so the output is block-size invariant; one
    uniform draw per cycle, in time order.
    """

    def __init__(self, period_s: tuple[float, float]) -> None:
        lo, hi = float(period_s[0]), float(period_s[1])
        if not 0.0 < lo <= hi:
            raise ValueError(f"period_s must satisfy 0 < lo <= hi, got {period_s}")
        self.period_s = (lo, hi)
        self._rng: np.random.Generator | None = None
        self._sr = 0
        self._i = 0
        self._p = 0

    def setup(self, rng: np.random.Generator, sr: int) -> None:
        self._rng = rng
        self._sr = int(sr)
        self._i = 0
        self._p = self._draw_period()

    def _draw_period(self) -> int:
        assert self._rng is not None
        lo, hi = self.period_s
        return max(2, round(float(self._rng.uniform(lo, hi)) * self._sr))

    def render(self, n: int, fn: Callable[[F64], F64] | None = None) -> F64:
        if self._rng is None:
            raise RuntimeError("WanderSine.setup() must be called before render")
        out = np.empty(n, dtype=np.float64)
        k_grid = _CTRL_GRID
        pos = 0
        while pos < n:
            k = min(n - pos, self._p - self._i)
            i0 = self._i
            g0 = i0 // k_grid
            g1 = (i0 + k - 1) // k_grid
            grid = np.arange(g0, g1 + 2, dtype=np.float64) * k_grid
            v = np.sin(grid * (2.0 * np.pi / self._p))
            if fn is not None:
                v = fn(v)
            off = i0 - g0 * k_grid
            base = np.repeat(v[:-1], k_grid)[off : off + k]
            slope = np.repeat(np.diff(v), k_grid)[off : off + k]
            ramp = np.tile(_CTRL_RAMP, v.shape[0] - 1)[off : off + k]
            out[pos : pos + k] = base + slope * ramp
            pos += k
            self._i += k
            if self._i >= self._p:
                self._i = 0
                self._p = self._draw_period()
        return out


class SlowLFO(Modulator):
    """Gain modulator: sine-shaped ±``depth_db`` around 0 dB, period redrawn every cycle."""

    def __init__(self, period_s: tuple[float, float], depth_db: float) -> None:
        self.period_s = (float(period_s[0]), float(period_s[1]))
        self.depth_db = float(depth_db)
        self._core = WanderSine(self.period_s)

    def setup(self, ac: AudioCtx, name: str) -> None:
        self._core.setup(ac.rng(name), ac.sr)

    def render(self, n: int) -> Mono:
        depth = self.depth_db / 20.0
        return np.asarray(self._core.render(n, lambda s: 10.0 ** (s * depth)), dtype=np.float32)


# --------------------------------------------------------------------------- helpers


def sliding_min(carry: F64, new: F64, behind: int, ahead: int) -> tuple[F64, F64]:
    """Minimum of ``x`` over the window ``[t-behind, t+ahead]`` for every ``t`` whose window is
    complete given ``carry`` (the previous ``behind+ahead`` values) and ``new``.

    Returns ``(mins, new_carry)`` with ``len(mins) == len(new)``; exact (a min is exact), so the
    result is independent of how the stream is blocked.
    """
    w = behind + ahead + 1
    arr = np.concatenate([carry, new])
    if arr.shape[0] < w:  # pragma: no cover - callers keep carry == behind + ahead
        raise ValueError("carry too short for the window")
    mf = minimum_filter1d(arr, size=w, mode="nearest")
    n = new.shape[0]
    start = w // 2
    return np.asarray(mf[start : start + n]), arr[arr.shape[0] - (behind + ahead) :].copy()


# --------------------------------------------------------------------------- reverb

_COMB_44K = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)
_ALLPASS_44K = (556, 441, 341, 225)
_STEREO_SPREAD_44K = 23
_FIXED_GAIN = 0.015
_SCALE_WET = 3.0


class Reverb(Filter):
    """Freeverb (Schroeder/Moorer): 8 damped combs in parallel into 4 series allpasses per
    channel, tunings scaled from 44.1 kHz, right channel spread by 23 samples.

    ``mix`` is the linear wet fraction (``out = (1-mix)·dry + mix·wet``), ``size`` maps to comb
    feedback ``0.7 + 0.28·size``, ``damp`` to the one-pole low-pass in each comb loop
    (``0.4·damp``). Mono input renders one comb set; stereo feeds ``(L+R)/2`` into both sets.

    Implementation: each comb ``b[n] = x[n] + f·fs[n]``, ``y[n] = b[n-D]``,
    ``fs[n] = d2·y[n] + d1·fs[n-1]`` is evaluated in chunks of ``min(D)`` samples with all
    combs batched in one ``lfilter`` call per chunk; each allpass ``b[n] = x[n] + g·b[n-D]``,
    ``y[n] = b[n-D] - x[n]`` is a first-order recursion across rows of length ``D`` and runs as
    one ``lfilter`` along the row axis. Every per-sample operation is identical regardless of
    the block split, so the output is block-size invariant.
    """

    def __init__(self, mix: float = 0.2, size: float = 0.5, damp: float = 0.4) -> None:
        if not 0.0 <= mix <= 1.0:
            raise ValueError("Reverb mix must be in [0, 1]")
        self.mix = float(mix)
        self.size = float(np.clip(size, 0.0, 1.0))
        self.damp = float(np.clip(damp, 0.0, 1.0))
        self._sr = 0
        self._feedback = 0.7 + 0.28 * self.size
        self._d1 = 0.4 * self.damp
        self._d2 = 1.0 - self._d1
        self._comb_d: NDArray[np.int64] | None = None  # (channels*8,)
        self._ap_d: list[int] = []
        self._channels = 0
        self._comb_hist: F64 | None = None  # (n_combs, Dmax) last values of b
        self._comb_zi: F64 | None = None  # (n_combs, 1) damping state
        self._ap_hist: list[F64] = []  # per (allpass, channel): last D values of b
        self._chunk = 0

    def setup(self, sr: int) -> None:
        self._sr = int(sr)
        self._channels = 0

    def _init_state(self, channels: int) -> None:
        scale = self._sr / 44100.0
        combs = [round(d * scale) for d in _COMB_44K]
        aps = [round(d * scale) for d in _ALLPASS_44K]
        spread = round(_STEREO_SPREAD_44K * scale)
        ds: list[int] = []
        for ch in range(channels):
            ds.extend(d + ch * spread for d in combs)
        self._comb_d = np.asarray(ds, dtype=np.int64)
        self._ap_d = aps
        self._channels = channels
        dmax = int(self._comb_d.max())
        self._comb_hist = np.zeros((len(ds), dmax), dtype=np.float64)
        self._comb_zi = np.zeros((len(ds), 1), dtype=np.float64)
        self._ap_hist = [
            np.zeros(d + ch * spread, dtype=np.float64) for ch in range(channels) for d in aps
        ]
        self._chunk = min(combs)
        # (channels, 4) delays including spread
        self._ap_d = [d + ch * spread for ch in range(channels) for d in aps]

    def process(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        if self._sr == 0:
            raise RuntimeError("Reverb.setup(sr) must be called before process")
        xs = np.asarray(x, dtype=np.float64)
        stereo = xs.ndim == 2
        channels = xs.shape[1] if stereo else 1
        if self._channels != channels:
            self._init_state(channels)
        mono_in = xs.mean(axis=1) if stereo else xs
        wet = self._combs(mono_in * _FIXED_GAIN)  # (channels, n)
        for ch in range(channels):
            for k in range(4):
                wet[ch] = self._allpass(wet[ch], ch * 4 + k)
        wet *= _SCALE_WET
        if stereo:
            out = xs * (1.0 - self.mix) + wet.T * self.mix
        else:
            out = xs * (1.0 - self.mix) + wet[0] * self.mix
        return np.asarray(out, dtype=np.float32)

    def _combs(self, x: F64) -> F64:
        assert self._comb_d is not None and self._comb_hist is not None
        assert self._comb_zi is not None
        n = x.shape[0]
        ncomb = self._comb_d.shape[0]
        dmax = self._comb_hist.shape[1]
        y_all = np.empty((ncomb, n), dtype=np.float64)
        rows = np.arange(ncomb)[:, None]
        base = (dmax - self._comb_d)[:, None]
        b_coef = np.array([self._d2])
        a_coef = np.array([1.0, -self._d1])
        pos = 0
        while pos < n:
            k = min(self._chunk, n - pos)
            idx = base + np.arange(k)[None, :]
            y = self._comb_hist[rows, idx]  # y[n] = b[n-D]
            fs, self._comb_zi = signal.lfilter(b_coef, a_coef, y, axis=1, zi=self._comb_zi)
            b_new = x[pos : pos + k][None, :] + self._feedback * fs
            self._comb_hist = np.concatenate([self._comb_hist[:, k:], b_new], axis=1)
            y_all[:, pos : pos + k] = y
            pos += k
        out = y_all.reshape(self._channels, 8, n).sum(axis=1)
        return np.asarray(out)

    def _allpass(self, x: F64, which: int) -> F64:
        d = self._ap_d[which]
        hist = self._ap_hist[which]  # last d values of b, time order
        n = x.shape[0]
        g = 0.5
        full = n // d
        y = np.empty(n, dtype=np.float64)
        if full:
            xr = x[: full * d].reshape(full, d)
            zi = (g * hist)[None, :]
            br, _ = signal.lfilter([1.0], [1.0, -g], xr, axis=0, zi=zi)
            delayed = np.concatenate([hist[None, :], br[:-1]], axis=0)
            y[: full * d] = (delayed - xr).reshape(-1)
            hist = br[-1]
        r = n - full * d
        if r:
            xr1 = x[full * d :]
            delayed1 = hist[:r]
            b1 = xr1 + g * delayed1
            y[full * d :] = delayed1 - xr1
            hist = np.concatenate([hist[r:], b1])
        self._ap_hist[which] = np.asarray(hist, dtype=np.float64)
        return y
