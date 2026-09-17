"""Mastering (ARCHITECTURE §8.4): per-block chain, loudness calibration and verification.

Chain per block: static gain → low-cut (Butterworth HP, order 2) → high shelf → gentle bus
compressor (RMS, 1.5:1 above −18 dBFS, 30 ms / 400 ms) → true-peak limiter (4× oversampled
peak estimate, 5 ms look-ahead, ceiling ``true_peak_dbtp``). Every stage carries state so the
output is byte-identical regardless of the block split (see ``_Compressor`` / ``_Limiter`` for
how the nonlinear envelopes are made exact: elementwise ``max``/``min`` of linear one-poles,
sliding minima and integer box sums instead of recursive attack/release code).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from numpy.typing import NDArray
from scipy import signal
from scipy.ndimage import maximum_filter1d

from loopwright.audio.base import Mix, Stereo, db_to_gain
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.filters import HighPass, Shelf, SosCascade, sliding_min
from loopwright.errors import LoopwrightError

F64 = NDArray[np.float64]

__all__ = [
    "MasterChain",
    "StreamingLoudness",
    "TruePeakEstimator",
    "calibrate_gain",
    "measure_loudness",
    "verify_file_loudness",
]

_OVERSAMPLE = 4
_TP_TAPS = 48  # 12 per phase
_COMP_THRESHOLD_DB = -18.0
_COMP_RATIO = 1.5
_COMP_ATTACK_S = 0.030
_COMP_RELEASE_S = 0.400
_LIM_LOOKAHEAD_S = 0.005
_LIM_HOLD_S = 0.020
_LIM_RELEASE_S = 0.100
_GAIN_Q = 1 << 24  # fixed-point resolution of the limiter's box average


def _one_pole(tau_s: float, sr: int) -> tuple[F64, F64]:
    a = float(np.exp(-1.0 / (tau_s * sr)))
    return np.array([1.0 - a]), np.array([1.0, -a])


class TruePeakEstimator:
    """Per-sample 4× oversampled absolute peak (BS.1770 style), streaming and exact.

    A 48-tap windowed-sinc interpolator evaluated as four 12-tap polyphase FIRs at the input
    rate; the estimate for input sample ``n`` is the max over the four phases and all channels
    of the taps covering ``x[n-11..n]`` (so it lags the input by ≈ ``delay`` samples).

    ``process(x, floor)``: samples whose 12-sample window max times the largest phase L1 norm is
    below ``floor`` provably cannot reach ``floor``; for those the (cheaper) window max is
    returned instead of the FIR value. The limiter passes its ceiling as ``floor`` so the FIR
    only runs near peaks; ``floor = 0`` computes it everywhere. Both paths evaluate the taps in
    the same order, so results are exact and independent of the block split.
    """

    def __init__(self) -> None:
        h = signal.firwin(_TP_TAPS, 1.0 / _OVERSAMPLE) * _OVERSAMPLE
        self._phases = [np.asarray(h[p::_OVERSAMPLE], dtype=np.float64) for p in range(_OVERSAMPLE)]
        self.taps = _TP_TAPS // _OVERSAMPLE
        self.delay = self.taps // 2
        self.l1_max = max(float(np.abs(ph).sum()) for ph in self._phases)
        self._hist: F64 | None = None  # (taps-1, channels)

    def process(self, x: NDArray[np.floating], floor: float = 0.0) -> F64:
        xs = np.asarray(x, dtype=np.float64)
        if xs.ndim == 1:
            xs = xs[:, None]
        n, channels = xs.shape
        if self._hist is None or self._hist.shape[1] != channels:
            self._hist = np.zeros((self.taps - 1, channels))
        ext = np.concatenate([self._hist, xs], axis=0)  # ext[i + taps - 1] == x[i]
        self._hist = ext[n:].copy()
        absx = np.abs(ext[:, 0])
        for ch in range(1, channels):  # column-wise max: far cheaper than max(axis=1)
            np.maximum(absx, np.abs(ext[:, ch]), out=absx)
        wmax = maximum_filter1d(absx, size=self.taps, mode="nearest", origin=self.taps // 2 - 1)
        wmax = wmax[self.taps - 1 :]  # max |x[n-11..n]| over channels
        est = wmax.copy()
        need = np.flatnonzero(wmax * self.l1_max >= floor) if floor > 0.0 else np.arange(n)
        if need.shape[0] == 0:
            return est
        dense = need.shape[0] * 3 > n
        for ch in range(channels):
            col = ext[:, ch]
            for ph in self._phases:
                if dense:
                    acc = ph[0] * col[self.taps - 1 : self.taps - 1 + n]
                    for j in range(1, self.taps):
                        acc += ph[j] * col[self.taps - 1 - j : self.taps - 1 - j + n]
                    np.maximum(est, np.abs(acc), out=est)
                else:
                    acc = ph[0] * col[need + (self.taps - 1)]
                    for j in range(1, self.taps):
                        acc += ph[j] * col[need + (self.taps - 1 - j)]
                    est[need] = np.maximum(est[need], np.abs(acc))
        return est


class _Compressor:
    """Stereo-linked RMS compressor. Detector = ``max(fast, slow)`` of two linear one-poles on
    the mean-square signal (attack ≈ fast τ, release ≈ slow τ); static curve above threshold."""

    def __init__(self, sr: int) -> None:
        self._bf, self._af = _one_pole(_COMP_ATTACK_S, sr)
        self._bs, self._as = _one_pole(_COMP_RELEASE_S, sr)
        self._zf = np.zeros(1)
        self._zs = np.zeros(1)
        self._slope = 1.0 - 1.0 / _COMP_RATIO
        self._thr_lin = 10.0 ** (_COMP_THRESHOLD_DB / 10.0)  # mean-square threshold
        self.max_reduction_db = 0.0

    def process(self, x: F64) -> F64:
        power = x[:, 0] * x[:, 0]
        power += x[:, 1] * x[:, 1]
        power *= 0.5
        fast, self._zf = signal.lfilter(self._bf, self._af, power, zi=self._zf)
        slow, self._zs = signal.lfilter(self._bs, self._as, power, zi=self._zs)
        env = np.maximum(fast, slow)
        hot = np.flatnonzero(env > self._thr_lin)
        if hot.shape[0] == 0:
            return x
        # gain = 10^(-slope·(L − T)/20) = (T/env)^(slope/2) above threshold, 1 below
        gain = np.ones_like(env)
        gain[hot] = (self._thr_lin / env[hot]) ** (self._slope / 2.0)
        self.max_reduction_db = max(self.max_reduction_db, float(-20.0 * np.log10(gain.min())))
        return np.asarray(x * gain[:, None])


class _Limiter:
    """True-peak look-ahead limiter with hold and exponential release, exact across blocks.

    ``g_req = min(1, ceiling / peak)`` per sample (peak from ``TruePeakEstimator``); ``g_min`` =
    minimum of ``g_req`` over ``[t − hold, t + lookahead]``; ``g_box`` = box average of
    ``g_min`` over the previous ``lookahead`` samples (integer cumulative sums → exact), which
    guarantees ``g_box(t) ≤ g_req(t)`` at every peak while ramping the gain down smoothly;
    ``g = min(g_box, onepole_release(g_box))``. The signal is delayed by
    ``lookahead + estimator.delay`` samples.
    """

    def __init__(self, sr: int, ceiling_dbtp: float) -> None:
        self.ceiling = db_to_gain(ceiling_dbtp)
        self.lookahead = max(1, round(_LIM_LOOKAHEAD_S * sr))
        self.hold = round(_LIM_HOLD_S * sr)
        self._est = TruePeakEstimator()
        self.latency = self.lookahead + self._est.delay
        self._x_hist = np.zeros((self.latency, 2))
        self._min_carry = np.ones(self.hold + self.lookahead)
        self._box_carry = np.full(self.lookahead - 1, _GAIN_Q, dtype=np.int64)
        self._br, self._ar = _one_pole(_LIM_RELEASE_S, sr)
        self._zr = np.array([self._ar[1] * -1.0])  # one-pole state for a steady 1.0 input
        self.max_reduction_db = 0.0

    def process(self, x: F64) -> F64:
        n = x.shape[0]
        peak = self._est.process(x, floor=self.ceiling)
        g_req = np.where(peak > self.ceiling, self.ceiling / np.maximum(peak, 1e-30), 1.0)
        g_min, self._min_carry = sliding_min(self._min_carry, g_req, self.hold, self.lookahead)
        q = np.rint(g_min * _GAIN_Q).astype(np.int64)
        arr = np.concatenate([self._box_carry, q])
        cs = np.concatenate([[0], np.cumsum(arr)])
        box = cs[self.lookahead : self.lookahead + n] - cs[:n]
        g_box = box / float(self.lookahead * _GAIN_Q)
        if self.lookahead > 1:
            self._box_carry = arr[arr.shape[0] - (self.lookahead - 1) :].copy()
        rel, self._zr = signal.lfilter(self._br, self._ar, g_box, zi=self._zr)
        g = np.minimum(g_box, rel)
        self.max_reduction_db = max(self.max_reduction_db, float(-20.0 * np.log10(g.min())))
        buf = np.concatenate([self._x_hist, x], axis=0)
        out = buf[:n] * g[:, None]
        self._x_hist = buf[n:].copy()
        return np.asarray(out)


class MasterChain:
    """Stateful per-block master bus; see the module docstring for the chain.

    ``target_lufs`` is informational (used by ``calibrate_gain`` and reports); ``gain_db`` is the
    static make-up gain applied first. ``latency_samples`` is the limiter look-ahead delay.
    """

    def __init__(
        self,
        sr: int,
        target_lufs: float,
        true_peak_dbtp: float = -1.5,
        lowcut_hz: float = 25.0,
        highshelf: tuple[float, float] = (10000.0, -3.0),
        gain_db: float = 0.0,
    ) -> None:
        self.sr = int(sr)
        self.target_lufs = float(target_lufs)
        self.true_peak_dbtp = float(true_peak_dbtp)
        self.lowcut_hz = float(lowcut_hz)
        self.highshelf = (float(highshelf[0]), float(highshelf[1]))
        self.gain_db = float(gain_db)
        self._gain = db_to_gain(self.gain_db)
        self._eq = SosCascade([HighPass(self.lowcut_hz, order=2), Shelf(*self.highshelf, "high")])
        self._eq.setup(self.sr)
        self._comp = _Compressor(self.sr)
        self._lim = _Limiter(self.sr, self.true_peak_dbtp)

    @classmethod
    def from_mix(cls, mix: Mix, sr: int, gain_db: float = 0.0) -> MasterChain:
        return cls(sr, mix.target_lufs, mix.true_peak_dbtp, mix.lowcut_hz, mix.highshelf, gain_db)

    @property
    def latency_samples(self) -> int:
        return self._lim.latency

    @property
    def max_compression_db(self) -> float:
        return self._comp.max_reduction_db

    @property
    def max_limiting_db(self) -> float:
        return self._lim.max_reduction_db

    def process(self, block: Stereo) -> Stereo:
        x = np.asarray(block, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"MasterChain expects (n, 2) stereo, got {x.shape}")
        if self._gain != 1.0:
            x = x * self._gain
        x = self._eq.process64(x)
        x = self._comp.process(x)
        x = self._lim.process(x)
        return np.asarray(x, dtype=np.float32)

    def describe(self) -> dict[str, object]:
        return {
            "target_lufs": self.target_lufs,
            "true_peak_dbtp": self.true_peak_dbtp,
            "lowcut_hz": self.lowcut_hz,
            "highshelf": list(self.highshelf),
            "gain_db": self.gain_db,
            "latency_samples": self.latency_samples,
        }


class StreamingLoudness:
    """BS.1770-4 integrated loudness over a stream, block by block, with constant memory.

    Uses pyloudnorm's K-weighting coefficients (state carried across blocks) and its gating
    (400 ms blocks, 75 % overlap, −70 LUFS absolute and −10 LU relative gates); it agrees with
    ``pyloudnorm.Meter.integrated_loudness`` on the same samples to well under 0.01 LU.
    """

    def __init__(self, sr: int) -> None:
        self.sr = int(sr)
        meter = pyln.Meter(self.sr)
        self._coefs = [
            (np.asarray(f.b, dtype=np.float64), np.asarray(f.a, dtype=np.float64))
            for f in meter._filters.values()
        ]
        self._zi: list[list[F64]] = []
        self._sub = round(0.1 * self.sr)  # 100 ms hop
        self._sums: list[float] = []
        self._rest: F64 = np.zeros(0)
        self.samples = 0

    def feed(self, block: NDArray[np.floating]) -> None:
        x = np.asarray(block, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        channels = x.shape[1]
        if len(self._zi) != channels:
            self._zi = [[np.zeros(len(a) - 1) for _, a in self._coefs] for _ in range(channels)]
        power = np.zeros(x.shape[0])
        for ch in range(channels):
            col = x[:, ch]
            for k, (b, a) in enumerate(self._coefs):
                col, self._zi[ch][k] = signal.lfilter(b, a, col, zi=self._zi[ch][k])
            power += col * col
        self.samples += x.shape[0]
        buf = np.concatenate([self._rest, power])
        full = buf.shape[0] // self._sub
        if full:
            self._sums.extend(
                (buf[: full * self._sub].reshape(full, self._sub).sum(axis=1)).tolist()
            )
        self._rest = buf[full * self._sub :].copy()

    def integrated_lufs(self) -> float:
        sub = np.asarray(self._sums)
        if sub.shape[0] < 4:
            return float("-inf")
        z = (sub[:-3] + sub[1:-2] + sub[2:-1] + sub[3:]) / (4.0 * self._sub)
        with np.errstate(divide="ignore"):
            lj = -0.691 + 10.0 * np.log10(z)
        abs_gate = lj >= -70.0
        if not abs_gate.any():
            return float("-inf")
        rel_thr = -0.691 + 10.0 * np.log10(z[abs_gate].mean()) - 10.0
        keep = (lj > rel_thr) & abs_gate
        if not keep.any():
            return float("-inf")
        return float(-0.691 + 10.0 * np.log10(z[keep].mean()))


def measure_loudness(stereo: NDArray[np.floating], sr: int) -> tuple[float, float]:
    """``(integrated_lufs, true_peak_dbtp)`` of an in-memory signal (pyloudnorm + 4× oversampled
    peak). Intended for QC samples, not multi-hour arrays."""
    x = np.asarray(stereo, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    meter = pyln.Meter(int(sr))
    lufs = float(meter.integrated_loudness(x))
    est = TruePeakEstimator()
    peak = 0.0
    step = int(sr) * 10
    for i in range(0, x.shape[0], step):
        peak = max(peak, float(est.process(x[i : i + step]).max()))
    tail = est.process(np.zeros((est.delay + 1, x.shape[1])))
    peak = max(peak, float(tail.max()))
    return lufs, float(20.0 * np.log10(max(peak, 1e-12)))


def calibrate_gain(
    mix_factory: Callable[[], Mix],
    ac: AudioCtx,
    seconds: float = 900.0,
    block_s: float = 10.0,
) -> float:
    """Static gain (dB) that brings ``seconds`` of a fresh mix, run through its master chain at
    0 dB, to the mix's ``target_lufs``. ``mix_factory`` must build a new ``Mix`` so the real
    render stream is not consumed."""
    mix = mix_factory()
    mix.setup(ac)
    master = MasterChain.from_mix(mix, ac.sr, gain_db=0.0)
    meter = StreamingLoudness(ac.sr)
    total = min(round(seconds * ac.sr), ac.total_samples)
    block = max(1, round(block_s * ac.sr))
    pos = 0
    while pos < total:
        n = min(block, total - pos)
        meter.feed(master.process(mix.render(n)))
        pos += n
    measured = meter.integrated_lufs()
    if not np.isfinite(measured):
        raise LoopwrightError("calibrate_gain: the mix is silent (no gated loudness blocks)")
    return float(mix.target_lufs - measured)


_RE_I = re.compile(r"I:\s+(-?[\d.]+)\s+LUFS")
_RE_LRA = re.compile(r"LRA:\s+(-?[\d.]+)\s+LU\b")
_RE_PEAK = re.compile(r"Peak:\s+(-?[\d.]+)\s+dBFS")


def verify_file_loudness(path: Path, ffmpeg: str = "ffmpeg") -> dict[str, float | str]:
    """Integrated loudness, LRA and true peak of a file via ``ffmpeg -af ebur128=peak=true``
    (streaming; no memory blow-up). Returns ``{"integrated_lufs", "lra_lu", "true_peak_dbtp",
    "path"}``."""
    exe = shutil.which(ffmpeg)
    if exe is None:
        raise LoopwrightError(f"{ffmpeg!r} not found on PATH")
    cmd = [
        exe,
        "-nostats",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = proc.stderr
    if proc.returncode != 0:
        raise LoopwrightError(f"ffmpeg ebur128 failed ({proc.returncode}): {out[-800:]}")
    summary = out[out.rfind("Summary:") :] if "Summary:" in out else out
    mi, ml, mp = _RE_I.search(summary), _RE_LRA.search(summary), _RE_PEAK.search(summary)
    if mi is None or mp is None:
        raise LoopwrightError(f"could not parse ebur128 summary: {summary[-600:]}")
    return {
        "integrated_lufs": float(mi.group(1)),
        "lra_lu": float(ml.group(1)) if ml else 0.0,
        "true_peak_dbtp": float(mp.group(1)),
        "path": str(path),
    }
