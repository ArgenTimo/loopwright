"""Built-in procedural audio assets (ARCHITECTURE §8.3).

Every asset here is synthesised on first use from ``make_rng(0, "proc:<name>")`` — a fixed seed,
because assets are a *library*, not per-job material — and cached per process. Nothing is ever
written to ``assets/``. The library always exposes these rows with license ``CC0`` and source
``procedural`` so a job can be built before any Freesound asset was fetched.

All synthesis runs at :data:`PROC_SR` (48 kHz); other rates are derived with
``scipy.signal.resample_poly``. Each asset is loudness-normalised with the RMS proxy
:data:`TARGET_RMS_DBFS` (≈ −23 dBFS) like fetched recordings.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from loopwright.engine.ctx import make_rng

Mono = NDArray[np.float32]
F64 = NDArray[np.float64]

PROC_SR = 48_000
TARGET_RMS_DBFS = -23.0
PEAK_CEILING = 0.98

Synth = Callable[[np.random.Generator, int], F64]


@dataclass(frozen=True)
class ProcSpec:
    """Static description of a built-in asset (its manifest row minus the sample data)."""

    name: str
    tags: tuple[str, ...]
    duration_s: float
    kind: str  # "oneshot" | "texture"
    synth: Synth

    @property
    def asset_id(self) -> str:
        return f"proc:{self.name}"


# --------------------------------------------------------------------------- small DSP helpers
def _t(n: int, sr: int) -> F64:
    return np.arange(n, dtype=np.float64) / sr


def _decay(n: int, sr: int, tau_s: float, start: int = 0) -> F64:
    env = np.zeros(n, dtype=np.float64)
    m = n - start
    if m > 0:
        env[start:] = np.exp(-_t(m, sr) / tau_s)
    return env


def _sos(kind: str, hz: float | tuple[float, float], sr: int, order: int = 2) -> F64:
    wn: Any = hz
    sos: Any = signal.butter(order, wn, btype=kind, fs=sr, output="sos")  # type: ignore[call-overload]
    return np.asarray(sos, dtype=np.float64)


def _filt(sos: F64, x: F64) -> F64:
    return np.asarray(signal.sosfilt(sos, x), dtype=np.float64)


def _resonator(x: F64, hz: float, q: float, sr: int) -> F64:
    """2-pole resonant band-pass (RBJ peaking-free BPF, constant skirt gain)."""
    w0 = 2.0 * math.pi * hz / sr
    alpha = math.sin(w0) / (2.0 * q)
    b = np.array([alpha, 0.0, -alpha])
    a = np.array([1.0 + alpha, -2.0 * math.cos(w0), 1.0 - alpha])
    return np.asarray(signal.lfilter(b / a[0], a / a[0], x), dtype=np.float64)


def _sine(hz: float | F64, n: int, sr: int, phase: float = 0.0) -> F64:
    if isinstance(hz, np.ndarray):
        ph = np.cumsum(2.0 * math.pi * hz / sr) + phase
        return np.sin(ph)
    return np.sin(2.0 * math.pi * hz * _t(n, sr) + phase)


def _smooth_random(
    rng: np.random.Generator, n: int, sr: int, knot_s: float, lo: float, hi: float
) -> F64:
    """Piece-wise cubic-ish (cosine) interpolation between random knots every ``knot_s``."""
    knots = int(n / (knot_s * sr)) + 2
    vals = rng.uniform(lo, hi, size=knots)
    xs = np.arange(knots) * knot_s * sr
    t = np.arange(n, dtype=np.float64)
    idx = np.clip(np.searchsorted(xs, t, side="right") - 1, 0, knots - 2)
    u = (t - xs[idx]) / (knot_s * sr)
    w = 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0.0, 1.0))
    return np.asarray(vals[idx] * (1.0 - w) + vals[idx + 1] * w, dtype=np.float64)


def _sparse_impulses(
    rng: np.random.Generator, n: int, sr: int, rate_hz: float | F64, amp_lo: float, amp_hi: float
) -> F64:
    """Poisson impulse train with log-uniform amplitudes and a (possibly time-varying) rate."""
    rate = np.broadcast_to(np.asarray(rate_hz, dtype=np.float64), (n,))
    hits = rng.random(n) < rate / sr
    out = np.zeros(n, dtype=np.float64)
    k = int(hits.sum())
    if k:
        out[hits] = np.exp(rng.uniform(math.log(amp_lo), math.log(amp_hi), size=k)) * rng.choice(
            [-1.0, 1.0], size=k
        )
    return out


def _fade_edges(x: F64, sr: int, ms: float = 3.0) -> F64:
    m = min(int(sr * ms / 1000.0), x.shape[0] // 2)
    if m > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, m))
        x[:m] *= ramp
        x[-m:] *= ramp[::-1]
    return x


# ------------------------------------------------------------------------------- synthesisers
def _click_soft(rng: np.random.Generator, sr: int) -> F64:
    n = int(0.06 * sr)
    x = np.zeros(n)
    burst = int(0.002 * sr)
    x[:burst] = rng.standard_normal(burst) * 0.5
    x[0] = 1.0
    y = _resonator(x, 2400.0, 4.0, sr) * _decay(n, sr, 0.008)
    return y + 0.15 * _resonator(x, 700.0, 3.0, sr) * _decay(n, sr, 0.012)


def _click_relay(rng: np.random.Generator, sr: int) -> F64:
    n = int(0.18 * sr)
    y = np.zeros(n)
    for start_s, gain, hz in ((0.0, 1.0, 3100.0), (0.09, 0.7, 3600.0)):
        s = int(start_s * sr)
        x = np.zeros(n)
        burst = int(0.003 * sr)
        x[s : s + burst] = rng.standard_normal(burst)
        x[s] = 2.0
        y += gain * _filt(_sos("bandpass", (1500.0, 5000.0), sr), x) * _decay(n, sr, 0.006, s)
        y += gain * 0.6 * _sine(hz / 17.0, n, sr) * _decay(n, sr, 0.02, s)  # low "thunk"
    return y


def _drip(rng: np.random.Generator, sr: int) -> F64:
    n = int(0.35 * sr)
    t = _t(n, sr)
    hz = 1400.0 * np.exp(-t / 0.12) + 700.0 * (1.0 - np.exp(-t / 0.12))
    y = _sine(hz, n, sr) * _decay(n, sr, 0.06)
    y += 0.25 * _sine(2.0 * hz, n, sr) * _decay(n, sr, 0.03)
    click = np.zeros(n)
    click[: int(0.001 * sr)] = rng.standard_normal(int(0.001 * sr)) * 0.3
    return y + _resonator(click, 3000.0, 2.0, sr)


def _bubble(rng: np.random.Generator, sr: int) -> F64:
    n = int(0.3 * sr)
    t = _t(n, sr)
    f0 = rng.uniform(380.0, 460.0)
    hz = f0 + (900.0 - f0) * (1.0 - np.exp(-t / 0.09))
    env = np.sin(np.pi * np.clip(t / 0.22, 0.0, 1.0)) ** 0.7 * _decay(n, sr, 0.12)
    return _sine(hz, n, sr) * env


def _creak(rng: np.random.Generator, sr: int) -> F64:
    n = int(1.4 * sr)
    y = np.zeros(n)
    t_hit = 0.05 * sr
    rate_env = _smooth_random(rng, n, sr, 0.25, 25.0, 90.0)
    freq_env = _smooth_random(rng, n, sr, 0.35, 260.0, 720.0)
    pulses = np.zeros(n)
    while t_hit < n - 1:
        i = int(t_hit)
        pulses[i] = rng.uniform(0.6, 1.0)
        t_hit += sr / rate_env[i] * rng.uniform(0.85, 1.15)
    # stick-slip: each pulse rings a resonance whose centre glides slowly
    for hz in (1.0, 2.1, 3.3):
        y += _resonator(pulses, float(np.mean(freq_env)) * hz, 12.0 / hz, sr) / hz
    env = np.sin(np.pi * np.clip(_t(n, sr) / 1.4, 0.0, 1.0)) ** 0.8
    y = y * env * (0.7 + 0.3 * _smooth_random(rng, n, sr, 0.15, 0.0, 1.0))
    return _filt(_sos("bandpass", (180.0, 3200.0), sr), y)


def _hum_60hz(rng: np.random.Generator, sr: int) -> F64:
    n = int(12.0 * sr)
    y = np.zeros(n)
    for k, db in ((1, 0.0), (2, -8.0), (3, -14.0), (4, -20.0), (5, -24.0)):
        wobble = 1.0 + 0.15 * _sine(rng.uniform(0.08, 0.3), n, sr, rng.uniform(0.0, 2 * math.pi))
        y += 10 ** (db / 20) * _sine(60.0 * k, n, sr, rng.uniform(0.0, 2 * math.pi)) * wobble
    brown = np.cumsum(rng.standard_normal(n))
    brown -= np.linspace(brown[0], brown[-1], n)
    brown = _filt(_sos("lowpass", 300.0, sr), brown)
    brown /= max(float(np.sqrt(np.mean(brown**2))), 1e-9)
    return _fade_edges(y + 0.05 * brown, sr, 20.0)


def _wind_gust(rng: np.random.Generator, sr: int) -> F64:
    n = int(20.0 * sr)
    white = rng.standard_normal(n)
    low = _filt(_sos("bandpass", (60.0, 400.0), sr), white)
    mid = _filt(_sos("bandpass", (400.0, 1600.0), sr), white)
    gust = _smooth_random(rng, n, sr, 2.2, 0.15, 1.0) ** 1.5
    flutter = _smooth_random(rng, n, sr, 0.4, 0.6, 1.0)
    y = low * (0.6 + 0.4 * gust) + mid * gust * flutter * 0.5
    return _fade_edges(y, sr, 30.0)


def _water_lap(rng: np.random.Generator, sr: int) -> F64:
    n = int(20.0 * sr)
    white = rng.standard_normal(n)
    bed = _filt(_sos("lowpass", 900.0, sr), white) * 0.08
    laps = np.zeros(n)
    t = 0.3 * sr
    while t < n - sr:
        i = int(t)
        dur = int(rng.uniform(0.5, 1.1) * sr)
        seg = np.arange(min(dur, n - i)) / sr
        env = (1.0 - np.exp(-seg / 0.05)) * np.exp(-seg / rng.uniform(0.25, 0.45))
        laps[i : i + seg.shape[0]] += env * rng.uniform(0.6, 1.0)
        t += rng.uniform(1.5, 4.0) * sr
    wash = _filt(_sos("bandpass", (300.0, 2600.0), sr), white) * laps
    bubbles = np.zeros(n)
    hits = _sparse_impulses(rng, n, sr, 3.0 * np.clip(laps, 0.0, 1.0), 0.2, 1.0)
    for hz, q in ((520.0, 9.0), (830.0, 9.0), (1200.0, 8.0)):
        bubbles += _resonator(hits, hz, q, sr)
    y = bed + wash + 0.2 * bubbles
    y = np.tanh(y / (2.5 * max(float(np.std(y)), 1e-9)))  # soft saturation tames the crest
    return _fade_edges(y, sr, 30.0)


def _rain_wash(rng: np.random.Generator, sr: int) -> F64:
    n = int(20.0 * sr)
    white = rng.standard_normal(n)
    wash = _filt(_sos("bandpass", (900.0, 9000.0), sr), white)
    density = _smooth_random(rng, n, sr, 3.0, 150.0, 400.0)
    drops = _sparse_impulses(rng, n, sr, density, 0.15, 1.0)
    kernel = _sine(rng.uniform(2500.0, 5000.0), int(0.004 * sr), sr) * _decay(
        int(0.004 * sr), sr, 0.001
    )
    blips = np.asarray(signal.fftconvolve(drops, kernel)[:n], dtype=np.float64)
    return _fade_edges(0.35 * wash * (0.7 + 0.3 * density / 400.0) + blips, sr, 30.0)


def _crackle(rng: np.random.Generator, sr: int) -> F64:
    n = int(15.0 * sr)
    density = _smooth_random(rng, n, sr, 1.5, 40.0, 160.0)
    clicks = _sparse_impulses(rng, n, sr, density, 0.15, 1.0)
    kernel = _sine(rng.uniform(1800.0, 2600.0), int(0.003 * sr), sr) * _decay(
        int(0.003 * sr), sr, 0.0008
    )
    y = np.asarray(signal.fftconvolve(clicks, kernel)[:n], dtype=np.float64)
    y = _filt(_sos("bandpass", (500.0, 7000.0), sr), y)
    pops = _sparse_impulses(rng, n, sr, 0.6, 0.4, 0.8)
    y += 0.6 * _resonator(pops, 220.0, 6.0, sr)
    y = np.tanh(2.5 * y / max(float(np.std(y)), 1e-9) * 0.5)  # soft saturation tames the crest
    return _fade_edges(y, sr, 30.0)


PROCEDURAL: tuple[ProcSpec, ...] = (
    ProcSpec("click_soft", ("click", "soft", "tick", "mechanical"), 0.06, "oneshot", _click_soft),
    ProcSpec(
        "click_relay", ("click", "relay", "mechanical", "switch"), 0.18, "oneshot", _click_relay
    ),
    ProcSpec("drip", ("drip", "water", "cave"), 0.35, "oneshot", _drip),
    ProcSpec("bubble", ("bubble", "water", "underwater"), 0.3, "oneshot", _bubble),
    ProcSpec("creak", ("creak", "hull", "wood", "metal"), 1.4, "oneshot", _creak),
    ProcSpec("hum_60hz", ("hum", "machine", "low", "drone"), 12.0, "texture", _hum_60hz),
    ProcSpec("wind_gust", ("wind", "air", "gust"), 20.0, "texture", _wind_gust),
    ProcSpec("water_lap", ("water", "lap", "wave", "shore"), 20.0, "texture", _water_lap),
    ProcSpec("rain_wash", ("rain", "wash", "water"), 20.0, "texture", _rain_wash),
    ProcSpec("crackle", ("crackle", "fire", "static"), 15.0, "texture", _crackle),
)
PROCEDURAL_BY_ID: dict[str, ProcSpec] = {p.asset_id: p for p in PROCEDURAL}
PROCEDURAL_IDS: tuple[str, ...] = tuple(PROCEDURAL_BY_ID)

_cache: dict[tuple[str, int], Mono] = {}


def normalize_rms(x: F64, target_dbfs: float = TARGET_RMS_DBFS) -> F64:
    """Scale to ``target_dbfs`` RMS, then pull down if the peak would exceed :data:`PEAK_CEILING`."""
    rms = float(np.sqrt(np.mean(x * x)))
    y = x * (10 ** (target_dbfs / 20.0) / max(rms, 1e-12))
    peak = float(np.max(np.abs(y)))
    if peak > PEAK_CEILING:
        y *= PEAK_CEILING / peak
    return y


def render_procedural(asset_id: str, sr: int = PROC_SR) -> Mono:
    """Deterministic mono float32 samples for ``proc:<name>`` at ``sr`` (cached per process)."""
    key = (asset_id, int(sr))
    hit = _cache.get(key)
    if hit is not None:
        return hit
    spec = PROCEDURAL_BY_ID.get(asset_id)
    if spec is None:
        raise KeyError(f"unknown procedural asset {asset_id!r}")
    if sr != PROC_SR:
        base = render_procedural(asset_id, PROC_SR).astype(np.float64)
        g = math.gcd(int(sr), PROC_SR)
        y = np.asarray(signal.resample_poly(base, sr // g, PROC_SR // g), dtype=np.float64)
        out = np.asarray(normalize_rms(y), dtype=np.float32)
    else:
        raw = spec.synth(make_rng(0, asset_id), PROC_SR)
        raw = raw - float(np.mean(raw))
        out = np.asarray(normalize_rms(raw), dtype=np.float32)
    out.setflags(write=False)
    _cache[key] = out
    return out


def clear_cache() -> None:
    _cache.clear()
