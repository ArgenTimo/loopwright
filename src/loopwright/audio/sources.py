"""Synthetic mono sources (ARCHITECTURE §8.2): noise colors, an additive drifting drone, and
Poisson impulse trains. All are stateful block generators whose output does not depend on the
block split; randomness comes only from ``AudioCtx.rng(name)`` bound in ``setup``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from loopwright.audio.base import Mono, Source, db_to_gain
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.filters import WanderSine

F64 = NDArray[np.float64]

NoiseColor = Literal["white", "pink", "brown"]
ImpulseColor = Literal["click", "drip", "crackle"]

__all__ = ["ImpulseColor", "NoiseColor", "SynthDrone", "SynthImpulses", "SynthNoise"]

_TARGET_RMS = 0.25
# Paul Kellet's "refined" pink filter: six leaky first-order sections plus a direct and a
# one-sample-delayed term. Poles / gains as published.
_KELLET_POLES = (0.99886, 0.99332, 0.96900, 0.86650, 0.55000, -0.7616)
_KELLET_GAINS = (0.0555179, 0.0750759, 0.1538520, 0.3104856, 0.5329522, -0.0168980)
_KELLET_DIRECT = 0.5362
_KELLET_DELAYED = 0.115926
_PINK_RMS_PER_UNIT_WHITE = 3.0436  # measured steady-state RMS of the Kellet filter on unit white
_BROWN_LEAK = 0.998


def _pink_sos() -> F64:
    """Kellet's parallel form ``Σ g_k/(1 − p_k z⁻¹) + c + d z⁻¹`` combined into one rational
    transfer function and split into second-order sections (one ``sosfilt`` per block)."""
    den = np.array([1.0])
    for pk in _KELLET_POLES:
        den = np.polymul(den, [1.0, -pk])
    num = np.polymul([_KELLET_DIRECT, _KELLET_DELAYED], den)
    for pk, g in zip(_KELLET_POLES, _KELLET_GAINS, strict=True):
        others = np.array([1.0])
        for pk2 in _KELLET_POLES:
            if pk2 != pk:
                others = np.polymul(others, [1.0, -pk2])
        term = np.zeros_like(num)
        term[: others.shape[0]] = g * others  # z⁻¹ polynomials align from the constant term
        num = num + term
    return np.asarray(signal.tf2sos(num, den), dtype=np.float64)


class SynthNoise(Source):
    """White / pink / brown noise, RMS ≈ 0.25 (−12 dBFS) at ``gain_db = 0``.

    white: ``standard_normal``; pink: Kellet 7-pole IIR on white (state kept across blocks,
    ≈ −3 dB/octave); brown: leaky integrator (``leak = 0.998``) normalized to the same RMS.
    """

    def __init__(self, color: NoiseColor, gain_db: float = 0.0) -> None:
        if color not in ("white", "pink", "brown"):
            raise ValueError(f"unknown noise color {color!r}")
        self.color: NoiseColor = color
        self.gain_db = float(gain_db)
        self._rng: np.random.Generator | None = None
        self._sos: F64 = _pink_sos()
        self._zi: F64 = np.zeros((self._sos.shape[0], 2))
        self._brown_zi: F64 = np.zeros(1)
        self._scale = _TARGET_RMS * db_to_gain(self.gain_db)

    def setup(self, ac: AudioCtx, name: str) -> None:
        self._rng = ac.rng(name)
        self._zi = np.zeros((self._sos.shape[0], 2))
        self._brown_zi = np.zeros(1)

    def render(self, n: int) -> Mono:
        if self._rng is None:
            raise RuntimeError("SynthNoise.setup() must be called before render")
        white = self._rng.standard_normal(n)
        if self.color == "white":
            return np.asarray(white * self._scale, dtype=np.float32)
        if self.color == "pink":
            acc, self._zi = signal.sosfilt(self._sos, white, zi=self._zi)
            return np.asarray(acc * (self._scale / _PINK_RMS_PER_UNIT_WHITE), dtype=np.float32)
        y, self._brown_zi = signal.lfilter([1.0], [1.0, -_BROWN_LEAK], white, zi=self._brown_zi)
        norm = float(np.sqrt(1.0 - _BROWN_LEAK * _BROWN_LEAK))
        return np.asarray(y * (self._scale * norm), dtype=np.float32)


_PHASE_BITS = 32
_PHASE_ONE = 1 << _PHASE_BITS


class SynthDrone(Source):
    """Additive sine drone: each partial ``(ratio, gain_db)`` is doubled at ``±detune_cents``
    (slow beating) and the whole drone drifts by ``±detune_cents/2`` following a non-periodic
    slow sine whose period is redrawn from ``drift_period_s`` every cycle. No melody.

    Phase accumulators are 32-bit fixed-point cycles in ``int64`` (exact wrap, exact across block
    splits). At ``gain_db = 0`` a partial pair peaks at ``0.25 · 10^(partial_db/20)``.
    """

    def __init__(
        self,
        base_hz: float,
        partials: list[tuple[float, float]] | None = None,
        detune_cents: float = 3.0,
        drift_period_s: tuple[float, float] = (20.0, 60.0),
        gain_db: float = 0.0,
    ) -> None:
        if base_hz <= 0:
            raise ValueError("base_hz must be > 0")
        self.base_hz = float(base_hz)
        self.partials = [
            (float(r), float(g)) for r, g in (partials or [(1, 0), (2, -12), (3, -18)])
        ]
        if not self.partials:
            raise ValueError("SynthDrone needs at least one partial")
        self.detune_cents = float(detune_cents)
        self.drift_period_s = (float(drift_period_s[0]), float(drift_period_s[1]))
        self.gain_db = float(gain_db)
        self._drift = WanderSine(self.drift_period_s)
        self._sr = 0
        self._freq: F64 = np.zeros(0)  # (osc,) nominal Hz
        self._amp: F64 = np.zeros(0)  # (osc,)
        self._phase: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self._ready = False

    def setup(self, ac: AudioCtx, name: str) -> None:
        self._sr = ac.sr
        self._drift.setup(ac.rng(name), ac.sr)
        freqs: list[float] = []
        amps: list[float] = []
        g0 = 0.125 * db_to_gain(self.gain_db)  # half of the 0.25 pair peak per oscillator
        for ratio, gdb in self.partials:
            for sign in (-1.0, 1.0):
                freqs.append(self.base_hz * ratio * 2.0 ** (sign * self.detune_cents / 1200.0))
                amps.append(g0 * db_to_gain(gdb))
        self._freq = np.asarray(freqs)
        self._amp = np.asarray(amps)
        self._phase = np.zeros(len(freqs), dtype=np.int64)
        self._ready = True

    def render(self, n: int) -> Mono:
        if not self._ready:
            raise RuntimeError("SynthDrone.setup() must be called before render")
        half = self.detune_cents / 2.0
        mult = self._drift.render(n, lambda s: 2.0 ** (s * (half / 1200.0)))  # (n,) freq ratio
        scale = _PHASE_ONE / self._sr
        two_pi_over_one = np.float32(2.0 * np.pi / _PHASE_ONE)
        out = np.zeros(n, dtype=np.float32)
        for k in range(self._freq.shape[0]):  # 1-D per oscillator: 2-D cumsum is much slower
            # round-half-up via truncation (values are positive); np.rint is ~10× slower
            inc = (mult * (self._freq[k] * scale) + 0.5).astype(np.int64)
            ph = np.cumsum(inc)
            ph += self._phase[k]
            self._phase[k] = int(ph[-1]) & (_PHASE_ONE - 1)
            ph &= _PHASE_ONE - 1
            # float32 sine: the 2⁻²⁴-cycle phase resolution is ~−140 dB, far below audibility
            s = np.sin(ph.astype(np.float32) * two_pi_over_one)
            s *= np.float32(self._amp[k])
            out += s
        return out


class SynthImpulses(Source):
    """Sparse one-shots at ``rate_hz`` on average, scheduled by absolute sample index.

    ``jitter`` in ``[0, 1]`` blends the inter-arrival law from perfectly regular (0) to fully
    Poisson/exponential (1); the mean gap is always ``1/rate_hz``. Each impulse is drawn lazily
    when its time is reached (gap, gain ±3 dB, timbre variation) so the draw order is a
    function of time only. Tails are carried across blocks.

    Colors: ``click`` = unit impulse through a 2-pole resonator decaying over ``decay_ms``;
    ``drip`` = decaying sine sweep 1.2 kHz → 600 Hz; ``crackle`` = burst of 3–8 micro clicks
    spread over ``decay_ms``. Peak ≈ 0.5 at ``gain_db = 0``.
    """

    def __init__(
        self,
        rate_hz: float,
        decay_ms: float = 30.0,
        jitter: float = 0.5,
        color: ImpulseColor = "click",
        gain_db: float = 0.0,
    ) -> None:
        if rate_hz <= 0:
            raise ValueError("rate_hz must be > 0")
        if color not in ("click", "drip", "crackle"):
            raise ValueError(f"unknown impulse color {color!r}")
        self.rate_hz = float(rate_hz)
        self.decay_ms = float(decay_ms)
        self.jitter = float(np.clip(jitter, 0.0, 1.0))
        self.color: ImpulseColor = color
        self.gain_db = float(gain_db)
        self._rng: np.random.Generator | None = None
        self._sr = 0
        self._pos = 0  # absolute sample index of the next block start
        self._next = 0  # absolute sample index of the next impulse
        self._tail: F64 = np.zeros(0)

    def setup(self, ac: AudioCtx, name: str) -> None:
        self._rng = ac.rng(name)
        self._sr = ac.sr
        self._pos = 0
        self._tail = np.zeros(0)
        self._next = self._draw_gap()

    def _draw_gap(self) -> int:
        assert self._rng is not None
        mean = self._sr / self.rate_hz
        u = float(self._rng.exponential(1.0))
        gap = mean * ((1.0 - self.jitter) + self.jitter * u)
        return max(1, round(gap))

    def render(self, n: int) -> Mono:
        if self._rng is None:
            raise RuntimeError("SynthImpulses.setup() must be called before render")
        out = np.zeros(n, dtype=np.float64)
        if self._tail.shape[0]:
            k = min(n, self._tail.shape[0])
            out[:k] += self._tail[:k]
            self._tail = self._tail[k:]
        end = self._pos + n
        peak = 0.5 * db_to_gain(self.gain_db)
        while self._next < end:
            shot = self._one_shot() * (peak * db_to_gain(float(self._rng.uniform(-3.0, 3.0))))
            off = self._next - self._pos
            fit = min(shot.shape[0], n - off)
            out[off : off + fit] += shot[:fit]
            rest = shot[fit:]
            if rest.shape[0]:
                if self._tail.shape[0] < rest.shape[0]:
                    self._tail = np.concatenate(
                        [self._tail, np.zeros(rest.shape[0] - self._tail.shape[0])]
                    )
                self._tail[: rest.shape[0]] += rest
            self._next += self._draw_gap()
        self._pos = end
        return np.asarray(out, dtype=np.float32)

    # one-shot synthesis -------------------------------------------------------------

    def _resonant(self, hz: float, decay_s: float) -> F64:
        """Impulse response of a 2-pole resonator, normalized to unit peak."""
        d = max(decay_s * self._sr, 2.0)
        length = int(np.ceil(d * 7.0))
        t = np.arange(length, dtype=np.float64)
        r = np.exp(-t / d)
        h = r * np.sin(2.0 * np.pi * hz / self._sr * (t + 1.0))
        return np.asarray(h / max(float(np.abs(h).max()), 1e-9))

    def _one_shot(self) -> F64:
        assert self._rng is not None
        rng = self._rng
        decay_s = self.decay_ms / 1000.0
        if self.color == "click":
            hz = 2500.0 * 2.0 ** float(rng.uniform(-0.25, 0.25))
            return self._resonant(hz, decay_s)
        if self.color == "drip":
            length = int(np.ceil(decay_s * self._sr * 5.0))
            t = np.arange(length, dtype=np.float64) / self._sr
            f0 = 1200.0 * 2.0 ** float(rng.uniform(-0.15, 0.15))
            f1 = f0 * 0.5
            # exponential sweep f0 -> f1 over the decay time, then holds f1
            ratio = f1 / f0
            tt = np.minimum(t / decay_s, 1.0)
            # phase = ∫ f0·ratio^(t/T) dt = f0·T·(ratio^(t/T) − 1)/ln(ratio)
            ph = f0 * decay_s * (ratio**tt - 1.0) / np.log(ratio)
            beyond = np.maximum(t - decay_s, 0.0) * f1
            env = np.exp(-t / decay_s) * (1.0 - np.exp(-t / 0.0005))
            return np.asarray(np.sin(2.0 * np.pi * (ph + beyond)) * env)
        # crackle: burst of micro clicks over decay_ms
        count = int(rng.integers(3, 9))
        span = max(int(decay_s * self._sr), 8)
        micro = self._resonant(4000.0, 0.0015)
        offsets = np.sort(rng.integers(0, span, size=count))
        gains = rng.uniform(0.3, 1.0, size=count)
        hzs = 2.0 ** rng.uniform(-0.4, 0.4, size=count)
        out = np.zeros(span + micro.shape[0] * 2)
        for off, g, hm in zip(offsets, gains, hzs, strict=True):
            m = self._resonant(4000.0 * float(hm), 0.0015)
            out[int(off) : int(off) + m.shape[0]] += m * float(g)
        return np.asarray(out / max(float(np.abs(out).max()), 1e-9))
