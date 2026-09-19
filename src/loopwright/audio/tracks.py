"""Asset-driven tracks (ARCHITECTURE §8.2): ``GranularTexture``, ``EventTrack``, ``RhythmTrack``
and the ``Bed`` re-export from :mod:`loopwright.audio.bed`.

All three are stateful block generators scheduled by **absolute sample index**: every one-shot,
grain or hit becomes a *voice* (start sample + rendered buffer) in a :class:`_VoiceMixer` that
adds the overlapping part into each block and keeps the tail for the next. Random draws happen
lazily, in the order the events are placed in time, so the sample stream is identical for any
block-size sequence (tests split the same render at 10 s / 7 s / 1.3 s and compare bytes).

Non-repetition (I6) is enforced with a rolling :class:`_UsageWindow` keyed by
``(asset_id, 1 s offset bucket)`` — a colliding grain is redrawn, an event prefers assets not
played inside the window — and every grain/event/hit varies gain (and pitch when a range is given).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from loopwright.audio.assets import AssetPool
from loopwright.audio.base import Filter, Mono, Source, Stereo, Track, db_to_gain, pan_gains
from loopwright.audio.ctx import AudioCtx

__all__ = ["Bed", "EventTrack", "GranularTexture", "RhythmTrack"]  # noqa: F822 - Bed is lazy

F64 = NDArray[np.float64]
UsageKey = tuple[str, int]

EDGE_FADE_S = 0.002
PRUNE_EVERY = 4096


def __getattr__(name: str) -> Any:
    # ``Bed`` lives in bed.py (agent A); resolved lazily so this module imports on its own.
    if name == "Bed":
        from loopwright.audio.bed import Bed

        return Bed
    raise AttributeError(name)


# ----------------------------------------------------------------------------- DSP helpers
def pitch_shift(x: Mono, semitones: float) -> Mono:
    """Resample by ``2**(semitones/12)`` with linear interpolation (vectorised ``np.interp``)."""
    if semitones == 0.0 or x.shape[0] < 2:
        return x
    ratio = 2.0 ** (semitones / 12.0)
    n_out = pitch_shift_length(x.shape[0], semitones)
    pos = np.arange(n_out, dtype=np.float64) * ratio
    y = np.interp(pos, np.arange(x.shape[0], dtype=np.float64), x.astype(np.float64))
    return np.asarray(y, dtype=np.float32)


def pitch_shift_length(n: int, semitones: float) -> int:
    if semitones == 0.0 or n < 2:
        return n
    ratio = 2.0 ** (semitones / 12.0)
    return int(math.floor((n - 1) / ratio)) + 1  # noqa: RUF046 - mypy sees Any


def _edge_fade(x: Mono, sr: int, seconds: float = EDGE_FADE_S) -> Mono:
    """Short raised-cosine in/out fade so a cut one-shot never clicks. Returns a new array."""
    m = min(int(sr * seconds), x.shape[0] // 2)
    y = x.astype(np.float32, copy=True)
    if m > 0:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, m, endpoint=False))).astype(np.float32)
        y[:m] *= ramp
        y[-m:] *= ramp[::-1]
    return y


def _to_stereo(x: Mono, pan: float) -> Stereo:
    lg, rg = pan_gains(pan)
    out = np.empty((x.shape[0], 2), dtype=np.float32)
    out[:, 0] = x * np.float32(lg)
    out[:, 1] = x * np.float32(rg)
    return out


def _uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    """One draw, even when lo == hi (keeps the draw sequence independent of the range)."""
    u = float(rng.random())
    return lo + (hi - lo) * u


# ---------------------------------------------------------------------------- scheduling core
@dataclass
class _Voice:
    start: int
    buf: NDArray[np.float32]  # (m,) or (m, 2)


class _VoiceMixer:
    """Sums voices into consecutive blocks; a voice added in one block keeps its tail for later.

    Per sample, voices are accumulated in insertion order, so as long as callers insert in a
    block-independent order (they do: by start time) the float32 sum is block-size invariant.
    """

    def __init__(self, channels: int) -> None:
        self.channels = channels
        self._voices: list[_Voice] = []

    def add(self, start: int, buf: NDArray[np.float32]) -> None:
        if buf.shape[0]:
            self._voices.append(_Voice(int(start), buf))

    def render(self, t0: int, n: int) -> NDArray[np.float32]:
        shape = (n,) if self.channels == 1 else (n, self.channels)
        out = np.zeros(shape, dtype=np.float32)
        t1 = t0 + n
        keep: list[_Voice] = []
        for v in self._voices:
            end = v.start + v.buf.shape[0]
            a = max(v.start, t0)
            b = min(end, t1)
            if b > a:
                out[a - t0 : b - t0] += v.buf[a - v.start : b - v.start]
            if end > t1:
                keep.append(v)
        self._voices = keep
        return out

    @property
    def active(self) -> int:
        return len(self._voices)


class _UsageWindow:
    """Rolling record of ``key -> last start sample`` (I6 no-repeat window)."""

    def __init__(self, window_samples: int) -> None:
        self.window = int(window_samples)
        self._last: dict[UsageKey, int] = {}
        self._since_prune = 0
        self.records = 0
        self.violations = 0  # keys recorded while still inside the window (forced fallbacks)

    def collides(self, key: UsageKey, at: int) -> bool:
        last = self._last.get(key)
        return last is not None and at - last < self.window

    def last_use(self, key: UsageKey) -> int | None:
        return self._last.get(key)

    def record(self, key: UsageKey, at: int) -> None:
        """Reserve ``key`` at ``at``; counts a violation when it was still inside the window."""
        self.records += 1
        if self.collides(key, at):
            self.violations += 1
        self._last[key] = int(at)
        self._since_prune += 1
        if self._since_prune >= PRUNE_EVERY:
            self._since_prune = 0
            cutoff = at - self.window
            self._last = {k: v for k, v in self._last.items() if v >= cutoff}

    def touch(self, key: UsageKey, at: int) -> None:
        """Move an existing reservation to its final (later) time without re-counting it."""
        self._last[key] = int(at)


# ------------------------------------------------------------------------- GranularTexture
@dataclass(frozen=True)
class _Grain:
    asset_id: str
    offset: int  # source samples
    n_src: int  # source samples
    n_out: int  # after pitch shift
    gain: float  # linear
    semitones: float

    @property
    def key(self) -> UsageKey:
        return (self.asset_id, self.offset)  # offset already bucketed by the stream


class _GrainStream:
    """One contiguous chain of crossfading grains (mono). Two of them make the stereo width."""

    def __init__(
        self,
        index: int,
        rng: np.random.Generator,
        pool: AssetPool,
        sr: int,
        grain_s: tuple[float, float],
        overlap: float,
        pitch: tuple[float, float],
        usage: _UsageWindow,
    ) -> None:
        self.index = index
        self.rng = rng
        self.pool = pool
        self.sr = sr
        self.grain_s = grain_s
        self.overlap = overlap
        self.pitch = pitch
        self.usage = usage
        self.next_start = 0
        self.fade_in = max(1, int(0.02 * sr))
        self.placed = 0
        self.collisions = 0  # must exist before the first draw: it may collide with the other chain
        self.pending = self._draw(0)

    def _draw(self, at: int) -> _Grain:
        rng = self.rng
        n_assets = len(self.pool)
        grain: _Grain | None = None
        for _attempt in range(16):
            idx = int(rng.integers(n_assets))
            info = self.pool[idx]
            length_s = _uniform(rng, self.grain_s[0], self.grain_s[1])
            asset_len = max(1, round(info.duration_s * self.sr))
            n_src = max(2, min(round(length_s * self.sr), asset_len))
            span = asset_len - n_src
            offset = int(rng.integers(span + 1)) if span > 0 else 0
            gain = db_to_gain(_uniform(rng, -1.5, 1.5))
            semis = _uniform(rng, self.pitch[0], self.pitch[1])
            bucket = offset // self.sr
            grain = _Grain(info.id, offset, n_src, 0, gain, semis)
            key = (info.id, bucket)
            if not self.usage.collides(key, at):
                break
            self.collisions += 1
        assert grain is not None
        # reserve now so the other chain cannot draw the same bucket before this one is placed;
        # ``at`` is a lower bound of the real start, which ``place`` sets with ``touch``
        self.usage.record(key, at)
        n_out = pitch_shift_length(grain.n_src, grain.semitones)
        return _Grain(grain.asset_id, grain.offset, grain.n_src, n_out, grain.gain, grain.semitones)

    def place(self) -> tuple[int, Mono]:
        """Render the pending grain, draw the next one, advance. Returns (start, mono buffer)."""
        cur = self.pending
        start = self.next_start
        self.usage.touch((cur.asset_id, cur.offset // self.sr), start)
        nxt = self._draw(start)  # the next grain starts after ``start``: checking here is stricter
        x_out = round(self.overlap * min(cur.n_out, nxt.n_out))
        x_out = max(1, min(x_out, cur.n_out - self.fade_in, nxt.n_out - 1))
        buf = self._render(cur, self.fade_in, x_out)
        self.next_start = start + cur.n_out - x_out
        self.fade_in = x_out
        self.pending = nxt
        self.placed += 1
        return start, buf

    def _render(self, g: _Grain, fade_in: int, fade_out: int) -> Mono:
        src = self.pool.load(g.asset_id, self.sr)
        seg = src[g.offset : g.offset + g.n_src]
        if seg.shape[0] < g.n_src:  # asset shorter than the manifest claims
            seg = np.pad(seg, (0, g.n_src - seg.shape[0]))
        y = pitch_shift(seg, g.semitones).astype(np.float32, copy=True)
        n = y.shape[0]
        fade_in = min(fade_in, n)
        fade_out = min(fade_out, n - fade_in)
        if fade_in > 0:
            u = (np.arange(fade_in, dtype=np.float64) + 0.5) / fade_in
            y[:fade_in] *= np.sin(0.5 * math.pi * u).astype(np.float32)
        if fade_out > 0:
            u = (np.arange(fade_out, dtype=np.float64) + 0.5) / fade_out
            y[n - fade_out :] *= np.cos(0.5 * math.pi * u).astype(np.float32)
        y *= np.float32(g.gain)
        return y


class GranularTexture(Track):
    """Continuous texture from a pool of recordings: random grains, equal-power crossfades.

    ``width`` blends a second, independently drawn grain chain in as a side signal
    (``L = c·A + s·B``, ``R = c·A − s·B`` with ``θ = width·π/4``): 0 = dual mono, 1 = fully
    decorrelated channels; the mono sum is always just chain A. ``overlap`` is the crossfade as a
    fraction of the shorter of two neighbouring grains (clamped to 0.5 so fades never overlap).
    """

    def __init__(
        self,
        name: str,
        pool: AssetPool,
        grain_s: tuple[float, float] = (2.0, 6.0),
        overlap: float = 0.5,
        gain_db: float = 0.0,
        pitch_semitones: tuple[float, float] = (0.0, 0.0),
        width: float = 0.8,
        pan: float = 0.0,
        no_repeat_window_s: float = 300.0,
    ) -> None:
        super().__init__(name)
        lo, hi = float(grain_s[0]), float(grain_s[1])
        if lo <= 0 or hi < lo:
            raise ValueError(f"grain_s must be 0 < lo <= hi, got {grain_s}")
        self.pool = pool
        self.grain_s = (lo, hi)
        self.overlap = float(min(max(overlap, 0.0), 0.5))
        self.gain_db = float(gain_db)
        self.pitch_semitones = (float(pitch_semitones[0]), float(pitch_semitones[1]))
        self.width = float(min(max(width, 0.0), 1.0))
        self.pan = float(pan)
        self.no_repeat_window_s = float(no_repeat_window_s)
        self._t = 0

    def setup(self, ac: AudioCtx) -> None:
        self.sr = ac.sr
        self._t = 0
        self.usage = _UsageWindow(int(self.no_repeat_window_s * ac.sr))
        self._streams = [
            _GrainStream(
                i,
                ac.rng(f"{self.name}/grains{i}"),
                self.pool,
                ac.sr,
                self.grain_s,
                self.overlap,
                self.pitch_semitones,
                self.usage,
            )
            for i in range(2)
        ]
        self._mixers = [_VoiceMixer(1), _VoiceMixer(1)]
        theta = self.width * 0.25 * math.pi
        self._c = np.float32(math.cos(theta))
        self._s = np.float32(math.sin(theta))
        lg, rg = pan_gains(self.pan)
        g = db_to_gain(self.gain_db)
        self._lg, self._rg = np.float32(lg * g), np.float32(rg * g)

    def render(self, n: int) -> Stereo:
        t0, t1 = self._t, self._t + n
        while True:  # place grains of both chains in global time order (block independent)
            st = min(self._streams, key=lambda s: (s.next_start, s.index))
            if st.next_start >= t1:
                break
            start, buf = st.place()
            self._mixers[st.index].add(start, buf)
        a = self._mixers[0].render(t0, n)
        b = self._mixers[1].render(t0, n)
        out = np.empty((n, 2), dtype=np.float32)
        mid = self._c * a
        side = self._s * b
        out[:, 0] = (mid + side) * self._lg
        out[:, 1] = (mid - side) * self._rg
        self._t = t1
        return out

    @property
    def collisions(self) -> int:
        """Redraws forced by the no-repeat window so far (diagnostic)."""
        return sum(s.collisions for s in self._streams)

    @property
    def repeat_violations(self) -> int:
        """Grains that replayed an (asset, 1 s bucket) inside the window because every redraw
        collided (only happens with pools far smaller than ``no_repeat_window_s``)."""
        return self.usage.violations

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d.update(
            grain_s=list(self.grain_s),
            overlap=self.overlap,
            gain_db=self.gain_db,
            pitch_semitones=list(self.pitch_semitones),
            width=self.width,
            no_repeat_window_s=self.no_repeat_window_s,
            pool=self.pool.describe(),
        )
        return d


# ------------------------------------------------------------------------------ EventTrack
class EventTrack(Track):
    """Sparse one-shots: a Poisson process with a hard ``min_gap_s`` between event starts.

    Gaps are ``min_gap_s + Exponential(mean)`` with ``mean = 60/rate_per_min − min_gap_s`` (floored
    at 0.5 s when the declared rate is not reachable under the gap). Each event picks an asset
    that has not played inside ``no_repeat_window_s`` when one exists (else the least recently
    played), and draws its own gain, pan and pitch. ``reverb > 0`` puts a ``Reverb`` (mix =
    ``reverb``) on the event bus.
    """

    def __init__(
        self,
        name: str,
        pool: AssetPool,
        rate_per_min: float,
        min_gap_s: float,
        gain_db: tuple[float, float] = (0.0, 0.0),
        pan: tuple[float, float] = (0.0, 0.0),
        pitch_semitones: tuple[float, float] = (0.0, 0.0),
        reverb: float = 0.0,
        no_repeat_window_s: float = 300.0,
    ) -> None:
        super().__init__(name)
        if rate_per_min <= 0:
            raise ValueError("rate_per_min must be > 0")
        if min_gap_s < 0:
            raise ValueError("min_gap_s must be >= 0")
        self.pool = pool
        self.rate_per_min = float(rate_per_min)
        self.min_gap_s = float(min_gap_s)
        self.gain_db = (float(gain_db[0]), float(gain_db[1]))
        self.pan = (float(pan[0]), float(pan[1]))
        self.pitch_semitones = (float(pitch_semitones[0]), float(pitch_semitones[1]))
        self.reverb = float(min(max(reverb, 0.0), 1.0))
        self.no_repeat_window_s = float(no_repeat_window_s)
        self.mean_extra_s = max(60.0 / self.rate_per_min - self.min_gap_s, 0.5)
        self.placed: list[tuple[int, str]] = []
        self._t = 0

    def setup(self, ac: AudioCtx) -> None:
        self.sr = ac.sr
        self._t = 0
        self.rng = ac.rng(self.name)
        self.usage = _UsageWindow(int(self.no_repeat_window_s * ac.sr))
        self._mixer = _VoiceMixer(2)
        self.placed = []
        self._reverb: Filter | None = None
        if self.reverb > 0.0:
            from loopwright.audio.filters import Reverb

            rv: Filter = Reverb(mix=self.reverb, size=0.5, damp=0.4)
            rv.setup(ac.sr)
            self._reverb = rv
        self._next = self._draw_gap()

    def _draw_gap(self) -> int:
        gap_s = self.min_gap_s + float(self.rng.exponential(self.mean_extra_s))
        return max(1, round(gap_s * self.sr))

    def _choose_asset(self, at: int) -> str:
        ids = self.pool.ids
        fresh = [i for i in ids if not self.usage.collides((i, 0), at)]
        if fresh:
            return fresh[int(self.rng.integers(len(fresh)))]
        # every asset played inside the window: least recently used (pitch/gain still vary)
        return min(ids, key=lambda i: (self.usage.last_use((i, 0)) or 0, i))

    def _place(self, at: int) -> None:
        asset_id = self._choose_asset(at)
        gain = db_to_gain(_uniform(self.rng, self.gain_db[0], self.gain_db[1]))
        pan = _uniform(self.rng, self.pan[0], self.pan[1])
        semis = _uniform(self.rng, self.pitch_semitones[0], self.pitch_semitones[1])
        self.usage.record((asset_id, 0), at)
        x = pitch_shift(self.pool.load(asset_id, self.sr), semis)
        y = _edge_fade(x, self.sr)
        y *= np.float32(gain)
        self._mixer.add(at, _to_stereo(y, pan))
        self.placed.append((at, asset_id))

    def render(self, n: int) -> Stereo:
        t0, t1 = self._t, self._t + n
        while self._next < t1:
            self._place(self._next)
            self._next += self._draw_gap()
        out = self._mixer.render(t0, n)
        if self._reverb is not None:
            out = np.asarray(self._reverb.process(out), dtype=np.float32)
        self._t = t1
        return out

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d.update(
            rate_per_min=self.rate_per_min,
            min_gap_s=self.min_gap_s,
            effective_rate_per_min=60.0 / (self.min_gap_s + self.mean_extra_s),
            gain_db=list(self.gain_db),
            pan=list(self.pan),
            pitch_semitones=list(self.pitch_semitones),
            reverb=self.reverb,
            no_repeat_window_s=self.no_repeat_window_s,
            pool=self.pool.describe(),
        )
        return d


# ----------------------------------------------------------------------------- RhythmTrack
class RhythmTrack(Track):
    """Repeating hit pattern (offsets in seconds inside one period). The period is redrawn from
    ``period_s`` at every cycle and every hit is delayed by ``U(0, 2·jitter_ms)`` so nothing is
    metronomic; the first hit of each period gets ``accent_db``. Hits come from ``pool`` (random
    one-shot, never the same asset twice in a row when the pool has > 1) or are short decaying
    bursts (80 ms) of a ``Source``. Hits fan out across ``width`` in pattern order (hit 0 left,
    last hit right) for a stable stereo image.
    """

    BURST_S = 0.08
    BURST_TAU_S = 0.02

    def __init__(
        self,
        name: str,
        pool_or_source: AssetPool | Source,
        pattern_s: list[float],
        period_s: tuple[float, float],
        jitter_ms: float = 15.0,
        gain_db: float = 0.0,
        accent_db: float = 3.0,
        width: float = 0.6,
    ) -> None:
        super().__init__(name)
        if not pattern_s:
            raise ValueError("pattern_s needs at least one offset")
        lo, hi = float(period_s[0]), float(period_s[1])
        if lo <= 0 or hi < lo:
            raise ValueError(f"period_s must be 0 < lo <= hi, got {period_s}")
        self.pool: AssetPool | None = (
            pool_or_source if isinstance(pool_or_source, AssetPool) else None
        )
        self.source: Source | None = pool_or_source if isinstance(pool_or_source, Source) else None
        if self.pool is None and self.source is None:
            raise TypeError("pool_or_source must be an AssetPool or a Source")
        self.pattern_s = sorted({max(0.0, float(p)) for p in pattern_s})
        self.period_s = (lo, hi)
        self.jitter_ms = max(0.0, float(jitter_ms))
        self.gain_db = float(gain_db)
        self.accent_db = float(accent_db)
        self.width = float(min(max(width, 0.0), 1.0))
        self.placed: list[int] = []
        self._t = 0

    def setup(self, ac: AudioCtx) -> None:
        self.sr = ac.sr
        self._t = 0
        self.rng = ac.rng(self.name)
        if self.source is not None:
            self.source.setup(ac, f"{self.name}/source")
        self._mixer = _VoiceMixer(2)
        self._cycle_start = 0
        self._last_asset: str | None = None
        self.placed = []
        k = len(self.pattern_s)
        self._pans = [(-0.5 + i / (k - 1)) * self.width if k > 1 else 0.0 for i in range(k)]
        m = int(self.BURST_S * ac.sr)
        env = np.exp(-np.arange(m) / (self.BURST_TAU_S * ac.sr))
        env[: int(0.001 * ac.sr)] *= np.linspace(0.0, 1.0, int(0.001 * ac.sr), endpoint=False)
        self._burst_env = env.astype(np.float32)

    def _hit(self) -> Mono:
        if self.pool is not None:
            ids = self.pool.ids
            if len(ids) > 1 and self._last_asset is not None:
                ids = [i for i in ids if i != self._last_asset]
            asset_id = ids[int(self.rng.integers(len(ids)))]
            self._last_asset = asset_id
            return _edge_fade(self.pool.load(asset_id, self.sr), self.sr)
        assert self.source is not None
        burst = self.source.render(self._burst_env.shape[0]).astype(np.float32, copy=True)
        burst *= self._burst_env
        return burst

    def _place_cycle(self) -> None:
        start = self._cycle_start
        period = max(1, round(_uniform(self.rng, self.period_s[0], self.period_s[1]) * self.sr))
        for i, off in enumerate(self.pattern_s):
            jitter = _uniform(self.rng, 0.0, 2.0 * self.jitter_ms / 1000.0)
            gain_db = (
                self.gain_db + _uniform(self.rng, -1.0, 1.0) + (self.accent_db if i == 0 else 0.0)
            )
            at = start + round((off + jitter) * self.sr)
            if off >= period / self.sr:
                continue  # pattern offset beyond this (short) period
            y = self._hit() * np.float32(db_to_gain(gain_db))
            self._mixer.add(at, _to_stereo(y, self._pans[i]))
            self.placed.append(at)
        self._cycle_start = start + period

    def render(self, n: int) -> Stereo:
        t0, t1 = self._t, self._t + n
        while self._cycle_start < t1:
            self._place_cycle()
        out = self._mixer.render(t0, n)
        self._t = t1
        return out

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d.update(
            pattern_s=list(self.pattern_s),
            period_s=list(self.period_s),
            jitter_ms=self.jitter_ms,
            gain_db=self.gain_db,
            accent_db=self.accent_db,
            width=self.width,
            hits_per_min=60.0 * len(self.pattern_s) / (0.5 * (self.period_s[0] + self.period_s[1])),
            pool=self.pool.describe() if self.pool is not None else None,
            source=type(self.source).__name__ if self.source is not None else None,
        )
        return d
