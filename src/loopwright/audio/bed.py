"""``Bed`` track (ARCHITECTURE §8.2): a continuous mono source → filters → LFO gain → gain →
stereo widening + pan. Re-exported by ``loopwright.audio.tracks``."""

from __future__ import annotations

import numpy as np

from loopwright.audio.base import (
    Filter,
    Modulator,
    Mono,
    Source,
    Stereo,
    Track,
    db_to_gain,
    pan_gains,
)
from loopwright.audio.ctx import AudioCtx

__all__ = ["Bed", "Widener"]

_WIDEN_DELAY_SAMPLES = 541  # ≈ 11.3 ms at 48 kHz (prime → no harmonic alignment)


class Widener:
    """Mono → stereo decorrelation with a fixed short delay, mono-compatible.

    ``L = a·m + b·d``, ``R = a·m − b·d`` with ``d`` the source delayed by 541 samples,
    ``a = cos θ``, ``b = sin θ``, ``θ = width·π/4``. ``width = 0`` is dual mono, ``width = 1``
    makes the channels (nearly) uncorrelated for broadband sources; the mono sum ``L+R = 2a·m``
    is never comb-filtered. Expected inter-channel correlation for noise ≈ ``cos(2θ)``
    (width 0.8 → 0.31). Delay state is carried across blocks.
    """

    def __init__(self, width: float, pan: float = 0.0, delay: int = _WIDEN_DELAY_SAMPLES) -> None:
        self.width = float(np.clip(width, 0.0, 1.0))
        self.pan = float(np.clip(pan, -1.0, 1.0))
        self.delay = int(delay)
        theta = self.width * np.pi / 4.0
        lg, rg = pan_gains(self.pan)
        self._al = np.float32(np.cos(theta) * lg)
        self._bl = np.float32(np.sin(theta) * lg)
        self._ar = np.float32(np.cos(theta) * rg)
        self._br = np.float32(-np.sin(theta) * rg)
        self._hist = np.zeros(self.delay, dtype=np.float32)

    def process(self, m: Mono) -> Stereo:
        n = m.shape[0]
        out = np.empty((n, 2), dtype=np.float32)
        if self.width == 0.0:
            out[:, 0] = m * self._al
            out[:, 1] = m * self._ar
            return out
        buf = np.concatenate([self._hist, m])
        d = buf[:n]
        self._hist = buf[n:].copy()
        out[:, 0] = m * self._al + d * self._bl
        out[:, 1] = m * self._ar + d * self._br
        return out


class Bed(Track):
    """Continuous foundation layer.

    ``source`` is rendered once per block, passed through ``filters`` in order, multiplied by the
    optional ``lfo`` (a ``Modulator`` returning linear gain per sample) and ``gain_db``, then
    turned into stereo by a ``Widener`` (see its docstring for what ``width`` does) and panned
    with equal power. Sub-component rng names: ``"<name>.source"`` and ``"<name>.lfo"``.
    """

    def __init__(
        self,
        name: str,
        source: Source,
        filters: list[Filter] | None = None,
        gain_db: float = 0.0,
        lfo: Modulator | None = None,
        width: float = 0.8,
        pan: float = 0.0,
    ) -> None:
        super().__init__(name)
        self.source = source
        self.filters = list(filters or [])
        self.gain_db = float(gain_db)
        self.lfo = lfo
        self.width = float(width)
        self.pan = float(pan)
        self._gain = np.float32(db_to_gain(self.gain_db))
        self._widener = Widener(self.width, self.pan)

    def setup(self, ac: AudioCtx) -> None:
        self.source.setup(ac, f"{self.name}.source")
        for f in self.filters:
            f.setup(ac.sr)
        if self.lfo is not None:
            self.lfo.setup(ac, f"{self.name}.lfo")
        self._widener = Widener(self.width, self.pan)

    def render(self, n: int) -> Stereo:
        m = self.source.render(n)
        for f in self.filters:
            m = f.process(m)
        if self.lfo is not None:
            m = m * self.lfo.render(n)
        if self._gain != 1.0:
            m = m * self._gain
        return self._widener.process(np.asarray(m, dtype=np.float32))

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "Bed",
            "gain_db": self.gain_db,
            "source": type(self.source).__name__,
            "filters": [type(f).__name__ for f in self.filters],
            "lfo": type(self.lfo).__name__ if self.lfo is not None else None,
            "width": self.width,
            "pan": self.pan,
        }
