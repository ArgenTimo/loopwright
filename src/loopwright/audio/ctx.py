"""Audio context (ARCHITECTURE §8.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from loopwright.engine.ctx import make_rng

if TYPE_CHECKING:
    from loopwright.audio.assets import AssetLibrary


@dataclass(frozen=True)
class AudioCtx:
    sr: int
    duration_s: float
    seed: int
    purpose: str
    assets: AssetLibrary

    def rng(self, name: str) -> np.random.Generator:
        """PCG64 seeded from ``(seed, stable_hash("audio:" + name))`` — the only randomness (I3)."""
        return make_rng(self.seed, f"audio:{name}")

    @property
    def total_samples(self) -> int:
        return round(self.duration_s * self.sr)
