"""``starfield`` — 1-px stars with integer-cycle twinkle (ARCHITECTURE §7.7)."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from loopwright.effects import (
    BBox,
    Effect,
    EffectParamError,
    EffectParams,
    IntCycles,
    RampName,
    register_effect,
)
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack

#: Twinkle phase offsets are multiples of 1/OFFSET_STEPS so ``k·φ + offset`` is exact at φ=1 (I2).
OFFSET_STEPS = 1024
ARMS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@register_effect(
    name="starfield",
    stacks={Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID},
    tags={"space", "night", "sky", "stars", "micro"},
    summary="Static 1-px star points with periodic twinkle; a few bright plus-shaped stars.",
)
class Starfield(Effect):
    """Positions, harmonics and phase offsets are drawn once in ``setup``; ``draw`` only
    evaluates ``P.osc`` per star and scatters exact ramp entries into the buffer."""

    class Params(EffectParams):
        density: float = Field(
            0.003,
            gt=0.0,
            le=0.05,
            description="Fraction of region pixels that are stars (0.001 sparse … 0.01 dense).",
        )
        twinkle_cycles: IntCycles = Field(
            4,
            description="Base twinkle rate, integer cycles per loop. Each star uses this, half "
            "or double it (all integers). 0 = no twinkle (static brightness variety).",
        )
        ramp: RampName = Field(
            "star",
            description="Palette ramp for star colors, dark to light; twinkle steps through "
            "its entries.",
        )
        bright_fraction: float = Field(
            0.1,
            ge=0.0,
            le=1.0,
            description="Share of stars drawn bright: full-brightness center from the top ramp "
            "entry with a 3×3 plus-shaped halo one step darker.",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box to place stars in (half-open); None = whole "
            "frame. Use it to keep stars above a horizon.",
        )
        twinkle_depth: float = Field(
            0.6,
            ge=0.0,
            le=1.0,
            description="How far a star dims at the bottom of its twinkle, as a fraction of "
            "the ramp range (0 = constant brightness, 1 = fades to the darkest entry).",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"density": 0.0025, "twinkle_cycles": 5, "ramp": "star", "bright_fraction": 0.08},
        {"density": 0.006, "twinkle_cycles": 2, "twinkle_depth": 0.3, "region": (0, 0, 320, 90)},
        {"density": 0.001, "twinkle_cycles": 0, "bright_fraction": 0.3},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, Starfield.Params)
        self._check_ramps(sc, "ramp")
        if p.region is None:
            x0, y0, x1, y1 = 0, 0, sc.w, sc.h
        else:
            x0, y0, x1, y1 = (int(v) for v in p.region)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(sc.w, x1), min(sc.h, y1)
            if x1 <= x0 or y1 <= y0:
                raise EffectParamError(
                    f"{self.effect_name}: region {p.region} is empty inside {sc.w}x{sc.h}"
                )
        rw, rh = x1 - x0, y1 - y0
        area = rw * rh
        count = min(round(p.density * area), area)
        rng = sc.rng(self.name)
        cells = rng.choice(area, size=count, replace=False) if count > 0 else np.zeros(0, int)
        self.ys = (cells // rw + y0).astype(np.intp)
        self.xs = (cells % rw + x0).astype(np.intp)

        n_bright = round(p.bright_fraction * count)
        bright = np.zeros(count, dtype=np.bool_)
        bright[:n_bright] = True  # cells are already in random order
        tc = int(p.twinkle_cycles)
        choices = np.array([tc, max(tc // 2, 1), tc * 2] if tc > 0 else [0], dtype=np.int64)
        self.k = choices[rng.integers(0, len(choices), size=count)]
        self.offset = rng.integers(0, OFFSET_STEPS, size=count).astype(np.float64) / OFFSET_STEPS
        base = rng.uniform(0.6, 0.9, size=count).astype(np.float32)
        base[bright] = 1.0
        self.base = base

        self.cols = sc.palette.ramp(p.ramp)
        self.kmax = len(self.cols) - 1
        self.depth = np.float32(p.twinkle_depth)

        # plus-shaped arms of bright stars, clipped to the frame; map back to the star index
        b_idx = np.flatnonzero(bright)
        ay = np.concatenate([self.ys[b_idx] + dy for dy, _ in ARMS])
        ax = np.concatenate([self.xs[b_idx] + dx for _, dx in ARMS])
        src = np.concatenate([b_idx for _ in ARMS])
        ok = (ay >= 0) & (ay < sc.h) & (ax >= 0) & (ax < sc.w)
        self.arm_ys, self.arm_xs, self.arm_src = ay[ok], ax[ok], src[ok]

        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        if self.ys.size == 0:
            return buf
        # P.osc broadcasts an offset array although its annotation says float
        wave = np.asarray(
            P.osc(fc.phase, self.k, self.offset),
            dtype=np.float32,
        )
        level = self.base - self.depth * (np.float32(0.5) + np.float32(0.5) * wave)
        idx = np.clip(np.rint(level * self.kmax), 0, self.kmax).astype(np.intp)
        if self.arm_ys.size:
            arm_idx = np.maximum(idx[self.arm_src] - 1, 0)
            buf[self.arm_ys, self.arm_xs, :3] = self.cols[arm_idx]
            buf[self.arm_ys, self.arm_xs, 3] = 1.0
        buf[self.ys, self.xs, :3] = self.cols[idx]
        buf[self.ys, self.xs, 3] = 1.0
        return buf
