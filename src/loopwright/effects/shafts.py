"""``light_shafts`` — parallelogram god rays with banded intensity that pulse through the ramp
(ARCHITECTURE §7.7).

One integer-geometry stamp (rows × columns of an intensity value) is built in ``setup`` and
shared by every shaft; each shaft is a clipped blit of that stamp at its own column, with its
own pulse offset, length and sway. Intended for ``Blend.ADD`` or ``Blend.SCREEN``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from loopwright.effects import (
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

F32 = NDArray[np.float32]

#: Pulse / sway phase offsets are multiples of 1/OFFSET_STEPS so ``k·φ + offset`` is exact at φ=1.
OFFSET_STEPS = 1024
#: Brightness multiplier range of the pulse: 1.0 at the peak, PULSE_FLOOR at the trough.
PULSE_FLOOR = 0.45
#: Intensity multiplier at the far end of a shaft (linear fade along its length).
TAIL_FADE = 0.5


@register_effect(
    name="light_shafts",
    stacks={Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR, Stack.INTERIOR},
    tags={"light", "rays", "shafts", "underwater", "forest", "interior"},
    summary="Slanted light shafts with stepped (banded) intensity that pulse through the ramp "
    "entries and optionally sway sideways (use with ADD/SCREEN).",
)
class LightShafts(Effect):
    class Params(EffectParams):
        count: int = Field(
            4, ge=1, le=16, description="Number of shafts, spread evenly with jitter over x_range."
        )
        x_range: tuple[int, int] = Field(
            (0, 480),
            description="Columns [x0, x1) in base px where shaft tops are placed; may extend "
            "past the frame (shafts are clipped).",
        )
        angle_deg: float = Field(
            15.0,
            ge=-60.0,
            le=60.0,
            description="Slant from vertical in degrees; positive leans right going down.",
        )
        width_px: int = Field(10, ge=1, le=80, description="Horizontal width of a shaft, base px.")
        length_px: int = Field(
            120,
            ge=4,
            le=1024,
            description="Length in rows from y_top; individual shafts get 70–100 % of it.",
        )
        pulse_cycles: IntCycles = Field(
            2,
            description="Integer brightness pulses per loop; each shaft has its own phase "
            "offset. 0 = constant.",
        )
        ramp: RampName = Field(
            "shaft",
            description="Palette ramp, dark → light; the top ``steps`` entries color the "
            "intensity levels (lightest at the shaft center / pulse peak).",
        )
        steps: int = Field(
            3,
            ge=1,
            le=6,
            description="Number of intensity bands across the shaft (edge darkest, center "
            "brightest); the pulse and the tail fade step through the same levels.",
        )
        strength: float = Field(
            0.5,
            ge=0.0,
            le=1.0,
            description="Alpha of the brightest level; level l gets strength·l/steps.",
        )
        y_top: int = Field(0, ge=0, description="Row where the shafts start, base px.")
        sway_px: int = Field(
            0,
            ge=0,
            le=16,
            description="Sideways sway amplitude in whole px (each shaft shifts left/right by "
            "up to this much). 0 = still.",
        )
        sway_cycles: IntCycles = Field(1, description="Integer sway cycles per loop.")

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"count": 4, "x_range": (80, 400), "angle_deg": 15, "width_px": 10, "length_px": 140},
        {
            "count": 6,
            "x_range": (0, 480),
            "angle_deg": -25,
            "width_px": 16,
            "length_px": 200,
            "steps": 4,
            "strength": 0.35,
            "sway_px": 3,
            "sway_cycles": 2,
        },
        {"count": 2, "x_range": (120, 360), "angle_deg": 0, "width_px": 24, "pulse_cycles": 1},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, LightShafts.Params)
        self._check_ramps(sc, "ramp")
        xa, xb = int(p.x_range[0]), int(p.x_range[1])
        if xb <= xa:
            raise EffectParamError(f"{self.effect_name}: x_range {p.x_range} must have x1 > x0")
        cols = sc.palette.ramp(p.ramp)
        k = len(cols)
        steps = int(p.steps)
        self.steps = steps
        self.level_cols = np.stack(
            [np.zeros(3, np.float32)]
            + [cols[max(k - 1 - (steps - lvl), 0)] for lvl in range(1, steps + 1)]
        ).astype(np.float32)  # (steps+1, 3)
        self.level_alpha = (
            np.float32(p.strength) * np.arange(steps + 1, dtype=np.float32) / np.float32(steps)
        )

        # stamp: (length, width + |skew|) intensity in (0, 1]; 0 outside the parallelogram
        length, width = int(p.length_px), int(p.width_px)
        tan_a = float(np.tan(np.radians(float(p.angle_deg))))
        j = np.arange(length, dtype=np.float64)
        # integer column offset per row (epsilon guards floor() against tan() rounding)
        skew = np.asarray(P.step(j * tan_a + 1e-6), dtype=np.int64)
        smin, smax = int(skew.min()), int(skew.max())
        self.stamp_x0 = smin  # stamp column 0 sits at shaft x + smin
        sw = width + (smax - smin)
        c = np.arange(width, dtype=np.int64)
        edge = np.minimum(c, width - 1 - c)  # distance from the nearer edge
        half = (width + 1) // 2
        band = edge * steps // half  # 0 (edge) .. steps-1 (center)
        across = (band + 1).astype(np.float32) / np.float32(steps)  # (width,)
        along = (1.0 - (1.0 - TAIL_FADE) * j / length).astype(np.float32)  # (length,)
        stamp = np.zeros((length, sw), dtype=np.float32)
        cols_idx = (skew - smin)[:, None] + c[None, :]  # (length, width)
        rows_idx = np.arange(length)[:, None]
        stamp[rows_idx, cols_idx] = along[:, None] * across[None, :]
        self.stamp = stamp

        rng = sc.rng(self.name)
        n = int(p.count)
        slot = (xb - xa) / n
        jitter = rng.uniform(0.0, 1.0, size=n)
        self.xs = np.asarray(P.step(xa + (np.arange(n) + jitter) * slot), dtype=np.int64)
        self.lengths = np.maximum(
            (length * rng.uniform(0.7, 1.0, size=n)).astype(np.int64), min(length, 4)
        )
        self.pulse_off = rng.integers(0, OFFSET_STEPS, size=n).astype(np.float64) / OFFSET_STEPS
        self.sway_off = rng.integers(0, OFFSET_STEPS, size=n).astype(np.float64) / OFFSET_STEPS
        self.y_top = int(p.y_top)
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.lvl = np.zeros((sc.h, sc.w), dtype=np.int32)

    # -- pure per-frame helpers ------------------------------------------------------------
    def pulse(self, fc: FrameCtx) -> F32:
        """(count,) brightness multiplier in [PULSE_FLOOR, 1] per shaft."""
        p = self.params
        assert isinstance(p, LightShafts.Params)
        if p.pulse_cycles == 0:
            return np.ones(len(self.xs), dtype=np.float32)
        wave = np.asarray(P.osc(fc.phase, int(p.pulse_cycles), self.pulse_off), dtype=np.float32)
        return (PULSE_FLOOR + (1.0 - PULSE_FLOOR) * (0.5 + 0.5 * wave)).astype(np.float32)

    def sway(self, fc: FrameCtx) -> NDArray[np.int64]:
        """(count,) integer column offset per shaft."""
        p = self.params
        assert isinstance(p, LightShafts.Params)
        if p.sway_px == 0 or p.sway_cycles == 0:
            return np.zeros(len(self.xs), dtype=np.int64)
        wave = np.asarray(P.osc(fc.phase, int(p.sway_cycles), self.sway_off), dtype=np.float64)
        return np.asarray(P.step(wave * int(p.sway_px)), dtype=np.int64)

    def shaft_x(self, fc: FrameCtx) -> NDArray[np.int64]:
        """(count,) column of each shaft's top-left (before the stamp's skew offset)."""
        return self.xs + self.sway(fc)

    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        lvl = self.lvl
        lvl[:] = 0
        h, w = lvl.shape
        pulse = self.pulse(fc)
        xs = self.shaft_x(fc)
        steps = self.steps
        for i in range(len(xs)):
            st = self.stamp[: self.lengths[i]]
            x0 = int(xs[i]) + self.stamp_x0
            y0 = self.y_top
            sx0, sy0 = max(0, -x0), max(0, -y0)
            sx1 = min(st.shape[1], w - x0)
            sy1 = min(st.shape[0], h - y0)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            sub = st[sy0:sy1, sx0:sx1]
            li = np.ceil(sub * pulse[i] * steps - 1e-6).astype(np.int32)  # 0 outside, 1..steps
            dst = lvl[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
            np.maximum(dst, li, out=dst)
        buf[..., :3] = self.level_cols[lvl]
        buf[..., 3] = self.level_alpha[lvl]
        return buf
