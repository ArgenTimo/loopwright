"""``fog_band`` — drifting fog band from a looped spatio-temporal noise field (ARCHITECTURE §7.7).

The noise volume is periodic in time and space (``P.loop_noise_field``); the horizontal drift is
a ``P.scroll`` over the field's pixel period so the band closes exactly at φ=1.  Only the rows of
the band are sampled.  Alpha is quantized to ``steps`` levels and colors are exact ramp entries.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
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

GRID = (34, 60)
T_SLICES = 48


@register_effect(
    name="fog_band",
    stacks={Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR},
    tags={"weather", "fog", "mist", "atmosphere"},
    summary="Periodic drifting fog band from a looped noise field, with stepped alpha levels.",
)
class FogBand(Effect):
    class Params(EffectParams):
        y_range: tuple[int, int] = Field(
            (150, 230), description="Top and bottom row of the band, base px (half-open)."
        )
        density: float = Field(
            0.5, ge=0.0, le=1.0, description="Max opacity inside the band (0..1)."
        )
        drift_cycles: IntCycles = Field(
            1, description="Horizontal drift cycles per loop (integer); 0 = billowing in place."
        )
        ramp: RampName = Field(
            "fog", description="Palette ramp; brighter entries are used for denser fog."
        )
        scale: float = Field(
            1.0,
            ge=0.25,
            le=4.0,
            description="Size of the fog blobs: frame widths per noise tile (2.0 = twice as "
            "large and smoother, 0.5 = finer wisps).",
        )
        steps: int = Field(
            3, ge=1, le=8, description="Number of stepped alpha levels between 0 and density."
        )
        octaves: int = Field(3, ge=1, le=5, description="Noise octaves (more = more detail).")

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"density": 0.35, "drift_cycles": 1},
        {"y_range": (60, 120), "drift_cycles": 2, "scale": 0.5, "steps": 2},
        {"y_range": (120, 180), "density": 0.6, "drift_cycles": 0, "scale": 2.0, "octaves": 2},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, FogBand.Params)
        self._check_ramps(sc, "ramp")
        y0, y1 = int(p.y_range[0]), int(p.y_range[1])
        y0, y1 = max(0, y0), min(sc.h, y1)
        if y1 - y0 < 2:
            raise EffectParamError(
                f"{self.effect_name}: y_range {p.y_range} needs ≥ 2 rows inside height {sc.h}"
            )
        self.y0, self.y1 = y0, y1
        self.field = P.loop_noise_field(
            sc, self.name, grid=GRID, t_slices=T_SLICES, octaves=int(p.octaves)
        )
        # the field repeats every w·scale px horizontally; make that an integer period so the
        # scroll offset returns exactly to 0 at φ=1 (I2)
        self.period_px = max(GRID[1], round(sc.w * float(p.scale)))
        self.scale_eff = self.period_px / sc.w
        prof = np.sin(np.linspace(0, np.pi, y1 - y0, dtype=np.float32))
        self.vprof = prof[:, None]
        self.cols = sc.palette.ramp(p.ramp)
        self.density = np.float32(p.density)
        self.steps = int(p.steps)
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def draw(self, fc: FrameCtx) -> RGBA:
        p = self.params
        assert isinstance(p, FogBand.Params)
        buf = self.buf
        buf[:] = 0.0
        dx = P.scroll(fc.phase, self.period_px, int(p.drift_cycles))
        band = FrameCtx(fc.frame, fc.n, fc.fps, fc.phase, fc.w, self.y1 - self.y0)
        n = self.field.sample(band, scale=self.scale_eff, offset_px=(dx, self.y0))
        # stepped alpha: k/steps · density, k = 0..steps
        lvl = np.clip(np.rint(n * self.vprof * self.steps), 0, self.steps).astype(np.int32)
        k = len(self.cols)
        idx = np.minimum((lvl * k) // (self.steps + 1), k - 1)
        sub = buf[self.y0 : self.y1]
        alpha = lvl.astype(np.float32) * (self.density / np.float32(self.steps))
        sub[..., :3] = self.cols[idx]
        sub[..., 3] = alpha
        sub[..., :3][alpha == 0] = 0.0
        return buf
