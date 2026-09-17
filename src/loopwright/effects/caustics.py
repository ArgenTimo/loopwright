"""``caustics`` — periodic underwater light network from a looped noise volume (ARCHITECTURE
§7.7).

The bright network is the set of ridges of a spatio-temporal noise field (pixels whose value
is close to the volume median), split into ``steps`` stepped alpha levels; the field drifts
diagonally by ``P.scroll`` with an integer number of tile wraps per loop. Intended for
``Blend.ADD`` or ``Blend.SCREEN`` over a water / sea-floor layer.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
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

#: Fraction of pixels lit by the full network (all levels together), before ``strength``.
COVERAGE = 0.22


@register_effect(
    name="caustics",
    stacks={Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR, Stack.INTERIOR},
    tags={"water", "underwater", "light", "caustic", "texture"},
    summary="Periodic caustic light network: stepped-alpha ridges of a looped noise field "
    "drifting an integer number of tiles per loop (use with ADD/SCREEN).",
)
class Caustics(Effect):
    """``setup`` builds the noise volume, the ridge thresholds (from the volume's own value
    distribution so coverage is stable across seeds) and the region mask; ``draw`` samples the
    volume once, measures the distance to the median ridge and buckets it into levels."""

    class Params(EffectParams):
        scale: float = Field(
            1.0,
            ge=0.25,
            le=4.0,
            description="Size of one noise tile in frame widths (1.0 = the pattern repeats "
            "every frame width; 0.5 = twice as fine, 2.0 = broad slow cells).",
        )
        cycles: IntCycles = Field(
            2,
            description="Drift: integer number of tile widths the network scrolls per loop "
            "(diagonally, right and down). 0 = no drift, the network only shimmers in place.",
        )
        strength: float = Field(
            0.5,
            ge=0.0,
            le=1.0,
            description="Alpha of the brightest level; lower levels are strength·(level/steps).",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box to draw in (half-open); None = whole frame. "
            "Everything outside is transparent.",
        )
        ramp: RampName = Field(
            "caustic",
            description="Palette ramp, dark → light; the top ``steps`` entries color the "
            "levels (lightest entry on the ridge center).",
        )
        steps: int = Field(
            3,
            ge=1,
            le=6,
            description="Number of stepped intensity levels across a ridge (1 = flat lines).",
        )
        octaves: int = Field(
            2,
            ge=1,
            le=4,
            description="Noise octaves: 1 = smooth wide cells, 3–4 = finer, busier network.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"scale": 1.0, "cycles": 2, "strength": 0.5, "steps": 3},
        {"scale": 0.5, "cycles": 1, "strength": 0.35, "steps": 2, "octaves": 3},
        {"scale": 2.0, "cycles": 0, "strength": 0.6, "region": (60, 20, 420, 200)},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, Caustics.Params)
        self._check_ramps(sc, "ramp")
        if p.region is None:
            x0, y0, x1, y1 = 0, 0, sc.w, sc.h
        else:
            x0, y0, x1, y1 = (int(v) for v in p.region)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(sc.w, x1), min(sc.h, y1)
            if x1 <= x0 or y1 <= y0:
                raise EffectParamError(
                    f"{self.effect_name}: region {p.region} is empty inside {sc.w}x{sc.h}"
                )
        self.box = (x0, y0, x1, y1)
        # exact integer tile period so P.scroll wraps seamlessly
        self.period = max(4, round(sc.w * float(p.scale)))
        self.scale_eff = self.period / sc.w
        self.field = P.loop_noise_field(
            sc, self.name, grid=(48, 48), t_slices=48, octaves=int(p.octaves), persistence=0.55
        )
        vol = self.field.volume
        self.center = np.float32(np.median(vol))
        dist = np.abs(vol - self.center)
        steps = int(p.steps)
        # level j (1..steps) covers the ridge band |n - median| < thresholds[j-1], nested
        fr = [COVERAGE * (steps - j) / steps for j in range(steps)]  # widest first
        self.thresholds = np.array([np.percentile(dist, 100.0 * f) for f in fr], dtype=np.float32)
        cols = sc.palette.ramp(p.ramp)
        k = len(cols)
        # level 1..steps → ramp entry (top ``steps`` entries, clamped to entry 0)
        self.level_cols = np.stack(
            [np.zeros(3, np.float32)]
            + [cols[max(k - 1 - (steps - lvl), 0)] for lvl in range(1, steps + 1)]
        ).astype(np.float32)  # (steps+1, 3), row 0 = transparent black
        self.level_alpha = (
            np.float32(p.strength) * np.arange(steps + 1, dtype=np.float32) / np.float32(steps)
        )
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def drift(self, fc: FrameCtx) -> tuple[int, int]:
        """Integer (dx, dy) tile offset for this frame; (0, 0) at φ=0 and φ=1."""
        p = self.params
        assert isinstance(p, Caustics.Params)
        dx = P.scroll(fc.phase, self.period, int(p.cycles))
        return dx, dx // 2

    def levels(self, fc: FrameCtx) -> NDArray[np.int32]:
        """(H, W) int32 level per pixel (0 = dark, ``steps`` = ridge center), whole frame."""
        n = self.field.sample(fc, scale=self.scale_eff, offset_px=self.drift(fc))
        dist = np.abs(n - self.center)
        lvl = np.zeros(n.shape, dtype=np.int32)
        for t in self.thresholds:
            lvl += dist < t
        return lvl

    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        x0, y0, x1, y1 = self.box
        lvl = self.levels(fc)[y0:y1, x0:x1]
        region = buf[y0:y1, x0:x1]
        region[..., :3] = self.level_cols[lvl]
        region[..., 3] = self.level_alpha[lvl]
        return buf
