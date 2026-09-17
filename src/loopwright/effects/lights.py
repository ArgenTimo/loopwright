"""``point_lights`` — small lights with integer-cycle flicker or blink (ARCHITECTURE §7.7).

Lights may be attached to a ``silhouette_band`` sibling: they are placed just below its surface
in the band's tile space and follow ``scroll_offset(fc)`` every frame, so they stay glued to the
landscape while it scrolls and wrap with the band's tile.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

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
from loopwright.effects.silhouette import SilhouetteBand
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack

I64 = NDArray[np.int64]
OFFSET_STEPS = 1024  # phase offsets are multiples of 1/1024 so k·φ + off is exact at φ=1 (I2)
BLINK_DUTY = 0.6
RING_ALPHA = (0.5, 0.25)


def _ring_offsets(size: int, ring: int) -> list[tuple[int, int]]:
    """Pixel offsets at Manhattan distance ``ring`` around a ``size``×``size`` light."""
    core = {(dy, dx) for dy in range(size) for dx in range(size)}
    if ring == 0:
        return sorted(core)
    inner = {
        (y + dy, x + dx)
        for (y, x) in core
        for dy in range(-ring + 1, ring)
        for dx in range(-ring + 1, ring)
        if abs(dy) + abs(dx) < ring
    }
    outer = {
        (y + dy, x + dx)
        for (y, x) in core
        for dy in range(-ring, ring + 1)
        for dx in range(-ring, ring + 1)
        if abs(dy) + abs(dx) <= ring
    }
    return sorted(outer - inner)


@register_effect(
    name="point_lights",
    stacks={Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR, Stack.INTERIOR},
    tags={"lights", "city", "micro", "flicker", "windows"},
    summary="Sparse 1–2 px lights with slow integer-cycle flicker or on/off blink; optionally "
    "attached to a silhouette_band so they ride its surface and scroll with it.",
)
class PointLights(Effect):
    class Params(EffectParams):
        count: int = Field(12, ge=0, le=2000, description="Number of lights.")
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box (half-open) to scatter lights in; None = whole "
            "frame. When attach_to is set only the y-range is used (x comes from the band).",
        )
        ramp: RampName = Field(
            "city",
            description="Palette ramp for the lights, dark to light; flicker steps through its "
            "entries, glow rings use darker entries.",
        )
        flicker_cycles: IntCycles = Field(
            6,
            description="Base flicker rate in integer cycles per loop; each light uses 1×, 2× or "
            "3× this with a random phase offset. 0 = steady (no flicker, no blink).",
        )
        blink_fraction: float = Field(
            0.2,
            ge=0.0,
            le=1.0,
            description="Share of lights that switch fully on/off (60 % duty) instead of "
            "flickering through the ramp.",
        )
        size: Literal[1, 2] = Field(1, description="Light size in base px (1×1 or 2×2).")
        glow_rings: int = Field(
            0,
            ge=0,
            le=2,
            description="Stepped glow rings around each light (0–2), each one ramp entry darker "
            "and at half the previous alpha.",
        )
        attach_to: str | None = Field(
            None,
            description="Name of a silhouette_band layer in the same scene. Lights are placed "
            "1..depth_px rows below its surface, scroll with it and wrap with its tile. None = "
            "free placement inside region.",
        )
        depth_px: int = Field(
            4,
            ge=1,
            le=64,
            description="When attached: maximum depth below the band surface (rows) a light "
            "may sit; each light picks 1..depth_px.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"count": 24, "region": (0, 100, 480, 150), "flicker_cycles": 6, "blink_fraction": 0.2},
        {"count": 8, "size": 2, "glow_rings": 2, "flicker_cycles": 3, "blink_fraction": 0.0},
        {"count": 40, "flicker_cycles": 0, "region": (40, 120, 440, 160)},
    ]

    # --------------------------------------------------------------------------- setup
    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, PointLights.Params)
        self._check_ramps(sc, "ramp")
        self.cols = sc.palette.ramp(p.ramp)
        self.kmax = len(self.cols) - 1
        rng = sc.rng(self.name)
        count = int(p.count)

        if p.region is None:
            x0, y0, x1, y1 = 0, 0, sc.w, sc.h
        else:
            x0, y0, x1, y1 = (int(v) for v in p.region)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(sc.w, x1), min(sc.h, y1)
            if x1 <= x0 or y1 <= y0:
                raise EffectParamError(
                    f"{self.effect_name}: region {p.region} is empty inside {sc.w}x{sc.h}"
                )

        self.band: SilhouetteBand | None = None
        if p.attach_to is not None:
            try:
                band = self.sibling(p.attach_to)
            except KeyError as e:
                raise EffectParamError(f"{self.effect_name}: attach_to: {e}") from None
            if not isinstance(band, SilhouetteBand):
                raise EffectParamError(
                    f"{self.effect_name}: attach_to={p.attach_to!r} is not a silhouette_band "
                    f"(got {type(band).__name__})"
                )
            if not hasattr(band, "surface"):
                # Sibling listed after us: its setup is deterministic and idempotent, so
                # running it early yields exactly the state setup_items will build later.
                band.setup(sc)
            self.band = band
            tile = band.tile_w
            self.tx = rng.integers(0, tile, size=count).astype(np.int64)
            depth = rng.integers(1, int(p.depth_px) + 1, size=count)
            self.ys = band.height_at(self.tx, 0) + depth
            keep = (self.ys >= y0) & (self.ys < y1)
            self.tx, self.ys = self.tx[keep], self.ys[keep]
            count = int(self.tx.size)
            self.reps = int(np.ceil(sc.w / tile)) + 1
            self.xs = np.zeros(0, dtype=np.int64)
        else:
            self.xs = rng.integers(x0, x1, size=count).astype(np.int64)
            self.ys = rng.integers(y0, y1, size=count).astype(np.int64)
            self.tx = np.zeros(0, dtype=np.int64)
            self.reps = 1

        fcyc = int(p.flicker_cycles)
        self.k = fcyc * rng.integers(1, 4, size=count)
        self.offset = rng.integers(0, OFFSET_STEPS, size=count).astype(np.float64) / OFFSET_STEPS
        self.blink = rng.random(count) < p.blink_fraction
        self.flicker = fcyc > 0

        size = int(p.size)
        self.rings = [
            (np.array(_ring_offsets(size, r), dtype=np.int64), r)
            for r in range(int(p.glow_rings), -1, -1)
        ]
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    # ---------------------------------------------------------------------------- draw
    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        n = int(self.ys.size)
        if n == 0:
            return buf
        if self.flicker:
            level = 0.5 + 0.5 * np.asarray(P.osc(fc.phase, self.k, self.offset), dtype=np.float32)
            on = np.where(self.blink, P.saw(fc.phase, self.k, self.offset) < BLINK_DUTY, True)
            idx = np.clip(np.rint(level * self.kmax), 0, self.kmax).astype(np.int64)
            idx = np.where(self.blink, self.kmax, idx)
        else:
            on = np.ones(n, dtype=np.bool_)
            idx = np.full(n, self.kmax, dtype=np.int64)

        if self.band is not None:
            d = self.band.scroll_offset(fc)
            base_x = (self.tx - d) % self.band.tile_w
            reps = np.arange(self.reps, dtype=np.int64) * self.band.tile_w
            xs = (base_x[:, None] + reps[None, :]).ravel()
            ys = np.repeat(self.ys, self.reps)
            on = np.repeat(on, self.reps)
            idx = np.repeat(idx, self.reps)
        else:
            xs, ys = self.xs, self.ys

        xs, ys, idx = xs[on], ys[on], idx[on]
        h, w = fc.h, fc.w
        for offs, r in self.rings:  # outermost ring first, core last (overwrites)
            yy = (ys[:, None] + offs[None, :, 0]).ravel()
            xx = (xs[:, None] + offs[None, :, 1]).ravel()
            ci = np.repeat(np.maximum(idx - r, 0), offs.shape[0])
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            yy, xx, ci = yy[ok], xx[ok], ci[ok]
            buf[yy, xx, :3] = self.cols[ci]
            buf[yy, xx, 3] = 1.0 if r == 0 else RING_ALPHA[r - 1]
        return buf
