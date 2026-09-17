"""``rain_streaks`` — periodic 1-px rain streaks in depth layers (ARCHITECTURE §7.7).

Each streak head travels the region height ``k`` times per loop (integer, per layer) along a
fixed slanted direction; the head position is stepped once per axis and wrapped inside the
region, and the streak stamp (a precomputed 1-px line) is wrapped with it so the flow is
continuous across the region's top and bottom edges.  Farther layers are slower, shorter and
one ramp entry darker.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from loopwright.effects import (
    BBox,
    Effect,
    EffectParams,
    IntCycles,
    RampName,
    register_effect,
)
from loopwright.effects.particles import clip_region, grid_offsets
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack


def streak_stamp(length_px: int, angle_deg: float) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """(dys, dxs) of a 1-px line of ``length_px`` pixels trailing *behind* the head (upwards)."""
    th = np.deg2rad(angle_deg)
    i = np.arange(max(1, int(length_px)), dtype=np.float64)
    dy = -np.rint(i * np.cos(th)).astype(np.int64)
    dx = -np.rint(i * np.sin(th)).astype(np.int64)
    pts = np.unique(np.stack([dy, dx], 1), axis=0)
    return pts[:, 0].copy(), pts[:, 1].copy()


@register_effect(
    name="rain_streaks",
    stacks={Stack.EXTERIOR_NEAR},
    tags={"weather", "rain", "micro"},
    summary="Slanted 1-px rain streaks falling in depth layers with integer traversals per loop.",
)
class RainStreaks(Effect):
    class Params(EffectParams):
        density: float = Field(
            0.004,
            ge=0.0,
            le=0.05,
            description="Streaks per pixel of the region (0.001 sparse drizzle … 0.01 heavy).",
        )
        angle_deg: float = Field(
            12.0,
            ge=-45.0,
            le=45.0,
            description="Streak angle from vertical in degrees; positive slants the fall "
            "towards +x (right).",
        )
        speed_cycles: IntCycles = Field(
            24,
            description="Region-height traversals per loop of the nearest layer (integer); "
            "farther layers use proportionally fewer (rounded, ≥ 1). 0 = frozen streaks.",
        )
        length_px: int = Field(
            6, ge=1, le=32, description="Streak length in base px for the nearest layer."
        )
        ramp: RampName = Field(
            "rain", description="Palette ramp; the nearest layer uses entry color_index."
        )
        color_index: int = Field(
            -1,
            description="Ramp entry of the nearest layer (negative counts from the light "
            "end); each farther layer is one entry darker (clamped at entry 0).",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box the rain fills and wraps inside "
            "(half-open); None = whole frame.",
        )
        layers: int = Field(
            2,
            ge=1,
            le=3,
            description="Depth layers (1..3); streaks are spread evenly across them.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"density": 0.004, "angle_deg": 12, "speed_cycles": 24, "length_px": 6, "layers": 2},
        {"density": 0.002, "angle_deg": 20, "speed_cycles": 16, "length_px": 4, "layers": 3},
        {"density": 0.008, "angle_deg": 0, "speed_cycles": 36, "length_px": 8, "layers": 1},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, RainStreaks.Params)
        self._check_ramps(sc, "ramp")
        self.x0, self.y0, self.x1, self.y1 = clip_region(sc, p.region, self.effect_name)
        self.rw, self.rh = self.x1 - self.x0, self.y1 - self.y0
        rng = sc.rng(self.name)
        count = round(p.density * self.rw * self.rh)
        L = int(p.layers)
        cols = sc.palette.ramp(p.ramp)
        near = int(p.color_index) % len(cols)
        self.cols = cols
        tan = float(np.tan(np.deg2rad(p.angle_deg)))
        # per streak: layer (round-robin), head start, phase offset
        layer = np.arange(count) % L
        self.base_x = rng.integers(0, self.rw, size=count).astype(np.float64)
        self.base_y = rng.integers(0, self.rh, size=count).astype(np.float64)
        self.off = grid_offsets(rng, count)
        # per layer: integer cycles, stamp, color index (layer L-1 = nearest)
        self.groups: list[
            tuple[NDArray[np.intp], int, NDArray[np.int64], NDArray[np.int64], int]
        ] = []
        self.k = np.zeros(count, dtype=np.int64)  # region-height traversals per loop
        self.kx = np.zeros(count, dtype=np.int64)  # region-width traversals per loop (signed)
        for lyr in range(L):
            depth = L - 1 - lyr  # 0 = nearest
            k = max(1, round(int(p.speed_cycles) * (lyr + 1) / L)) if p.speed_cycles > 0 else 0
            length = max(1, round(int(p.length_px) * (lyr + 1) / L))
            dys, dxs = streak_stamp(length, float(p.angle_deg))
            sel = np.flatnonzero(layer == lyr).astype(np.intp)
            self.groups.append((sel, k, dys, dxs, max(0, near - depth)))
            self.k[sel] = k
            # the per-loop displacement must be a whole number of region widths so the flow
            # closes on the region torus (I2): quantize the motion angle, keep the stamp angle
            self.kx[sel] = round(k * self.rh * tan / self.rw)
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def heads(self, fc: FrameCtx) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Integer head positions (xs, ys) of every streak, region-relative."""
        ty = np.asarray(P.saw(fc.phase, self.k, self.off), dtype=np.float64)
        tx = np.asarray(P.saw(fc.phase, np.abs(self.kx), self.off), dtype=np.float64)
        ys = np.mod(np.asarray(P.step(self.base_y + ty * self.rh)), self.rh)
        xs = np.mod(np.asarray(P.step(self.base_x + np.sign(self.kx) * tx * self.rw)), self.rw)
        return xs, ys

    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        if self.k.size == 0:
            return buf
        xs, ys = self.heads(fc)
        for sel, _k, dys, dxs, ci in self.groups:
            if sel.size == 0:
                continue
            yy = np.mod(ys[sel][:, None] + dys[None, :], self.rh).ravel() + self.y0
            xx = np.mod(xs[sel][:, None] + dxs[None, :], self.rw).ravel() + self.x0
            buf[yy, xx, :3] = self.cols[ci]
            buf[yy, xx, 3] = 1.0
        return buf
