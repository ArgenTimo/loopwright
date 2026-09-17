"""``particles`` — generic periodic particles (ARCHITECTURE §7.7).

Every particle position is a closed-form function of ``fc.phase`` with integer cycles per loop
(I2): drift / rise / fall use ``P.saw`` traversals of the region, orbit uses ``P.osc`` circles,
wander uses per-particle sums of integer harmonics.  Float positions are ``P.step``ped once per
axis so slow particles advance monotonically without pixel shimmer.  All randomness is drawn in
``setup`` (I3); ``draw`` only evaluates the periodic functions and scatters exact ramp entries.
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
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack

#: Phase offsets are multiples of 1/OFFSET_STEPS so ``k·φ + offset`` is exact at φ=1 (I2).
OFFSET_STEPS = 1024
#: Harmonics used for the wander noise (per particle, per axis).
WANDER_HARMONICS = 4

Kind = Literal["drift", "rise", "fall", "orbit", "wander"]
Offsets = tuple[NDArray[np.int64], NDArray[np.int64]]  # (dys, dxs)

#: Core stamp offsets (dy, dx) per size: 1 px, 2×2 block, 3×3 plus.
STAMPS: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((0, 0),),
    2: ((0, 0), (0, 1), (1, 0), (1, 1)),
    3: ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)),
}


def clip_region(sc: SceneCtx, region: BBox | None, effect: str) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` of ``region`` clipped to the frame; raises when empty."""
    if region is None:
        return 0, 0, sc.w, sc.h
    x0, y0, x1, y1 = (int(v) for v in region)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(sc.w, x1), min(sc.h, y1)
    if x1 <= x0 or y1 <= y0:
        raise EffectParamError(f"{effect}: region {region} is empty inside {sc.w}x{sc.h}")
    return x0, y0, x1, y1


def ring_offsets(core: tuple[tuple[int, int], ...], rings: int) -> list[Offsets]:
    """Manhattan-distance rings 1..rings around the ``core`` stamp, as (dys, dxs) arrays."""
    core_a = np.array(core, dtype=np.int64)
    reach = int(np.abs(core_a).max()) + rings
    grid = np.mgrid[-reach : reach + 1, -reach : reach + 1].reshape(2, -1).T
    d = np.abs(grid[:, None, :] - core_a[None, :, :]).sum(-1).min(1)
    out: list[Offsets] = []
    for k in range(1, rings + 1):
        sel = grid[d == k]
        out.append((sel[:, 0].copy(), sel[:, 1].copy()))
    return out


def grid_offsets(rng: np.random.Generator, size: int | tuple[int, ...]) -> NDArray[np.float64]:
    """Random phase offsets on the 1/OFFSET_STEPS grid (exact at φ=1)."""
    return rng.integers(0, OFFSET_STEPS, size=size).astype(np.float64) / OFFSET_STEPS


@register_effect(
    name="particles",
    stacks={
        Stack.EXTERIOR_FAR,
        Stack.EXTERIOR_MID,
        Stack.EXTERIOR_NEAR,
        Stack.GLASS,
        Stack.INTERIOR,
    },
    tags={"particles", "micro", "weather", "fireflies", "snow", "bubbles", "plankton", "dust"},
    summary="Generic periodic particles: drifting, rising, falling, orbiting or wandering "
    "points with optional sway, twinkle and stepped glow rings.",
)
class Particles(Effect):
    class Params(EffectParams):
        kind: Kind = Field(
            "drift",
            description="Motion kind. drift = horizontal (rightwards) with vertical sway; "
            "rise = upwards with horizontal sway (bubbles); fall = downwards with horizontal "
            "sway (snow); orbit = small circles around fixed random centers; wander = smooth "
            "2-D noise drift around a home position (dust, spores).",
        )
        count: int = Field(
            40, ge=1, le=1000, description="Number of particles inside the region (1..1000)."
        )
        speed_cycles: IntCycles = Field(
            1,
            description="drift/rise/fall: full traversals of the region per loop (integer). "
            "Each particle uses an integer multiple 1..speed_spread of this. orbit: circles "
            "per loop. wander: base harmonic of the noise drift. 0 = static positions.",
        )
        speed_spread: int = Field(
            2,
            ge=1,
            le=8,
            description="Per-particle speed multiples are drawn from 1..speed_spread "
            "(integers), giving depth variety. 1 = all particles at the same speed.",
        )
        size: Literal[1, 2, 3] = Field(
            1, description="Particle stamp: 1 = single pixel, 2 = 2×2 block, 3 = 3×3 plus."
        )
        glow_rings: int = Field(
            0,
            ge=0,
            le=2,
            description="Stepped concentric glow rings (0..2) around each particle, each one "
            "ramp entry darker than the core (no blur).",
        )
        ramp: RampName = Field(
            "star",
            description="Palette ramp, dark → light. Core uses the lightest entry (or the "
            "twinkle level), glow rings step down the ramp.",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box the particles live in and wrap inside "
            "(half-open); None = whole frame.",
        )
        wobble_px: int = Field(
            2,
            ge=0,
            le=16,
            description="Lateral sway amplitude in base px (drift: vertical; rise/fall: "
            "horizontal). 0 = straight paths. Ignored for orbit/wander.",
        )
        wobble_cycles: IntCycles = Field(
            3, description="Sway cycles per loop (integer); each particle has a random phase."
        )
        twinkle_cycles: IntCycles = Field(
            0,
            description="Brightness cycles per loop (integer). Each particle steps through "
            "the ramp entries and is briefly invisible at the trough (fireflies). 0 = "
            "constant brightness.",
        )
        orbit_radius_px: int = Field(
            6,
            ge=1,
            le=64,
            description="orbit only: maximum circle radius in base px (each particle draws "
            "a radius between 2 px and this).",
        )
        wander_px: int = Field(
            12,
            ge=1,
            le=128,
            description="wander only: maximum excursion from the home position in base px.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {  # fireflies
            "kind": "drift",
            "count": 24,
            "speed_cycles": 1,
            "speed_spread": 2,
            "twinkle_cycles": 3,
            "glow_rings": 1,
            "wobble_px": 3,
            "wobble_cycles": 2,
            "ramp": "star",
        },
        {  # snow
            "kind": "fall",
            "count": 120,
            "speed_cycles": 2,
            "speed_spread": 3,
            "wobble_px": 2,
            "wobble_cycles": 4,
            "ramp": "star",
        },
        {  # bubbles
            "kind": "rise",
            "count": 30,
            "size": 2,
            "speed_cycles": 1,
            "speed_spread": 2,
            "wobble_px": 2,
            "wobble_cycles": 3,
        },
        {  # plankton
            "kind": "drift",
            "count": 60,
            "speed_cycles": 1,
            "speed_spread": 1,
            "glow_rings": 1,
            "wobble_px": 1,
            "wobble_cycles": 2,
        },
        {  # dust
            "kind": "wander",
            "count": 50,
            "speed_cycles": 1,
            "wander_px": 10,
        },
    ]

    # ------------------------------------------------------------------------------ setup
    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, Particles.Params)
        self._check_ramps(sc, "ramp")
        self.x0, self.y0, self.x1, self.y1 = clip_region(sc, p.region, self.effect_name)
        self.rw, self.rh = self.x1 - self.x0, self.y1 - self.y0
        rng = sc.rng(self.name)
        n = int(p.count)
        self.n = n
        k = int(p.speed_cycles)
        # integer speed multiples 1..spread → integer cycles per particle (I2)
        self.k = k * rng.integers(1, int(p.speed_spread) + 1, size=n)
        self.k_wobble = np.full(n, int(p.wobble_cycles), dtype=np.int64)
        self.off_main = grid_offsets(rng, n)
        self.off_wobble = grid_offsets(rng, n)
        self.base_x = rng.integers(0, self.rw, size=n).astype(np.float64)
        self.base_y = rng.integers(0, self.rh, size=n).astype(np.float64)
        self.wobble = float(p.wobble_px)

        if p.kind == "orbit":
            # centers are inset by the radius so circles never wrap across the region edge
            r_max = max(1, min(int(p.orbit_radius_px), (self.rw - 1) // 2, (self.rh - 1) // 2))
            self.radius = rng.integers(min(2, r_max), r_max + 1, size=n).astype(np.float64)
            self.spin = rng.choice(np.array([-1.0, 1.0]), size=n)
            self.base_x = rng.random(n) * (self.rw - 2 * self.radius) + self.radius
            self.base_y = rng.random(n) * (self.rh - 2 * self.radius) + self.radius
        elif p.kind == "wander":
            H = WANDER_HARMONICS
            hs = np.arange(1, H + 1, dtype=np.int64)
            self.w_k = (hs[None, None, :] * k).repeat(n, 0).repeat(2, 1)  # (n,2,H)
            amps = rng.uniform(0.5, 1.0, size=(n, 2, H)) / hs**1.5
            self.w_amps = (amps / amps.sum(-1, keepdims=True)).astype(np.float32)
            self.w_off = grid_offsets(rng, (n, 2, H))
            # excursion is limited so the home + noise stays inside the region (no wrap)
            self.wander = float(min(int(p.wander_px), (self.rw - 1) // 2, (self.rh - 1) // 2))
            m = self.wander
            self.base_x = rng.integers(int(m), max(int(m) + 1, self.rw - int(m)), size=n) * 1.0
            self.base_y = rng.integers(int(m), max(int(m) + 1, self.rh - int(m)), size=n) * 1.0

        # twinkle
        self.k_tw = np.full(n, int(p.twinkle_cycles), dtype=np.int64)
        self.off_tw = grid_offsets(rng, n)

        self.cols = sc.palette.ramp(p.ramp)
        self.kmax = len(self.cols) - 1
        core = STAMPS[int(p.size)]
        self.core = (np.array([o[0] for o in core]), np.array([o[1] for o in core]))
        self.rings = ring_offsets(core, int(p.glow_rings))
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    # ------------------------------------------------------------------------- positions
    def positions(self, fc: FrameCtx) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Integer (xs, ys) of every particle, region-relative, stepped once per axis."""
        p = self.params
        assert isinstance(p, Particles.Params)
        kind = p.kind
        if kind in ("drift", "rise", "fall"):
            t = np.asarray(P.saw(fc.phase, self.k, self.off_main), dtype=np.float64)
            sway = self.wobble * np.asarray(
                P.osc(fc.phase, self.k_wobble, self.off_wobble), dtype=np.float64
            )
            if kind == "drift":
                fx = self.base_x + t * self.rw
                fy = self.base_y + sway
            elif kind == "fall":
                fx = self.base_x + sway
                fy = self.base_y + t * self.rh
            else:  # rise
                fx = self.base_x + sway
                fy = self.base_y - t * self.rh
        elif kind == "orbit":
            ang = np.asarray(P.saw(fc.phase, self.k, self.off_main), dtype=np.float64)
            fx = self.base_x + self.radius * np.cos(2 * np.pi * ang * self.spin)
            fy = self.base_y + self.radius * np.sin(2 * np.pi * ang * self.spin)
        else:  # wander
            waves = np.asarray(P.osc(fc.phase, self.w_k, self.w_off), dtype=np.float32)
            nz = (self.w_amps * waves).sum(-1)  # (n, 2) in [-1, 1]
            fx = self.base_x + self.wander * nz[:, 0]
            fy = self.base_y + self.wander * nz[:, 1]
        xs = np.mod(np.asarray(P.step(fx)), self.rw)
        ys = np.mod(np.asarray(P.step(fy)), self.rh)
        return xs, ys

    # ----------------------------------------------------------------------------- draw
    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        xs, ys = self.positions(fc)
        xs = xs + self.x0
        ys = ys + self.y0
        if self.k_tw[0] > 0:
            wave = np.asarray(P.osc(fc.phase, self.k_tw, self.off_tw), dtype=np.float32)
            level = np.float32(0.5) + np.float32(0.5) * wave
            idx = np.clip(np.rint(level * self.kmax), 0, self.kmax).astype(np.intp)
            vis = level > np.float32(0.12)
            xs, ys, idx = xs[vis], ys[vis], idx[vis]
        else:
            idx = np.full(xs.shape, self.kmax, dtype=np.intp)
        # rings first (outermost → innermost), then the core so it always wins
        for r, (dys, dxs) in reversed(list(enumerate(self.rings, start=1))):
            self._scatter(buf, xs, ys, np.maximum(idx - r, 0), dys, dxs)
        self._scatter(buf, xs, ys, idx, *self.core)
        return buf

    def _scatter(
        self,
        buf: RGBA,
        xs: NDArray[np.int64],
        ys: NDArray[np.int64],
        idx: NDArray[np.intp],
        dys: NDArray[np.int64],
        dxs: NDArray[np.int64],
    ) -> None:
        yy = (ys[:, None] + dys[None, :]).ravel()
        xx = (xs[:, None] + dxs[None, :]).ravel()
        ii = np.repeat(idx, dys.size)
        ok = (yy >= self.y0) & (yy < self.y1) & (xx >= self.x0) & (xx < self.x1)
        yy, xx, ii = yy[ok], xx[ok], ii[ok]
        buf[yy, xx, :3] = self.cols[ii]
        buf[yy, xx, 3] = 1.0
