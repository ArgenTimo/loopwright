"""``aperture_frame`` — hull/window frame around ``spec.aperture`` (ARCHITECTURE §7.7).

Everything is static, so the whole RGBA buffer is built in ``setup`` and returned by ``draw``.
The layer sits in ``Stack.INTERIOR`` (unclipped) and is transparent inside the opening so the
exterior stacks stay visible; only mullion bars cross the opening.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from loopwright.effects import Effect, EffectParams, RampName, register_effect
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack

BoolMask = NDArray[np.bool_]


def _dilate(m: BoolMask, eight: bool) -> BoolMask:
    """One binary dilation step with numpy shifts (4-neighbourhood, or 8 when ``eight``)."""
    out = m.copy()
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    if eight:
        out[1:, 1:] |= m[:-1, :-1]
        out[1:, :-1] |= m[:-1, 1:]
        out[:-1, 1:] |= m[1:, :-1]
        out[:-1, :-1] |= m[1:, 1:]
    return out


def distance_outside(mask: BoolMask, max_d: int) -> NDArray[np.int32]:
    """Octagonal distance from the aperture edge for pixels outside ``mask``.

    0 inside the mask, 1..max_d for the band just outside it, ``max_d + 1`` further away.
    Alternating 4- and 8-neighbourhood dilations approximate Euclidean distance closely
    enough for stepped bevel rings without scipy.
    """
    dist = np.where(mask, 0, max_d + 1).astype(np.int32)
    cur = mask
    for d in range(1, max_d + 1):
        nxt = _dilate(cur, eight=(d % 2 == 0))
        dist[nxt & ~cur] = d
        cur = nxt
    return dist


@register_effect(
    name="aperture_frame",
    stacks={Stack.INTERIOR},
    tags={"interior", "frame", "window", "hull", "static"},
    summary="Opaque hull around the aperture with a stepped bevel, optional rivets and mullions; "
    "transparent inside the opening.",
)
class ApertureFrame(Effect):
    class Params(EffectParams):
        ramp: RampName = Field(
            "hull",
            description="Palette ramp for the frame: entry 0 fills the hull, entries 1..k-1 "
            "shade the bevel (lightest ring next to the opening), the last entry is used "
            "for rivets.",
        )
        thickness: int = Field(
            12,
            ge=0,
            le=64,
            description="Bevel width in base px, measured outward from the aperture edge. "
            "0 = flat hull with no bevel.",
        )
        bevel_steps: int = Field(
            3,
            ge=1,
            le=6,
            description="Number of stepped rings across the bevel; ring nearest the opening "
            "uses the lightest ramp entry, each further ring one entry darker (clamped to "
            "entry 1).",
        )
        fill: bool = Field(
            True,
            description="Fill everything outside the bevel with ramp entry 0. False leaves it "
            "transparent (e.g. when another INTERIOR layer paints the wall).",
        )
        rivets: bool = Field(
            False,
            description="Add square rivet dots (last ramp entry, ``rivet_size`` px) along the "
            "middle of the bevel.",
        )
        rivet_spacing: int = Field(
            24, ge=4, le=200, description="Distance between rivets along the bevel, base px."
        )
        rivet_size: Literal[1, 2, 3] = Field(
            2,
            description="Rivet side in base px: 1 = a single pixel, 2 = 2×2 dot (reads at ×8), "
            "3 = 3×3 dot centred on the bevel's middle ring.",
        )
        mullions: int = Field(
            0,
            ge=0,
            le=8,
            description="Number of vertical bars across the opening, dividing it into "
            "mullions+1 panes. 0 = none.",
        )
        mullion_w: int = Field(4, ge=1, le=32, description="Width of each mullion bar, base px.")

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"thickness": 14, "ramp": "hull", "rivets": True},
        {"thickness": 8, "bevel_steps": 2, "mullions": 2, "mullion_w": 3},
        {"thickness": 0, "fill": True},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, ApertureFrame.Params)
        self._check_ramps(sc, "ramp")
        cols = sc.palette.ramp(p.ramp)
        k = len(cols)
        mask = sc.aperture.mask
        buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

        thick = int(p.thickness)
        dist = distance_outside(mask, thick)
        outside = ~mask
        if p.fill:
            buf[outside, :3] = cols[0]
            buf[outside, 3] = 1.0
        if thick > 0:
            band = (dist >= 1) & (dist <= thick)
            ring = (dist - 1) * int(p.bevel_steps) // thick  # 0 = nearest the opening
            ci = np.maximum(k - 1 - ring, 1)
            buf[band, :3] = cols[ci[band]]
            buf[band, 3] = 1.0
            if p.rivets and thick // 2 >= 1:
                self._place_rivets(
                    sc,
                    buf,
                    dist == thick // 2,
                    cols[-1],
                    int(p.rivet_spacing),
                    int(p.rivet_size),
                    sc.rng(self.name),
                )
        if p.mullions > 0:
            ap = sc.aperture
            for i in range(int(p.mullions)):
                cx = ap.x0 + (i + 1) * ap.width // (int(p.mullions) + 1)
                xa = max(0, cx - int(p.mullion_w) // 2)
                xb = min(sc.w, xa + int(p.mullion_w))
                bar = np.zeros_like(mask)
                bar[:, xa:xb] = True
                bar &= mask
                buf[bar, :3] = cols[1]
                buf[bar, 3] = 1.0
        self.buf = buf

    @staticmethod
    def _place_rivets(
        sc: SceneCtx,
        buf: RGBA,
        ring: BoolMask,
        color: NDArray[np.float32],
        spacing: int,
        size: int,
        rng: np.random.Generator,
    ) -> None:
        """Square ``size``×``size`` dots of ``color`` every ``spacing`` pixels along ``ring``
        (the bevel's middle ring); 1 = the ring pixel, 2 = it plus right/below, 3 = centred."""
        ys, xs = np.nonzero(ring)
        if ys.size == 0:
            return
        cx, cy = sc.aperture.center
        # walk the ring in angular order around the opening (all shapes are star-shaped)
        order = np.argsort(np.arctan2(ys - cy, xs - cx), kind="stable")
        ys, xs = ys[order], xs[order]
        start = int(rng.integers(0, spacing))
        sel = np.arange(start, ys.size, spacing)
        lo = -1 if size == 3 else 0  # 3×3 dots are centred; 1×1 / 2×2 start on the ring pixel
        offs = range(lo, lo + size)
        for dy in offs:
            for dx in offs:
                yy = np.clip(ys[sel] + dy, 0, sc.h - 1)
                xx = np.clip(xs[sel] + dx, 0, sc.w - 1)
                buf[yy, xx, :3] = color
                buf[yy, xx, 3] = 1.0

    def draw(self, fc: FrameCtx) -> RGBA:
        return self.buf
