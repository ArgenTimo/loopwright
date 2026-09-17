"""POST-stack effects (ARCHITECTURE §7.7): ``camera_sway``, ``vignette``, ``bloom_lite``.

Each is a ``PostFx``: ``apply(fc, rgb)`` receives the composited float32 (H, W, 3) frame and
returns a new float32 (H, W, 3) frame in [0, 1]. Everything is integer-pixel and stepped
(I4): whole-pixel shifts, banded darkening, dilation rings — never blur or interpolation.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from loopwright.effects import EffectParams, IntCycles, PostFx, RampName, register_effect
from loopwright.effects.aperture import _dilate
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGB
from loopwright.engine.palette import luminance

F32 = NDArray[np.float32]
BoolMask = NDArray[np.bool_]

#: Vignette bands narrower than this (measured along the diagonal) are merged (fewer steps).
MIN_BAND_PX = 8


# ============================================================================== camera sway
@register_effect(
    name="camera_sway",
    tags={"post", "camera", "vehicle", "motion"},
    summary="Whole-pixel periodic shift of the frame (≤ 2 px) with edge replication; for "
    "vehicles only.",
)
class CameraSway(PostFx):
    class Params(EffectParams):
        amplitude_px: int = Field(
            1, ge=0, le=2, description="Horizontal amplitude in whole base px (0–2; 1 is plenty)."
        )
        cycles: IntCycles = Field(1, description="Horizontal sway cycles per loop.")
        cycles_y: IntCycles = Field(2, description="Vertical sway cycles per loop.")
        amplitude_y_px: int = Field(
            1, ge=0, le=2, description="Vertical amplitude in whole base px (0–2)."
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"amplitude_px": 1, "cycles": 1, "cycles_y": 2, "amplitude_y_px": 1},
        {"amplitude_px": 2, "cycles": 3, "amplitude_y_px": 0},
    ]

    def setup(self, sc: SceneCtx) -> None:
        self.out = np.zeros((sc.h, sc.w, 3), dtype=np.float32)

    def offset(self, fc: FrameCtx) -> tuple[int, int]:
        """Integer ``(dx, dy)`` shift at ``fc``; 0 at φ = 0 and φ = 1 (pure query)."""
        p = self.params
        assert isinstance(p, CameraSway.Params)
        dx = int(np.rint(P.osc(fc.phase, p.cycles) * p.amplitude_px))
        dy = int(np.rint(P.osc(fc.phase, p.cycles_y) * p.amplitude_y_px))
        return dx, dy

    def apply(self, fc: FrameCtx, rgb: RGB) -> RGB:
        dx, dy = self.offset(fc)
        src = rgb.copy() if rgb is self.out else rgb
        out = self.out
        h, w = src.shape[:2]
        # source window and destination window for a shift of (dx, dy); edges replicate
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = src[sy0:sy1, sx0:sx1]
        if dx > 0:
            out[dy0 : dy0 + (sy1 - sy0), :dx] = src[sy0:sy1, :1]
        elif dx < 0:
            out[dy0 : dy0 + (sy1 - sy0), w + dx :] = src[sy0:sy1, w - 1 :]
        if dy > 0:
            out[:dy] = out[dy : dy + 1]
        elif dy < 0:
            out[h + dy :] = out[h + dy - 1 : h + dy]
        return out


# ================================================================================= vignette
@register_effect(
    name="vignette",
    tags={"post", "vignette", "static"},
    summary="Stepped (banded) darkening toward the corners; bands are wide enough to quantize "
    "cleanly.",
)
class Vignette(PostFx):
    class Params(EffectParams):
        strength: float = Field(
            0.3, ge=0.0, le=1.0, description="Darkening at the outermost band (0.2–0.4 typical)."
        )
        steps: int = Field(
            4,
            ge=1,
            le=8,
            description="Number of darkening bands between ``radius`` and the corner "
            "(reduced automatically so each band is ≥ 8 px wide).",
        )
        radius: float = Field(
            0.75,
            ge=0.0,
            le=0.95,
            description="Fraction of the half-diagonal (ellipse) or half-size (rect) where "
            "darkening starts; larger = only the corners.",
        )
        shape: Literal["ellipse", "rect"] = Field(
            "ellipse",
            description="ellipse = elliptical bands touching the corners; rect = rectangular "
            "bands along all four edges.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"strength": 0.3},
        {"strength": 0.45, "steps": 3, "radius": 0.6, "shape": "rect"},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, Vignette.Params)
        h, w = sc.h, sc.w
        ys = (np.arange(h, dtype=np.float32) - (h - 1) / 2.0) / (h / 2.0)
        xs = (np.arange(w, dtype=np.float32) - (w - 1) / 2.0) / (w / 2.0)
        if p.shape == "ellipse":
            r = np.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2) / np.float32(np.sqrt(2.0))
        else:
            r = np.maximum(np.abs(ys)[:, None], np.abs(xs)[None, :])
        half_diag = float(np.hypot(w / 2.0, h / 2.0))
        span = 1.0 - float(p.radius)
        steps = int(p.steps)
        max_steps = max(1, int(span * half_diag // MIN_BAND_PX))
        steps = min(steps, max_steps)
        self.steps = steps
        band = np.ceil((r - p.radius) / span * steps - 1e-6)
        self.band = np.clip(band, 0, steps).astype(np.int32)  # (H, W) 0 = untouched
        levels = 1.0 - float(p.strength) * np.arange(steps + 1, dtype=np.float32) / steps
        self.factor = levels[self.band][..., None].astype(np.float32)
        self.out = np.zeros((h, w, 3), dtype=np.float32)
        self.pal = sc.palette
        self.dark = self.factor[..., 0] < 1.0  # strength 0 → identity, never snapped

    def apply(self, fc: FrameCtx, rgb: RGB) -> RGB:
        np.multiply(rgb, self.factor, out=self.out)
        # Darkened bands snap to exact palette colors (no dither) so flat hull areas stay flat;
        # the untouched centre keeps its float values for the compositor's gradient dither.
        snapped = self.pal.colors[self.pal.quantize_index(self.out, 0.0)]
        self.out[self.dark] = snapped[self.dark]
        return self.out


# =============================================================================== bloom lite
@register_effect(
    name="bloom_lite",
    tags={"post", "glow", "bloom"},
    summary="Stepped concentric glow rings around pixels brighter than a luminance threshold "
    "(binary dilation, no blur).",
)
class BloomLite(PostFx):
    class Params(EffectParams):
        threshold: float = Field(
            0.75,
            ge=0.0,
            le=1.0,
            description="Rec.709 luminance above which a pixel emits glow (0.7–0.85 keeps it "
            "to the brightest accents).",
        )
        rings: int = Field(2, ge=1, le=4, description="Number of 1-px glow rings (2–3).")
        strength: float = Field(
            0.5,
            ge=0.0,
            le=1.0,
            description="Mix of the innermost ring; ring k gets strength·(1 − k/(rings+1)).",
        )
        ramp: RampName | None = Field(
            None,
            description="None = each ring is pushed toward the color of the bright pixel it "
            "surrounds; a ramp name = ring k mixes in that ramp's k-th lightest entry.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"threshold": 0.75, "rings": 2, "strength": 0.5},
        {"threshold": 0.6, "rings": 3, "strength": 0.4, "ramp": "city"},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, BloomLite.Params)
        self._check_ramps(sc, "ramp")
        self.ring_cols: F32 | None = None
        if p.ramp is not None:
            cols = sc.palette.ramp(p.ramp)
            k = len(cols)
            self.ring_cols = np.stack([cols[max(k - r, 0)] for r in range(1, p.rings + 1)])
        self.alphas = np.array(
            [p.strength * (1.0 - r / (p.rings + 1)) for r in range(1, p.rings + 1)],
            dtype=np.float32,
        )
        self.out = np.zeros((sc.h, sc.w, 3), dtype=np.float32)

    def rings(self, rgb: RGB) -> tuple[NDArray[np.int32], F32]:
        """``(ring_index, source_color)``: ring 0 = bright pixel itself, 1..rings = glow rings,
        rings+1 = untouched; ``source_color`` carries the nearest bright pixel's color outward
        (pure query used by tests)."""
        p = self.params
        assert isinstance(p, BloomLite.Params)
        bright = luminance(rgb) > np.float32(p.threshold)
        ring = np.full(bright.shape, p.rings + 1, dtype=np.int32)
        ring[bright] = 0
        color = np.where(bright[..., None], rgb, np.float32(0.0)).astype(np.float32)
        cur = bright
        for d in range(1, p.rings + 1):
            nxt = _dilate(cur, eight=(d % 2 == 0))
            new = nxt & ~cur
            ring[new] = d
            _carry_color(color, cur, new, eight=(d % 2 == 0))
            cur = nxt
        return ring, color

    def apply(self, fc: FrameCtx, rgb: RGB) -> RGB:
        p = self.params
        assert isinstance(p, BloomLite.Params)
        out = self.out
        np.copyto(out, rgb)
        ring, color = self.rings(rgb)
        for d in range(1, p.rings + 1):
            sel = ring == d
            if not sel.any():
                continue
            a = self.alphas[d - 1]
            target = color[sel] if self.ring_cols is None else self.ring_cols[d - 1]
            out[sel] = rgb[sel] + (target - rgb[sel]) * a
        np.clip(out, 0.0, 1.0, out=out)
        return out


def _carry_color(color: F32, cur: BoolMask, new: BoolMask, eight: bool) -> None:
    """Copy the color of a neighbouring ``cur`` pixel into every ``new`` pixel (first neighbour
    in a fixed shift order wins, so the result is deterministic)."""
    h, w = cur.shape
    ys, xs = np.nonzero(new)
    filled = np.zeros(ys.size, dtype=np.bool_)
    shifts = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if eight:
        shifts += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for dy, dx in shifts:
        sy, sx = ys - dy, xs - dx
        inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
        take = inside & ~filled
        take[take] = cur[sy[take], sx[take]]
        if not take.any():
            continue
        color[ys[take], xs[take]] = color[sy[take], sx[take]]
        filled |= take
