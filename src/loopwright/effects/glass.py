"""``glass_droplets`` and ``glass_reflection`` — the GLASS stack (ARCHITECTURE §7.7).

Droplets run a lifecycle of ``lifetime_frames`` (a divisor of N, so the loop closes) with a
deterministic per-droplet stagger: grow → sit → slide (leaving a stepped-alpha trail) → vanish.
Every quantity is derived from the frame index inside the lifecycle, positions are stepped once
and only the alpha levels ``ALPHA_LEVELS`` are ever emitted.  ``glass_reflection`` is fully
static (built in ``setup``).
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from loopwright.effects import (
    BBox,
    DivisorFrames,
    Effect,
    EffectParams,
    RampName,
    register_effect,
)
from loopwright.effects.particles import clip_region
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack

I64 = NDArray[np.int64]

#: The only alpha values a droplet layer emits (besides 0).
ALPHA_LEVELS = (0.25, 0.5, 0.75, 1.0)
#: Lifecycle stage boundaries as fractions of the lifetime: grow, sit, slide, vanish.
GROW_END, SIT_END, SLIDE_END = 0.2, 0.5, 0.85

#: Droplet body stamps (dy, dx) per size: 1 px, 2×2, 3×3 without corners, 4×4 without corners.
BODY: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((0, 0),),
    2: ((0, 0), (0, 1), (1, 0), (1, 1)),
    3: ((0, 1), (1, 0), (1, 1), (1, 2), (2, 1)),
    4: tuple((y, x) for y in range(4) for x in range(4) if (y in (0, 3)) + (x in (0, 3)) < 2),
}
#: Highlight pixel per size (the refraction glint, top-left of the body).
GLINT: dict[int, tuple[int, int]] = {1: (0, 0), 2: (0, 0), 3: (0, 1), 4: (0, 1)}


def _arr(pairs: tuple[tuple[int, int], ...]) -> tuple[I64, I64]:
    a = np.array(pairs, dtype=np.int64)
    return a[:, 0].copy(), a[:, 1].copy()


@register_effect(
    name="glass_droplets",
    stacks={Stack.GLASS},
    tags={"glass", "rain", "weather", "droplets", "micro"},
    summary="Rain droplets on the glass with a staggered lifecycle: grow, sit, slide leaving a "
    "fading trail, vanish; stepped alpha only.",
)
class GlassDroplets(Effect):
    class Params(EffectParams):
        count: int = Field(30, ge=1, le=300, description="Number of droplets (1..300).")
        lifetime_frames: DivisorFrames = Field(
            240,
            description="Frames of one droplet lifecycle (grow 20 %, sit 30 %, slide 35 %, "
            "vanish 15 %); must divide N. Droplets are staggered deterministically.",
        )
        trails: bool = Field(
            True, description="Leave a 1-px trail above a sliding droplet that fades in steps."
        )
        ramp: RampName = Field(
            "glass",
            description="Palette ramp: entry 1 (or 0 for 3-entry ramps) tints the body, the "
            "lightest entry is the glint, entry 0 the trail.",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box the droplets appear in (half-open); None = "
            "whole frame (the compositor clips to the aperture).",
        )
        max_size: Literal[2, 3, 4] = Field(
            3, description="Largest droplet body in px (each droplet picks 2..max_size)."
        )
        slide_px: int = Field(
            20,
            ge=0,
            le=100,
            description="Maximum distance a droplet slides down during its life, base px "
            "(each droplet slides 50–100 % of this). 0 = droplets never slide.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"count": 30, "lifetime_frames": 240, "trails": True, "max_size": 3, "slide_px": 20},
        {"count": 12, "lifetime_frames": 480, "trails": False, "max_size": 4, "slide_px": 0},
        {"count": 60, "lifetime_frames": 120, "trails": True, "max_size": 2, "slide_px": 12},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, GlassDroplets.Params)
        self._check_ramps(sc, "ramp")
        self._check_divisor(sc, "lifetime_frames")
        self.x0, self.y0, self.x1, self.y1 = clip_region(sc, p.region, self.effect_name)
        rw, rh = self.x1 - self.x0, self.y1 - self.y0
        rng = sc.rng(self.name)
        n = int(p.count)
        L = int(p.lifetime_frames)
        self.n_frames = sc.n
        self.life = L
        self.stagger = rng.integers(0, L, size=n)  # deterministic per-droplet offset
        self.size = rng.integers(2, int(p.max_size) + 1, size=n)
        self.home_x = rng.integers(0, rw, size=n) + self.x0
        self.home_y = rng.integers(0, rh, size=n) + self.y0
        slide = int(p.slide_px)
        self.slide = (
            np.rint(rng.uniform(0.5, 1.0, size=n) * slide).astype(np.int64)
            if slide > 0
            else np.zeros(n, dtype=np.int64)
        )
        # stage boundaries in whole frames
        self.f_grow = max(1, round(GROW_END * L))
        self.f_sit = max(self.f_grow + 1, round(SIT_END * L))
        self.f_slide = max(self.f_sit + 1, round(SLIDE_END * L))
        self.f_slide = min(self.f_slide, L)
        cols = sc.palette.ramp(p.ramp)
        self.col_trail = cols[0]
        self.col_body = cols[1] if len(cols) > 3 else cols[0]
        self.col_glint = cols[-1]
        self.body = {s: _arr(BODY[s]) for s in BODY}
        self.glint = {s: np.array(GLINT[s], dtype=np.int64) for s in GLINT}
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    # --------------------------------------------------------------------------- state
    def state(self, fc: FrameCtx) -> tuple[I64, I64, I64, NDArray[np.float32], I64]:
        """Per droplet ``(x, y, size, alpha, trail_len)`` for this frame (pure in ``fc``)."""
        frame = round((fc.phase % 1.0) * self.n_frames) % self.n_frames
        f = np.mod(frame - self.stagger, self.life)  # local frame in [0, L)
        n = f.size
        size = np.empty(n, dtype=np.int64)
        alpha = np.empty(n, dtype=np.float32)
        y = self.home_y.copy()
        trail = np.zeros(n, dtype=np.int64)

        grow = f < self.f_grow
        sit = (f >= self.f_grow) & (f < self.f_sit)
        slide = (f >= self.f_sit) & (f < self.f_slide)
        vanish = f >= self.f_slide

        # grow: size steps 1 → full, alpha 0.5
        g = np.floor(f[grow] * (self.size[grow] + 1) / self.f_grow).astype(np.int64)
        size[grow] = np.clip(g, 1, self.size[grow])
        alpha[grow] = 0.5
        # sit: full size, alpha 0.75
        size[sit] = self.size[sit]
        alpha[sit] = 0.75
        # slide: y advances monotonically (stepped once), alpha 1.0, trail behind
        span = max(1, self.f_slide - self.f_sit)
        prog = np.floor(self.slide[slide] * (f[slide] - self.f_sit + 1) / span).astype(np.int64)
        prog = np.minimum(prog, self.slide[slide])
        y[slide] = self.home_y[slide] + prog
        size[slide] = self.size[slide]
        alpha[slide] = 1.0
        trail[slide] = prog
        # vanish: alpha steps 0.75 → 0.5 → 0.25, size shrinks by one
        span_v = max(1, self.life - self.f_slide)
        vt = (f[vanish] - self.f_slide) / span_v  # [0, 1)
        alpha[vanish] = np.where(vt < 1 / 3, 0.75, np.where(vt < 2 / 3, 0.5, 0.25)).astype(
            np.float32
        )
        y[vanish] = self.home_y[vanish] + self.slide[vanish]
        size[vanish] = np.maximum(self.size[vanish] - 1, 1)
        trail[vanish] = self.slide[vanish]
        return self.home_x, y, size, alpha, trail

    # ----------------------------------------------------------------------------- draw
    def draw(self, fc: FrameCtx) -> RGBA:
        p = self.params
        assert isinstance(p, GlassDroplets.Params)
        buf = self.buf
        buf[:] = 0.0
        x, y, size, alpha, trail = self.state(fc)
        # trails first (behind the bodies): 1-px column from home_y to the body, stepped fade
        if p.trails:
            has = trail > 0
            if has.any():
                lens = trail[has]
                rep = np.repeat(np.flatnonzero(has), lens)
                offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
                ty = self.home_y[rep] + offs
                tx = x[rep] + size[rep] // 2
                # distance below the trail top: far part 0.25, near the body 0.5
                near = offs >= np.repeat(lens // 2, lens)
                self._put(buf, ty, tx, self.col_trail, np.where(near, 0.5, 0.25))
        for s, (dys, dxs) in self.body.items():
            sel = np.flatnonzero(size == s)
            if sel.size == 0:
                continue
            yy = (y[sel][:, None] + dys[None, :]).ravel()
            xx = (x[sel][:, None] + dxs[None, :]).ravel()
            self._put(buf, yy, xx, self.col_body, np.repeat(alpha[sel], dys.size))
            gy, gx = self.glint[s]
            self._put(buf, y[sel] + gy, x[sel] + gx, self.col_glint, alpha[sel])
        return buf

    def _put(self, buf: RGBA, yy: I64, xx: I64, col: Any, a: Any) -> None:
        ok = (yy >= self.y0) & (yy < self.y1) & (xx >= self.x0) & (xx < self.x1)
        yy, xx = yy[ok], xx[ok]
        buf[yy, xx, :3] = col
        buf[yy, xx, 3] = np.asarray(a, dtype=np.float32)[ok] if np.ndim(a) else a


@register_effect(
    name="glass_reflection",
    stacks={Stack.GLASS},
    tags={"glass", "reflection", "static", "interior"},
    summary="Faint static interior reflection on the glass: diagonal bands, a pane outline or "
    "a soft stepped blob.",
)
class GlassReflection(Effect):
    class Params(EffectParams):
        strength: float = Field(
            0.15, ge=0.0, le=1.0, description="Peak alpha of the reflection (0.05–0.3 is subtle)."
        )
        ramp: RampName = Field("hull", description="Palette ramp providing the tint color.")
        color_index: int = Field(
            -1, description="Ramp entry for the tint (negative counts from the light end)."
        )
        pattern: Literal["bands", "panel", "soft"] = Field(
            "bands",
            description="bands = 3–5 diagonal 1–2 px light streaks; panel = 1-px outline of "
            "a rectangular pane with a cross bar; soft = large elliptical blob in 3 stepped "
            "alpha levels.",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box the reflection is confined to (half-open); "
            "None = whole frame (the compositor clips to the aperture).",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"strength": 0.15, "pattern": "bands", "ramp": "hull"},
        {"strength": 0.2, "pattern": "panel", "ramp": "hull", "color_index": 2},
        {"strength": 0.12, "pattern": "soft", "ramp": "hull"},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, GlassReflection.Params)
        self._check_ramps(sc, "ramp")
        x0, y0, x1, y1 = clip_region(sc, p.region, self.effect_name)
        rw, rh = x1 - x0, y1 - y0
        rng = sc.rng(self.name)
        cols = sc.palette.ramp(p.ramp)
        col = cols[int(p.color_index) % len(cols)]
        s = float(p.strength)
        ys, xs = np.mgrid[0:rh, 0:rw]
        a = np.zeros((rh, rw), dtype=np.float32)
        if p.pattern == "bands":
            n_bands = int(rng.integers(3, 6))
            diag = rw + rh
            for c in np.sort(rng.integers(rh // 4, diag - rh // 4, size=n_bands)):
                width = int(rng.integers(1, 3))
                d = xs + ys - int(c)
                a[(d >= 0) & (d < width)] = s
        elif p.pattern == "panel":
            mx, my = max(1, rw // 8), max(1, rh // 8)
            px0, py0 = int(rng.integers(0, mx + 1)), int(rng.integers(0, my + 1))
            px1, py1 = rw - int(rng.integers(0, mx + 1)), rh - int(rng.integers(0, my + 1))
            inside = (xs >= px0) & (xs < px1) & (ys >= py0) & (ys < py1)
            inner = (xs > px0) & (xs < px1 - 1) & (ys > py0) & (ys < py1 - 1)
            a[inside & ~inner] = s
            cx = (px0 + px1) // 2
            a[(xs == cx) & inside] = s
        else:  # soft
            cx = int(rng.integers(rw // 4, max(rw // 4 + 1, 3 * rw // 4)))
            cy = int(rng.integers(0, max(1, rh // 2)))
            r = (
                ((xs - cx) / max(1.0, rw * 0.45)) ** 2 + ((ys - cy) / max(1.0, rh * 0.45)) ** 2
            ) ** 0.5
            level = np.clip(np.ceil((1.0 - r) * 3.0), 0, 3).astype(np.float32) + np.float32(0.0)
            a = (level / 3.0 * s).astype(np.float32)
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        lit = a > 0
        sub = self.buf[y0:y1, x0:x1]
        sub[..., :3][lit] = col
        sub[..., 3] = a

    def draw(self, fc: FrameCtx) -> RGBA:
        return self.buf
