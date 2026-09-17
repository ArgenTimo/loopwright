"""``silhouette_band`` — procedural horizon band from periodic 1-D noise (ARCHITECTURE §7.7).

The height profile is built once in ``setup`` over exactly ``tile_w`` columns and is periodic in
``tile_w`` by construction (integer harmonics of ``x / tile_w``, buildings/lumps placed modulo
``tile_w``), so ``P.scroll`` wraps it invisibly. ``scroll_offset`` / ``height_at`` are pure
queries that ``point_lights`` uses to stay glued to the surface while the band moves.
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

Profile = Literal["hills", "forest", "city", "reef", "dunes", "mountains"]
PROFILES: tuple[str, ...] = ("hills", "forest", "city", "reef", "dunes", "mountains")
F32 = NDArray[np.float32]
I64 = NDArray[np.int64]
TWO_PI = 2.0 * np.pi


def _harmonic_noise(
    u: NDArray[np.floating[Any]],
    rng: np.random.Generator,
    harmonics: int,
    rolloff: float,
    lo: int = 1,
) -> F32:
    """Sum of integer harmonics ``lo..lo+harmonics-1`` of ``u`` (periodic in 1), in [-1, 1]."""
    hs = np.arange(lo, lo + harmonics, dtype=np.float32)
    amps = rng.uniform(0.5, 1.0, harmonics).astype(np.float32) / hs**rolloff
    phases = rng.uniform(0.0, 1.0, harmonics).astype(np.float32)
    v = (amps[None, :] * np.sin(TWO_PI * (u[:, None] * hs[None, :] + phases[None, :]))).sum(1)
    peak = float(np.max(np.abs(v))) or 1.0
    out: F32 = (v / peak).astype(np.float32)
    return out


def build_profile(
    profile: Profile, tile_w: int, height: int, detail: float, rng: np.random.Generator
) -> I64:
    """Integer height (0..height) above the baseline for each of ``tile_w`` columns."""
    w = int(tile_w)
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    d = float(np.clip(detail, 0.0, 1.0))
    if profile == "hills":
        n = _harmonic_noise(u, rng, harmonics=2 + round(6 * d), rolloff=1.6)
        h = 0.5 + 0.5 * n
    elif profile == "mountains":
        n = _harmonic_noise(u, rng, harmonics=4 + round(10 * d), rolloff=1.1)
        ridge = 1.0 - np.abs(n)  # sharp peaks where the noise crosses zero
        h = 0.15 + 0.85 * ridge**1.5
    elif profile == "dunes":
        skew = _harmonic_noise(u, rng, harmonics=2, rolloff=1.0)
        n = _harmonic_noise((u + 0.08 * skew) % 1.0, rng, harmonics=2 + round(2 * d), rolloff=2.0)
        h = 0.2 + 0.8 * (0.5 + 0.5 * n) ** 1.7  # asymmetric: long windward, short lee
    elif profile == "forest":
        n = _harmonic_noise(u, rng, harmonics=2 + round(4 * d), rolloff=1.6)
        base = 0.4 + 0.45 * (0.5 + 0.5 * n)
        h = base + rng.integers(0, 2 + round(2 * d), size=w) / max(height, 1)
    elif profile == "city":
        h = np.zeros(w, dtype=np.float32)
        min_w, max_w = 4, max(6, round(8 + 24 * (1 - d)))
        x = 0
        while x < w:
            bw = int(rng.integers(min_w, max_w + 1))
            bh = float(rng.uniform(0.15, 1.0)) ** 1.4
            h[x : x + bw] = bh
            if rng.random() < 0.15 + 0.35 * d:  # antenna: 1 px wide, a few px tall
                ax = x + int(rng.integers(0, max(1, min(bw, w - x))))
                h[ax] = min(1.0, bh + float(rng.uniform(2, 6)) / max(height, 1))
            x += bw
    elif profile == "reef":
        count = max(2, round(w / 40 * (0.6 + d)))
        cx = rng.uniform(0, w, size=count).astype(np.float32)
        cr = rng.uniform(w / 60 + 2, w / 14 + 4, size=count).astype(np.float32)
        ch = rng.uniform(0.3, 1.0, size=count).astype(np.float32)
        xs = np.arange(w, dtype=np.float32)
        dist = np.abs((xs[:, None] - cx[None, :] + w / 2) % w - w / 2)  # periodic distance
        t = np.clip(1.0 - (dist / cr[None, :]) ** 2, 0.0, 1.0)
        h = (np.sqrt(t) * ch[None, :]).max(1)  # union of half-ellipse lumps
    else:  # pragma: no cover - guarded by Literal
        raise EffectParamError(f"silhouette_band: unknown profile {profile!r}")
    hi: I64 = np.clip(np.floor(np.asarray(h, dtype=np.float64) * height + 1e-6), 0, height).astype(
        np.int64
    )
    return hi


@register_effect(
    name="silhouette_band",
    stacks={Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR},
    tags={"horizon", "silhouette", "landscape", "parallax", "scroll"},
    summary="Procedural horizon silhouette (hills, forest, city, reef, dunes, mountains) that "
    "fills from its profile down to the frame bottom; periodic in tile_w so it scrolls seamlessly.",
)
class SilhouetteBand(Effect):
    """Flat-colored band under a periodic height profile; scrolls by whole pixels."""

    class Params(EffectParams):
        profile: Profile = Field(
            "hills",
            description="Shape family: hills (smooth), mountains (sharp ridges), dunes (very "
            "smooth, asymmetric), forest (hills with a 1–3 px jagged tree-top edge), city "
            "(flat-topped buildings of random width/height with occasional 1 px antennas), "
            "reef (blobby lumps).",
        )
        ramp: RampName = Field("hull", description="Palette ramp the band's colors are taken from.")
        color_index: int = Field(
            0,
            ge=-7,
            le=6,
            description="Ramp entry for the body fill (0 = darkest; negative counts from the "
            "light end).",
        )
        edge_index: int | None = Field(
            None,
            ge=-7,
            le=6,
            description="Optional ramp entry for a 1 px highlight along the top edge of the "
            "profile (use a lighter entry than color_index). None = no edge.",
        )
        y_base: int = Field(
            150,
            description="Baseline row in base px; the profile rises up to `height` px above it "
            "and the band fills from the profile down to y_bottom / the frame bottom.",
        )
        y_bottom: int | None = Field(
            None,
            description="Row (exclusive) where the fill stops, base px. None = frame bottom "
            "(or the region's bottom).",
        )
        height: int = Field(
            40, ge=1, le=1024, description="Maximum profile height above y_base, base px."
        )
        detail: float = Field(
            0.5,
            ge=0.0,
            le=1.0,
            description="Roughness 0..1: more harmonics / jaggedness / narrower buildings.",
        )
        tile_w: int = Field(
            480,
            ge=8,
            le=4096,
            description="Period of the profile in base px. The profile repeats every tile_w "
            "columns, so scrolling wraps invisibly; use ≥ the frame width for no visible repeat.",
        )
        cycles: IntCycles = Field(
            0,
            description="Scroll speed: number of full tile_w wraps per loop (integer). 0 = static. "
            "Far bands 1, mid 2–3, near 4–8 for parallax.",
        )
        direction: Literal["left", "right"] = Field(
            "left", description="Direction the landscape moves on screen when cycles > 0."
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box (half-open) the band is clipped to; None = whole "
            "frame.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"profile": "mountains", "y_base": 120, "height": 50, "cycles": 1, "tile_w": 640},
        {
            "profile": "city",
            "y_base": 140,
            "height": 36,
            "detail": 0.6,
            "cycles": 0,
            "edge_index": 2,
        },
        {"profile": "forest", "y_base": 160, "height": 24, "cycles": 3, "direction": "right"},
    ]

    # --------------------------------------------------------------------------- setup
    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, SilhouetteBand.Params)
        self._check_ramps(sc, "ramp")
        cols = sc.palette.ramp(p.ramp)
        k = len(cols)
        for f in ("color_index", "edge_index"):
            v = getattr(p, f)
            if v is not None and not (-k <= v < k):
                raise EffectParamError(
                    f"{self.effect_name}: {f}={v} out of range for ramp {p.ramp!r} ({k} entries)"
                )
        self.color = np.asarray(cols[p.color_index], dtype=np.float32)
        self.edge_color = (
            None if p.edge_index is None else np.asarray(cols[p.edge_index], dtype=np.float32)
        )

        self.tile_w = int(p.tile_w)
        rng = sc.rng(self.name)
        self.profile = build_profile(p.profile, self.tile_w, int(p.height), p.detail, rng)
        #: surface row for each profile column (top-most filled pixel)
        self.surface = (int(p.y_base) - self.profile).astype(np.int64)

        if p.region is None:
            x0, y0, x1, y1 = 0, 0, sc.w, sc.h
        else:
            x0, y0, x1, y1 = (int(v) for v in p.region)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(sc.w, x1), min(sc.h, y1)
            if x1 <= x0 or y1 <= y0:
                raise EffectParamError(
                    f"{self.effect_name}: region {p.region} is empty inside {sc.w}x{sc.h}"
                )
        self.x0, self.x1 = x0, x1
        self.y_top = y0
        self.y_bottom = y1 if p.y_bottom is None else max(y0, min(y1, int(p.y_bottom)))
        self.xs = np.arange(x0, x1, dtype=np.int64)
        self.rows = np.arange(sc.h, dtype=np.int64)[:, None]
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    # ------------------------------------------------------------------- pure queries
    def scroll_offset(self, fc: FrameCtx) -> int:
        """Profile column shown at screen column ``x`` is ``(x + offset) % tile_w``."""
        p = self.params
        assert isinstance(p, SilhouetteBand.Params)
        if p.cycles == 0:
            return 0
        s = P.scroll(fc.phase, self.tile_w, int(p.cycles))
        return s if p.direction == "left" else (self.tile_w - s) % self.tile_w

    def height_at(self, xs: Any, dx: int) -> I64:
        """Surface row (base px, top-most filled pixel) per screen column for scroll ``dx``."""
        cols = (np.asarray(xs, dtype=np.int64) + int(dx)) % self.tile_w
        out: I64 = self.surface[cols]
        return out

    # ---------------------------------------------------------------------------- draw
    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        surf = self.height_at(self.xs, self.scroll_offset(fc))  # (Wr,)
        rows = self.rows
        body = (rows >= surf[None, :]) & (rows >= self.y_top) & (rows < self.y_bottom)
        sub = buf[:, self.x0 : self.x1]
        sub[..., :3] = body[..., None] * self.color
        sub[..., 3] = body
        if self.edge_color is not None:
            edge = body & (rows == surf[None, :])
            sub[edge, :3] = self.edge_color
        return buf
