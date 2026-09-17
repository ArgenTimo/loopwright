"""``water_surface`` — opaque water below a horizon with stepped depth bands, periodic ripple
shimmer and broken reflected light columns from sibling layers (ARCHITECTURE §7.7).

Everything is derived from a looped noise volume and integer phase helpers, so the surface is
closed by construction (I2). Reflections read a sibling layer's ``draw(fc)`` output (pure,
never mutated) and mirror its bright pixels above the horizon into the water.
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
from loopwright.engine.layer import RGBA, Layer
from loopwright.engine.palette import luminance
from loopwright.engine.stacks import Stack

F32 = NDArray[np.float32]

#: Source pixels whose luminance × alpha exceeds this are mirrored into the water.
REFLECT_THRESHOLD = 0.35
#: Ripple noise tile size in base px (period of the shimmer pattern in x and y).
RIPPLE_TILE_PX = 144
#: Break-pattern shifts are multiples of 1/OFFSET_STEPS so ``k·φ + offset`` is exact at φ=1.
OFFSET_STEPS = 1024


@register_effect(
    name="water_surface",
    stacks={Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR},
    tags={"water", "sea", "lake", "reflection", "ripple", "horizon"},
    summary="Opaque water from a horizon row down: stepped depth bands, periodic ripple "
    "highlights and broken vertical reflections of bright sibling layers.",
)
class WaterSurface(Effect):
    """``setup`` builds the depth-band column, a horizontally stretched looped noise volume
    with per-volume highlight thresholds, the perspective row map and the reflection index /
    break pattern; ``draw`` samples the volume once, thresholds it into stepped highlights and
    overlays mirrored sibling pixels through the break mask."""

    class Params(EffectParams):
        horizon_y: int = Field(
            140,
            ge=0,
            description="Row of the water line, base px. The surface fills from this row down "
            "to the bottom of the region (or the frame). Keep it off the exact vertical center.",
        )
        ripple_cycles: IntCycles = Field(
            2,
            description="How many times per loop the ripple shimmer runs through its looped "
            "noise volume (and the swell rises/falls). 0 = frozen surface. 1–3 is calm.",
        )
        ramp: RampName = Field(
            "water",
            description="Palette ramp, dark → light: the lower half shades the depth bands "
            "(entry 0 at the bottom), the upper entries draw ripple highlights and reflections.",
        )
        reflect_layers: list[str] = Field(
            [],
            description="Names of sibling layers (e.g. a moon, city lights) whose bright pixels "
            "ABOVE horizon_y are mirrored below it as broken vertical light columns. Empty = "
            "no reflections.",
        )
        column_break_px: int = Field(
            3,
            ge=1,
            le=16,
            description="Height in px of the on/off segments that break reflected light "
            "columns; the pattern scrolls with the ripple phase.",
        )
        swell_px: int = Field(
            1,
            ge=0,
            le=8,
            description="Amplitude in whole rows of the vertical shimmer (the highlight pattern "
            "rises and falls by this much per ripple cycle). 0 = none.",
        )
        bands: int = Field(
            4,
            ge=1,
            le=8,
            description="Number of stepped depth bands from the horizon (mid ramp entry) to the "
            "bottom (ramp entry 0); more bands than dark entries just repeat colors.",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box the water is confined to (half-open); None = "
            "whole frame. Water occupies rows max(horizon_y, y0) .. y1.",
        )
        highlight_density: float = Field(
            0.04,
            ge=0.0,
            le=0.15,
            description="Fraction of water pixels lit by 1-px ripple highlights on average "
            "(0.01 rare glints … 0.08 choppy).",
        )
        reflect_stretch: int = Field(
            1,
            ge=1,
            le=4,
            description="Vertical stretch of reflections: each source row above the horizon "
            "is mirrored into this many water rows (1 = plain mirror; 2–3 turns point lights "
            "into elongated columns).",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"horizon_y": 150, "ripple_cycles": 2, "bands": 4},
        {
            "horizon_y": 120,
            "ripple_cycles": 1,
            "swell_px": 0,
            "bands": 3,
            "highlight_density": 0.02,
        },
        {
            "horizon_y": 160,
            "ripple_cycles": 3,
            "column_break_px": 2,
            "region": (0, 100, 480, 270),
            "highlight_density": 0.08,
            "reflect_stretch": 2,
        },
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, WaterSurface.Params)
        self._check_ramps(sc, "ramp")
        if p.region is None:
            x0, y0, x1, y1 = 0, 0, sc.w, sc.h
        else:
            x0, y0, x1, y1 = (int(v) for v in p.region)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(sc.w, x1), min(sc.h, y1)
        wy0 = max(int(p.horizon_y), y0)
        if x1 <= x0 or y1 <= wy0:
            raise EffectParamError(
                f"{self.effect_name}: no water rows — horizon_y={p.horizon_y} with region "
                f"{p.region} inside {sc.w}x{sc.h}"
            )
        self.x0, self.x1, self.wy0, self.wy1 = x0, x1, wy0, y1
        wh, ww = y1 - wy0, x1 - x0
        self.wh, self.ww = wh, ww
        self.horizon = int(p.horizon_y)

        cols = sc.palette.ramp(p.ramp)
        k = len(cols)
        self.cols = cols
        self.kmax = k - 1
        # depth bands: top band = middle entry, bottom band = entry 0 (stepped, integer rows)
        base_top = (k - 1) // 2
        band = np.arange(wh, dtype=np.int64) * int(p.bands) // wh  # 0..bands-1
        self.base_idx = np.rint(base_top * (1.0 - band / max(int(p.bands) - 1, 1))).astype(
            np.int32
        )  # (wh,) non-increasing
        self.base_top = base_top

        # ripple shimmer: a fine, horizontally stretched looped noise volume (many rows, few
        # columns → long horizontal ridges); per-slice normalization keeps coverage steady in
        # time; highlights are 1-px ridges (local maxima along y) above percentile thresholds
        raw = P.loop_noise_field(
            sc, self.name, grid=(64, 32), t_slices=48, octaves=3, persistence=0.6
        )
        vol = raw.volume.astype(np.float32)
        mean = vol.mean(axis=(1, 2), keepdims=True)
        std = np.maximum(vol.std(axis=(1, 2), keepdims=True), np.float32(1e-6))
        vol = ((vol - mean) / std).astype(np.float32)
        self.field = P.NoiseField(vol, raw.grid, raw.t_slices)
        self.noise_scale = RIPPLE_TILE_PX / sc.w
        n_levels = k - 1 - base_top  # highlight levels available above the base
        self.n_levels = n_levels

        # perspective: rows near the horizon compress the sampled field vertically
        d = np.arange(wh, dtype=np.float64)
        self.row_map = np.minimum((np.sqrt(d / wh) * wh).astype(np.int64), wh - 1)
        self.swell = int(p.swell_px)
        self.sample_h = wh + 2 * self.swell
        self.frame_like = (sc.n, sc.fps, sc.w)

        # highlight thresholds calibrated on the pixel-resolution ridge pixels of the φ=0
        # sample (deterministic; per-slice normalization keeps other frames comparable)
        dens = float(p.highlight_density)
        self.thresholds = np.zeros(0, dtype=np.float32)
        if n_levels > 0 and dens > 0 and wh >= 3:
            g = self._sampled(sc.frame(0))
            ridge = (g[1:-1] >= g[:-2]) & (g[1:-1] >= g[2:])
            rv = g[1:-1][ridge]
            ridge_frac = max(float(ridge.sum()) / g.size, 1e-3)
            # level j lights dens·(1 - j/n) of all water pixels: brighter levels are rarer
            fr = [min(dens * (1.0 - j / n_levels) / ridge_frac, 1.0) for j in range(n_levels)]
            self.thresholds = np.array(
                [np.percentile(rv, 100.0 * (1.0 - f)) for f in fr], dtype=np.float32
            )

        # reflections: water row (distance d below the horizon) mirrors source row
        # horizon - 1 - d // stretch; rows above the frame / region top are invalid
        stretch = int(p.reflect_stretch)
        src_rows = (
            self.horizon - 1 - (np.arange(wh, dtype=np.int64) + (wy0 - self.horizon)) // stretch
        )
        self.src_valid = (src_rows >= y0) & (src_rows >= 0)
        self.src_rows = np.clip(src_rows, 0, sc.h - 1)
        rng = sc.rng(self.name)
        cb = int(p.column_break_px)
        self.cb = cb
        col_off = rng.integers(0, 2 * cb, size=ww)
        rows = np.arange(2 * cb, dtype=np.int64)[:, None]
        self.break_pat = ((rows + col_off[None, :]) // cb) % 2 == 0  # (2cb, ww) bool
        self.break_off = float(rng.integers(0, OFFSET_STEPS)) / OFFSET_STEPS
        self.reflect_idx_lo = min(base_top + 1, self.kmax)

        self.sources: list[Layer] = []
        for name in p.reflect_layers:
            try:
                sib = self.sibling(name)
            except KeyError as e:
                raise EffectParamError(f"{self.effect_name}: reflect_layers: {e}") from None
            if not isinstance(sib, Layer):
                raise EffectParamError(
                    f"{self.effect_name}: reflect_layers entry {name!r} is not a layer"
                )
            self.sources.append(sib)

        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.idx = np.zeros((wh, ww), dtype=np.int32)

    # -- pure helpers ---------------------------------------------------------------------
    def ripple_phase(self, fc: FrameCtx) -> float:
        """Phase of the ripple volume: ``ripple_cycles`` traversals per loop (0 at φ=0 and 1)."""
        p = self.params
        assert isinstance(p, WaterSurface.Params)
        return float(np.mod(fc.phase * int(p.ripple_cycles), 1.0))

    def swell_rows(self, fc: FrameCtx) -> int:
        p = self.params
        assert isinstance(p, WaterSurface.Params)
        if self.swell == 0 or p.ripple_cycles == 0:
            return 0
        return int(P.step(P.osc(fc.phase, int(p.ripple_cycles)) * self.swell))

    def break_shift(self, fc: FrameCtx) -> int:
        """Vertical shift of the column-break pattern, in whole rows (wraps every ripple cycle)."""
        p = self.params
        assert isinstance(p, WaterSurface.Params)
        if p.ripple_cycles == 0:
            return 0
        return int(P.step(P.saw(fc.phase, int(p.ripple_cycles), self.break_off) * 2 * self.cb))

    def _sampled(self, fc: FrameCtx) -> F32:
        """(wh, ww) normalized ripple noise for this frame, perspective-remapped and swelled."""
        n, fps, w = self.frame_like
        sub = FrameCtx(
            frame=fc.frame, n=n, fps=fps, phase=self.ripple_phase(fc), w=w, h=self.sample_h
        )
        field = self.field.sample(sub, scale=self.noise_scale, offset_px=(0, self.wy0))
        rows = self.row_map + (self.swell - self.swell_rows(fc))
        out: F32 = field[rows][:, self.x0 : self.x1]
        return out

    def highlight_levels(self, fc: FrameCtx) -> NDArray[np.int32]:
        """(wh, ww) int32 number of highlight steps above the base color for each water pixel;
        highlights sit on the 1-px crests (local maxima along y) of the ripple noise."""
        lvl = np.zeros((self.wh, self.ww), dtype=np.int32)
        if self.thresholds.size == 0:
            return lvl
        f = self._sampled(fc)
        inner = f[1:-1]
        ridge = (inner >= f[:-2]) & (inner >= f[2:])
        for t in self.thresholds:
            lvl[1:-1] += ridge & (inner > t)
        return lvl

    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        idx = self.idx
        lvl = self.highlight_levels(fc)
        # highlights use the entries above the base range regardless of depth band
        np.minimum(self.base_top + lvl, self.kmax, out=idx)
        np.copyto(idx, self.base_idx[:, None], where=lvl == 0)

        if self.sources:
            brk = self.break_pat[(np.arange(self.wh) + self.break_shift(fc)) % (2 * self.cb)]
            for src in self.sources:
                out = src.draw(fc)
                lum = luminance(out[..., :3]) * out[..., 3]  # (H, W)
                mirrored = lum[self.src_rows][:, self.x0 : self.x1]
                lit = (mirrored > REFLECT_THRESHOLD) & self.src_valid[:, None] & brk
                if not lit.any():
                    continue
                ri = np.clip(np.rint(mirrored * self.kmax), self.reflect_idx_lo, self.kmax).astype(
                    np.int32
                )
                idx[lit] = np.maximum(idx[lit], ri[lit])

        region = buf[self.wy0 : self.wy1, self.x0 : self.x1]
        region[..., :3] = self.cols[idx]
        region[..., 3] = 1.0
        return buf
