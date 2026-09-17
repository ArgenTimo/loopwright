"""``celestial_body`` — shaded planet / moon with a rotating surface (ARCHITECTURE §7.7).

Geometry (normals, Lambert term, longitude/latitude texel indices, rim, rings) is precomputed
per visible disk pixel in ``setup``. ``draw`` only shifts the longitude index by
``P.scroll(phase, tex_w, rotation_cycles)`` (whole texels, so the rotation is stepped and
monotonic), gathers the periodic surface texture, snaps shading to ramp entries and scatters
the result — no per-pixel Python.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from loopwright.effects import (
    Effect,
    EffectParams,
    IntCycles,
    RampName,
    register_effect,
)
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack

F32 = NDArray[np.float32]
I64 = NDArray[np.int64]

LIGHT_Z = 0.35  # light vector z component before normalization (slightly gibbous phase)
TWILIGHT = 0.18  # width of the night-side twilight band in Lambert units
TEX_WOBBLE = 0.35  # continuous part of the albedo (irregular boundaries), in ramp steps
TEX_CONTRAST_NIGHT = 0.5  # albedo influence inside the twilight band
LAND_FRACTION = 0.45
CITY_MIN_NIGHT = 0.06  # cities show where lambert < -CITY_MIN_NIGHT
RING_INNER, RING_OUTER, RING_TILT = 1.35, 2.0, 0.28
TEX_MAX_W = 1024


@register_effect(
    name="celestial_body",
    stacks={Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID},
    tags={"space", "planet", "moon", "focal", "slow"},
    summary="Shaded sphere (planet/moon) with a hard-ish terminator, a periodic surface texture "
    "rotating rotation_cycles times per loop, optional atmosphere rim, night-side city "
    "lights and equatorial rings.",
)
class CelestialBody(Effect):
    class Params(EffectParams):
        center: tuple[int, int] = Field(
            (240, 135),
            description="Disk centre in base px; may lie outside the frame so only part of the "
            "sphere is visible (e.g. a huge planet with its lower half off-frame).",
        )
        radius: int = Field(60, ge=4, le=4096, description="Disk radius in base px (≥ 4).")
        rotation_cycles: IntCycles = Field(
            1,
            description="Full surface rotations per loop (integer). 1 is a slow, seamless turn; "
            "0 = static surface.",
        )
        terminator_angle_deg: float = Field(
            30.0,
            ge=-360.0,
            le=360.0,
            description="Direction the light comes from, in degrees counter-clockwise from "
            "screen-right (0 = lit from the right, 90 = from the top, 180 = from the left).",
        )
        ramp_day: RampName = Field(
            "planet_day",
            description="Ramp for the lit side, dark (terminator) to light (subsolar point); "
            "its lightest entries also draw the atmosphere rim.",
        )
        ramp_night: RampName = Field(
            "planet_night",
            description="Ramp for the night side: entry 0 fills the dark, the lighter entries "
            "form a narrow twilight band next to the terminator.",
        )
        atmosphere_rim: bool = Field(
            False,
            description="Draw a 1–2 px stepped bright rim along the lit limb from ramp_day's "
            "lightest entries.",
        )
        city_lights: bool = Field(
            False,
            description="Sparse 1 px lights on the night side, only on 'land' texels, rotating "
            "with the surface.",
        )
        city_ramp: RampName = Field(
            "city", description="Ramp for city lights (its two lightest entries are used)."
        )
        illumination: float = Field(
            0.65,
            ge=0.2,
            le=0.9,
            description="Approximate fraction of the visible disk that is lit (0.5 = half "
            "phase, 0.65 = gibbous, 0.4 = crescent); lower values show more night side.",
        )
        city_count: int = Field(
            300,
            ge=0,
            le=5000,
            description="Total number of city lights over the whole surface (roughly a quarter "
            "is visible on the night side at any time).",
        )
        rings: bool = Field(
            False,
            description="Flat elliptical ring band around the equator, drawn behind the far "
            "half and in front of the near (lower) half.",
        )
        ring_ramp: RampName = Field(
            "planet_night", description="Ramp for the rings (lit side lighter entries)."
        )
        texture_scale: float = Field(
            1.0,
            ge=0.25,
            le=4.0,
            description="Surface feature size multiplier: < 1 = more, smaller continents; "
            "> 1 = fewer, smoother features.",
        )
        bands: int = Field(
            0,
            ge=0,
            le=16,
            description="0 = noise texture (continents). > 0 = that many horizontal latitude "
            "bands (gas giant) blended with the noise.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {
            "center": (318, 236),
            "radius": 170,
            "rotation_cycles": 1,
            "terminator_angle_deg": 32,
            "ramp_day": "planet_day",
            "ramp_night": "planet_night",
            "city_lights": True,
            "city_ramp": "city",
            "atmosphere_rim": True,
        },
        {"center": (90, 60), "radius": 24, "rotation_cycles": 2, "terminator_angle_deg": 150},
        {
            "center": (200, 100),
            "radius": 40,
            "rings": True,
            "bands": 6,
            "texture_scale": 0.5,
            "terminator_angle_deg": 60,
        },
    ]

    # --------------------------------------------------------------------------- setup
    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, CelestialBody.Params)
        self._check_ramps(sc, "ramp_day", "ramp_night", "city_ramp", "ring_ramp")
        self.day = sc.palette.ramp(p.ramp_day)
        self.night = sc.palette.ramp(p.ramp_night)
        self.kd, self.kn = len(self.day) - 1, len(self.night) - 1
        cx, cy = int(p.center[0]), int(p.center[1])
        R = float(p.radius)

        a = np.deg2rad(float(p.terminator_angle_deg))
        lz = float(np.tan((float(p.illumination) - 0.5) * np.pi))  # 0.5 → 0, 0.65 → ~0.5
        light = np.array([np.cos(a), -np.sin(a), lz], dtype=np.float64)
        light /= np.linalg.norm(light)
        self.light = light.astype(np.float32)
        limb2 = np.array([np.cos(a), -np.sin(a)], dtype=np.float32)

        # ---- visible disk pixels (clipped to the frame) -> flat per-pixel arrays
        ext = int(np.ceil(R * (RING_OUTER if p.rings else 1.0))) + 2
        xa, xb = max(0, cx - ext), min(sc.w, cx + ext + 1)
        ya, yb = max(0, cy - ext), min(sc.h, cy + ext + 1)
        if xb <= xa or yb <= ya:
            self._empty(sc)
            return
        ys, xs = np.mgrid[ya:yb, xa:xb]
        dx = (xs - cx).astype(np.float32)
        dy = (ys - cy).astype(np.float32)
        r2 = dx * dx + dy * dy
        disk = r2 <= R * R
        self.pix_y, self.pix_x = ys[disk].astype(np.intp), xs[disk].astype(np.intp)
        nx = dx[disk] / R
        ny = dy[disk] / R
        nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny)).astype(np.float32)
        lam = nx * light[0] + ny * light[1] + nz * light[2]
        self.lam = lam.astype(np.float32)
        self.is_day = self.lam > 0

        # ---- texture: periodic in longitude (columns) and latitude (rows)
        tw = int(np.clip(round(2 * np.pi * R), 64, TEX_MAX_W))
        th = max(32, tw // 2)
        self.tex_w = tw
        self.tex = self._texture(sc, tw, th, float(p.texture_scale), int(p.bands))
        lon = np.arctan2(nx, nz)  # (-π/2, π/2) on the visible hemisphere
        u = np.mod(lon / (2 * np.pi), 1.0)
        v = np.clip(np.arcsin(np.clip(ny, -1, 1)) / np.pi + 0.5, 0.0, 1.0 - 1e-6)
        self.base_col = np.floor(u * tw).astype(np.int64) % tw
        self.row = np.floor(v * th).astype(np.int64)
        # shading baseline per pixel (static): day index from Lambert, night from twilight
        # sea spans entries 0..kd-1 with the Lambert term; land is one full step lighter
        self.day_f = (np.power(self.lam.clip(0, 1), 0.7) * (self.kd - 1) - 0.2).astype(np.float32)
        self.night_f = ((self.lam + TWILIGHT) / TWILIGHT * self.kn).astype(np.float32)

        # ---- atmosphere rim: outermost 2 px of the lit limb
        self.rim_idx: list[tuple[NDArray[np.intp], F32]] = []
        if p.atmosphere_rim:
            rr = np.sqrt(r2[disk])
            ld = (nx * limb2[0] + ny * limb2[1]) / np.maximum(rr / R, 1e-6)
            outer = (rr > R - 1.0) & (ld > 0.2)
            inner = (rr <= R - 1.0) & (rr > R - 2.0) & (ld > 0.6)
            self.rim_idx = [
                (np.flatnonzero(outer).astype(np.intp), self.day[-1]),
                (
                    np.flatnonzero(inner).astype(np.intp),
                    self.day[-2] if self.kd >= 1 else self.day[-1],
                ),
            ]

        # ---- city lights: random land texels, projected each frame
        rng = sc.rng(self.name)
        self.city_n = 0
        if p.city_lights and p.city_count > 0:
            cityr = sc.palette.ramp(p.city_ramp)
            land_r, land_c = np.nonzero(self.land)
            n = min(int(p.city_count), land_r.size)
            if n > 0:
                pick = rng.choice(land_r.size, size=n, replace=False)
                cr, cc = land_r[pick], land_c[pick]
                self.city_col = cc.astype(np.int64)
                lat = ((cr + 0.5) / th - 0.5) * np.pi
                self.city_ny = np.sin(lat).astype(np.float32)
                self.city_cos = np.cos(lat).astype(np.float32)
                bright = rng.random(n) < 0.5
                self.city_rgb = np.where(
                    bright[:, None], cityr[-1], cityr[-2 if len(cityr) > 1 else -1]
                )
                self.city_rgb = self.city_rgb.astype(np.float32)
                self.city_n = n
        self.cx, self.cy, self.R = cx, cy, R

        # ---- rings: static ellipse band, visible outside the disk or over the near half
        self.ring_y = np.zeros(0, dtype=np.intp)
        self.ring_x = np.zeros(0, dtype=np.intp)
        if p.rings:
            ringr = sc.palette.ramp(p.ring_ramp)
            q = np.sqrt(dx * dx + (dy / RING_TILT) ** 2) / R
            band = (q >= RING_INNER) & (q <= RING_OUTER)
            visible = band & (~disk | (dy > 0))
            self.ring_y, self.ring_x = ys[visible].astype(np.intp), xs[visible].astype(np.intp)
            inner = (q[visible] < (RING_INNER + RING_OUTER) / 2).astype(np.int64)
            lit = ((dx * limb2[0] + dy * limb2[1])[visible] > 0).astype(np.int64)
            ci = np.clip(len(ringr) - 2 + inner - (1 - lit), 0, len(ringr) - 1)
            self.ring_rgb = ringr[ci].astype(np.float32)
            self.ring_a = np.where(inner == 1, 1.0, 0.5).astype(np.float32)

        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def _empty(self, sc: SceneCtx) -> None:
        self.pix_y = self.pix_x = np.zeros(0, dtype=np.intp)
        self.ring_y = self.ring_x = np.zeros(0, dtype=np.intp)
        self.city_n = 0
        self.tex_w = 64
        self.rim_idx = []
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def _texture(self, sc: SceneCtx, tw: int, th: int, scale: float, bands: int) -> F32:
        """(th, tw) float32 albedo in ramp steps: 1 on land (or a light band) + a small
        continuous wobble; periodic in both axes. Also sets ``self.land`` (bool mask)."""
        octaves = int(np.clip(5 - round(np.log2(max(scale, 1.0))), 1, 6))
        reps = max(1, round(1.0 / min(scale, 1.0)))
        gh, gw = max(4, th // reps), max(4, tw // reps)
        field = P.loop_noise_field(sc, self.name, grid=(gh, gw), t_slices=4, octaves=octaves)
        base = field.volume[0]
        base = base - base.min()
        base = base / (base.max() or 1.0)
        tex = np.tile(base, (reps, reps))[:th, :tw]
        if tex.shape != (th, tw):  # tw/th not divisible by reps: resample by nearest wrap
            yy = (np.arange(th) * tex.shape[0] // th) % tex.shape[0]
            xx = (np.arange(tw) * tex.shape[1] // tw) % tex.shape[1]
            tex = tex[yy[:, None], xx[None, :]]
        tex = np.ascontiguousarray(tex, dtype=np.float32)
        if bands > 0:
            v = (np.arange(th, dtype=np.float32) + 0.5) / th
            wobble = (tex - 0.5) * (0.35 / bands)
            phase = bands * (v[:, None] - 0.5 + wobble)
            stripe = 0.5 + 0.5 * np.cos(2 * np.pi * phase)
            tex = (0.35 * tex + 0.65 * stripe).astype(np.float32)
        thresh = 0.5 if bands > 0 else float(np.quantile(tex, 1.0 - LAND_FRACTION))
        self.land = tex > thresh
        albedo = self.land.astype(np.float32) + np.clip(
            (tex - thresh) * 2.0, -TEX_WOBBLE, TEX_WOBBLE
        )
        return np.ascontiguousarray(albedo, dtype=np.float32)

    # ---------------------------------------------------------------------------- draw
    def draw(self, fc: FrameCtx) -> RGBA:
        p = self.params
        assert isinstance(p, CelestialBody.Params)
        buf = self.buf
        buf[:] = 0.0
        if self.pix_y.size == 0:
            return buf
        off = P.scroll(fc.phase, self.tex_w, int(p.rotation_cycles)) if p.rotation_cycles else 0
        cols = (self.base_col + off) % self.tex_w
        t = self.tex[self.row, cols]  # albedo in ramp steps

        f_day = self.day_f + t
        f_night = self.night_f + t * np.float32(TEX_CONTRAST_NIGHT)
        di = np.clip(np.rint(f_day), 0, self.kd).astype(np.intp)
        ni = np.clip(np.rint(f_night), 0, self.kn).astype(np.intp)
        rgb = np.where(self.is_day[:, None], self.day[di], self.night[ni])
        for idx, color in self.rim_idx:
            rgb[idx] = color
        buf[self.pix_y, self.pix_x, :3] = rgb
        buf[self.pix_y, self.pix_x, 3] = 1.0

        if self.city_n:
            lon = (((self.city_col - off) % self.tex_w + 0.5) / self.tex_w * (2 * np.pi)).astype(
                np.float32
            )
            nx = self.city_cos * np.sin(lon)
            nz = self.city_cos * np.cos(lon)
            lam = nx * self.light[0] + self.city_ny * self.light[1] + nz * self.light[2]
            vis = (nz > 0.05) & (lam < -CITY_MIN_NIGHT)
            x = P.step(self.cx + self.R * nx[vis])
            y = P.step(self.cy + self.R * self.city_ny[vis])
            ok = (x >= 0) & (x < fc.w) & (y >= 0) & (y < fc.h)
            x, y = x[ok], y[ok]
            buf[y, x, :3] = self.city_rgb[vis][ok]
            buf[y, x, 3] = 1.0

        if self.ring_y.size:
            buf[self.ring_y, self.ring_x, :3] = self.ring_rgb
            buf[self.ring_y, self.ring_x, 3] = self.ring_a
        return buf
