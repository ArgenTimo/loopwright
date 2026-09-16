"""Palette, ramps and the fixed screen-space ordered-dither quantizer (ARCHITECTURE §7.4, I5).

The quantizer maps any float RGB frame to palette colors through a precomputed LUT over a
``LUT_BITS``-per-channel RGB grid using nearest color in OKLab. Dither is a 4×4 Bayer threshold
offset in screen space (never temporal, never error-diffusion).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
U8 = NDArray[np.uint8]

HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
MAX_COLORS = 32
RAMP_MIN, RAMP_MAX = 3, 7
LUT_BITS = 6  # 64 levels per channel
LUT_SIZE = 1 << LUT_BITS
#: Dither offset amplitude at strength 1.0, in sRGB units; ≈ one typical ramp step.
DITHER_SPREAD = 0.20

BAYER4 = (
    np.array(
        [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
        dtype=np.float32,
    )
    + 0.5
) / 16.0 - 0.5  # centered in (-0.5, 0.5)


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    if not HEX_RE.match(h):
        raise ValueError(f"invalid hex color {h!r}")
    return (int(h[1:3], 16) / 255.0, int(h[3:5], 16) / 255.0, int(h[5:7], 16) / 255.0)


def rgb_to_hex(rgb: Sequence[float]) -> str:
    r, g, b = (round(float(c) * 255) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def srgb_to_oklab(rgb: F32) -> F32:
    """sRGB (encoded, [0,1]) → OKLab. Shape-preserving on the last axis."""
    c = np.asarray(rgb, dtype=np.float32)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(l_), np.cbrt(m_), np.cbrt(s_)
    out = np.empty(c.shape, dtype=np.float32)
    out[..., 0] = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    out[..., 1] = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    out[..., 2] = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return out


def luminance(rgb: F32) -> F32:
    """Rec.709 luma of sRGB-encoded values (good enough for motion / flash metrics)."""
    c = np.asarray(rgb, dtype=np.float32)
    out: F32 = (0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]).astype(np.float32)
    return out


class Palette:
    """Named ramps of ≤ 7 colors each (dark → light), ≤ 32 unique colors in total."""

    def __init__(self, ramps: Mapping[str, Sequence[str]], name: str = "palette") -> None:
        if not ramps:
            raise ValueError("palette needs at least one ramp")
        self.name = name
        self._ramps: dict[str, F32] = {}
        self._hex: dict[str, list[str]] = {}
        seen: dict[str, int] = {}
        for rname, cols in ramps.items():
            if not (RAMP_MIN <= len(cols) <= RAMP_MAX):
                raise ValueError(
                    f"ramp {rname!r} has {len(cols)} colors; need {RAMP_MIN}..{RAMP_MAX}"
                )
            arr = np.array([hex_to_rgb(c) for c in cols], dtype=np.float32)
            self._ramps[rname] = arr
            self._hex[rname] = [c.lower() for c in cols]
            for c in cols:
                seen.setdefault(c.lower(), len(seen))
        if len(seen) > MAX_COLORS:
            raise ValueError(f"palette has {len(seen)} unique colors; max {MAX_COLORS}")
        self.hex_colors: list[str] = list(seen)
        self.colors: F32 = np.array([hex_to_rgb(c) for c in self.hex_colors], dtype=np.float32)
        self.colors_u8: U8 = np.round(self.colors * 255).astype(np.uint8)
        self._index_of: dict[str, int] = seen
        self._lut: NDArray[np.int32] | None = None
        self._exact_cells: NDArray[np.bool_] | None = None
        self._offsets: dict[tuple[int, int, float], F32] = {}
        self._lum = luminance(self.colors)

    # -- construction --------------------------------------------------------------------
    @classmethod
    def from_spec(cls, spec: Any) -> Palette:
        """Accepts a ``PaletteSpec`` model, a dict ``{name, ramps}`` or a plain ramps mapping."""
        if hasattr(spec, "ramps"):
            return cls(dict(spec.ramps), getattr(spec, "name", "palette"))
        if isinstance(spec, Mapping) and "ramps" in spec:
            return cls(dict(spec["ramps"]), str(spec.get("name", "palette")))
        return cls(dict(spec))

    # -- lookups -------------------------------------------------------------------------
    @property
    def ramp_names(self) -> list[str]:
        return list(self._ramps)

    def has_ramp(self, name: str) -> bool:
        return name in self._ramps

    def ramp(self, name: str) -> F32:
        """(k, 3) float32 colors, dark → light."""
        try:
            return self._ramps[name]
        except KeyError:
            raise KeyError(f"unknown ramp {name!r}; available: {', '.join(self._ramps)}") from None

    def ramp_hex(self, name: str) -> list[str]:
        return list(self._hex[name])

    def color(self, ramp: str, i: int) -> F32:
        """Single ramp entry; negative indices count from the light end."""
        out: F32 = np.asarray(self.ramp(ramp)[i], dtype=np.float32)
        return out

    def shade(self, ramp: str, t: float | F32) -> F32:
        """Nearest ramp entry for ``t`` in [0, 1] (never interpolated between entries)."""
        r = self.ramp(ramp)
        k = len(r)
        idx = np.clip(np.rint(np.asarray(t, dtype=np.float32) * (k - 1)), 0, k - 1).astype(np.int32)
        out: F32 = np.asarray(r[idx], dtype=np.float32)
        return out

    def index_of(self, hex_color: str) -> int:
        return self._index_of[hex_color.lower()]

    def color_index(self, rgb_u8: U8) -> NDArray[np.int32]:
        """Map exact palette colors (uint8, (...,3)) to palette indices; -1 for non-palette."""
        flat = rgb_u8.reshape(-1, 3).astype(np.int32)
        keys = flat[:, 0] * 65536 + flat[:, 1] * 256 + flat[:, 2]
        pk = self.colors_u8.astype(np.int32)
        pkeys = pk[:, 0] * 65536 + pk[:, 1] * 256 + pk[:, 2]
        order = np.argsort(pkeys)
        pos = np.searchsorted(pkeys[order], keys)
        pos = np.clip(pos, 0, len(pkeys) - 1)
        hit = pkeys[order][pos] == keys
        out = np.where(hit, order[pos], -1).astype(np.int32)
        return out.reshape(rgb_u8.shape[:-1])

    # -- quantization --------------------------------------------------------------------
    @property
    def lut(self) -> NDArray[np.int32]:
        """(LUT_SIZE³,) palette indices for the RGB grid, nearest in OKLab."""
        if self._lut is None:
            g = np.linspace(0.0, 1.0, LUT_SIZE, dtype=np.float32)
            rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
            grid = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
            lab = srgb_to_oklab(grid)
            plab = srgb_to_oklab(self.colors)
            lut = np.empty(grid.shape[0], dtype=np.int32)
            step = 32768
            for i in range(0, grid.shape[0], step):
                chunk = lab[i : i + step]
                d = ((chunk[:, None, :] - plab[None, :, :]) ** 2).sum(-1)
                lut[i : i + step] = np.argmin(d, axis=1)
            self._lut = lut
        return self._lut

    def quantize(self, rgb: F32, dither_strength: float = 0.35) -> U8:
        """Float RGB (H,W,3) → uint8 palette colors with fixed screen-space Bayer dither."""
        idx = self.quantize_index(rgb, dither_strength)
        out: U8 = np.take(self.colors_u8, idx, axis=0)
        return out

    @property
    def exact_cells(self) -> NDArray[np.bool_]:
        """(LUT_SIZE³,) bool: True for RGB grid cells that contain a palette color exactly."""
        if self._exact_cells is None:
            cells = np.zeros(LUT_SIZE**3, dtype=np.bool_)
            q = np.clip(self.colors * (LUT_SIZE - 1) + 0.5, 0, LUT_SIZE - 1).astype(np.int32)
            cells[(q[:, 0] * LUT_SIZE + q[:, 1]) * LUT_SIZE + q[:, 2]] = True
            self._exact_cells = cells
        return self._exact_cells

    def _dither_offset(self, h: int, w: int, strength: float) -> F32:
        key = (h, w, round(float(strength), 4))
        off = self._offsets.get(key)
        if off is None:
            tile = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
            off = (tile * np.float32(DITHER_SPREAD * strength * (LUT_SIZE - 1)))[..., None]
            off = np.ascontiguousarray(off, dtype=np.float32)
            self._offsets[key] = off
        return off

    def quantize_index(self, rgb: F32, dither_strength: float = 0.35) -> NDArray[np.int32]:
        """Palette indices. Pixels whose input already sits on a palette color (same RGB grid
        cell, i.e. within ±2/255) are never dithered, so flat palette-colored areas stay flat."""
        h, w = rgb.shape[:2]
        scaled = rgb * np.float32(LUT_SIZE - 1) + np.float32(0.5)
        q0 = np.clip(scaled, 0, LUT_SIZE - 1).astype(np.int32)
        flat0 = (q0[..., 0] * LUT_SIZE + q0[..., 1]) * LUT_SIZE + q0[..., 2]
        idx0: NDArray[np.int32] = self.lut[flat0]
        if dither_strength <= 0:
            return idx0
        q = np.clip(
            scaled + self._dither_offset(h, w, float(dither_strength)), 0, LUT_SIZE - 1
        ).astype(np.int32)
        idx_d: NDArray[np.int32] = self.lut[
            (q[..., 0] * LUT_SIZE + q[..., 1]) * LUT_SIZE + q[..., 2]
        ]
        out: NDArray[np.int32] = np.where(self.exact_cells[flat0], idx0, idx_d)
        return out

    def is_palette_only(self, rgb_u8: U8) -> bool:
        return bool((self.color_index(rgb_u8) >= 0).all())

    def swatches(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._hex.items()}
