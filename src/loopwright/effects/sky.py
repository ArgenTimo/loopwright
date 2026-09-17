"""``sky_gradient`` — vertical palette-ramp gradient for the far background (ARCHITECTURE §7.7)."""

from __future__ import annotations

from typing import Annotated, Any, ClassVar

import numpy as np
from pydantic import Field

from loopwright.effects import Effect, EffectParams, IntCycles, RampName, register_effect
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.stacks import Stack

Unit = Annotated[float, Field(ge=0.0, le=1.0)]


def _lerp_ramp(cols: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation along a (k, 3) ramp for ``t`` in [0, 1]; exact entries where ``t``
    lands on an entry, in-between values elsewhere (sky_gradient dither mode only)."""
    k = len(cols)
    pos = np.clip(t.astype(np.float32) * (k - 1), 0.0, float(k - 1))
    i0 = (
        np.minimum(np.floor(pos).astype(np.int32), k - 2) if k > 1 else np.zeros_like(pos, np.int32)
    )
    f = (pos - i0).astype(np.float32)[:, None]
    i1 = np.minimum(i0 + 1, k - 1)
    out: np.ndarray = (cols[i0] * (1.0 - f) + cols[i1] * f).astype(np.float32)
    return out


@register_effect(
    name="sky_gradient",
    stacks={Stack.EXTERIOR_FAR},
    tags={"sky", "background", "gradient", "static"},
    summary="Vertical palette-ramp gradient (top to bottom), dithered between ramp entries by "
    "default, optionally hard-banded or slowly drifting.",
)
class SkyGradient(Effect):
    """Rows are shaded from the ramp top to bottom.

    With ``dither=True`` (default) the layer emits continuous values linearly interpolated
    between consecutive ramp entries; the compositor's fixed screen-space ordered dither then
    renders the classic pixel-art dithered transition between bands. This is the one sanctioned
    exception to "never interpolate colors" (I5 still holds: the final frame is quantized to the
    palette). With ``dither=False`` or ``banding > 0`` every row is the nearest ramp entry.
    """

    class Params(EffectParams):
        ramp: RampName = Field(
            "sky",
            description="Palette ramp to shade with; entry 0 is the dark end, the last entry "
            "the light end.",
        )
        stops: list[Unit] = Field(
            [0.0, 1.0],
            min_length=2,
            max_length=2,
            description="Ramp positions [top, bottom] in 0..1 (0 = darkest entry, 1 = lightest). "
            "stops=[a, b] puts ramp position a on the top row and b on the bottom row, "
            "linearly in between; a > b makes the sky lighter at the top. Use a narrow "
            "range (e.g. [0.0, 0.5]) to keep the sky dark.",
        )
        drift_cycles: IntCycles = Field(
            0,
            description="Vertical drift of the whole gradient: integer cycles per loop of a "
            "±drift_px sine shift in whole rows. 0 = static (default).",
        )
        drift_px: int = Field(
            4, ge=0, le=64, description="Drift amplitude in base px when drift_cycles > 0."
        )
        banding: int = Field(
            0,
            ge=0,
            le=64,
            description="0 = smooth (one band per ramp entry). >0 = quantize the gradient into "
            "this many horizontal bands before shading (stepped sky, e.g. 3–6). Any value "
            "> 0 forces hard bands (no dither).",
        )
        dither: bool = Field(
            True,
            description="True (default): interpolate between ramp entries so the compositor's "
            "fixed ordered dither draws a classic dithered transition between bands (needs "
            "render.dither_strength > 0, typically 0.2–0.4). False: hard bands, each row "
            "snapped to the nearest ramp entry. Ignored (treated as False) when banding > 0.",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"ramp": "void", "stops": [0.0, 1.0]},
        {"ramp": "void", "stops": [0.0, 1.0], "dither": False},
        {"ramp": "void", "stops": [0.6, 0.1], "banding": 4},
        {"ramp": "planet_night", "stops": [0.0, 0.8], "drift_cycles": 1, "drift_px": 3},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, SkyGradient.Params)
        self._check_ramps(sc, "ramp")
        pad = int(p.drift_px) if p.drift_cycles > 0 else 0
        self.pad = pad
        # Extended row range so a vertical shift is a pure slice (I4: whole rows only).
        rows = np.arange(-pad, sc.h + pad, dtype=np.float32)
        top, bottom = float(p.stops[0]), float(p.stops[1])
        denom = float(max(sc.h - 1, 1))
        t = np.clip(top + (bottom - top) * rows / denom, 0.0, 1.0).astype(np.float32)
        if p.banding > 0:
            k = int(p.banding)
            band = np.minimum(np.floor(t * k), k - 1)
            t = (band / max(k - 1, 1)).astype(np.float32)
        if p.dither and p.banding == 0:
            self.column = _lerp_ramp(sc.palette.ramp(p.ramp), t)  # (h + 2*pad, 3) continuous
        else:
            self.column = sc.palette.shade(p.ramp, t)  # (h + 2*pad, 3) exact ramp entries
        self.buf = np.ones((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = self.column[pad : pad + sc.h][:, None, :]

    def draw(self, fc: FrameCtx) -> RGBA:
        p = self.params
        assert isinstance(p, SkyGradient.Params)
        if self.pad > 0:
            # shift ∈ [-drift_px, drift_px] in whole rows; positive moves the gradient down
            shift = int(P.step(P.osc(fc.phase, p.drift_cycles) * p.drift_px))
            start = self.pad - shift
            self.buf[..., :3] = self.column[start : start + fc.h][:, None, :]
        self.buf[..., 3] = 1.0
        return self.buf
