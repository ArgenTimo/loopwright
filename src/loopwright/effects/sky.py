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


@register_effect(
    name="sky_gradient",
    stacks={Stack.EXTERIOR_FAR},
    tags={"sky", "background", "gradient", "static"},
    summary="Vertical palette-ramp gradient (top to bottom), optionally banded or slowly drifting.",
)
class SkyGradient(Effect):
    """Rows are shaded with the nearest ramp entry for their position (never blended, I5)."""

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
            "this many horizontal bands before shading (stepped sky, e.g. 3–6).",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"ramp": "void", "stops": [0.0, 1.0]},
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
