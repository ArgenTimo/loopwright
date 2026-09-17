"""``moving_silhouette`` — a sprite crossing the view along a path inside scheduled windows
(ARCHITECTURE §7.7). Windows come from ``P.schedule`` (wrap-aware, integer frames); the position
is derived from the window's local time, stepped once to integer pixels, and blitted with the
sprite centred on it. Outside every window the layer is fully transparent.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field

from loopwright.effects import (
    Effect,
    EffectParamError,
    EffectParams,
    RampName,
    SpriteRef,
    register_effect,
)
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA
from loopwright.engine.sprite import Sprite, blit
from loopwright.engine.stacks import Stack

Path = Literal["line", "arc", "sine"]


def _scale_sprite(spr: Sprite, k: int) -> Sprite:
    if k == 1:
        return spr
    rgba = np.repeat(np.repeat(spr.rgba, k, axis=0), k, axis=1)
    cells = np.repeat(np.repeat(spr.cells, k, axis=0), k, axis=1)
    return Sprite(spr.name, np.ascontiguousarray(rgba), cells)


@register_effect(
    name="moving_silhouette",
    stacks={Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR},
    tags={"sprite", "event", "scheduled", "silhouette", "mover"},
    summary="A bank or inline sprite (satellite, whale, bird, train…) travelling from start to "
    "end along a line, arc or sine path during scheduled windows; transparent otherwise.",
)
class MovingSilhouette(Effect):
    class Params(EffectParams):
        sprite: SpriteRef = Field(
            "satellite_small",
            description="Sprite name from the shared bank (satellite_small, whale, fish, bird, "
            "bird_flock, train_distant, airship) or one registered inline in setup.",
        )
        path: Path = Field(
            "line",
            description="Trajectory: line = straight; arc = straight path bulging upward by "
            "amplitude_px at mid-travel; sine = straight path with a vertical sine wobble of "
            "amplitude_px and sine_cycles periods.",
        )
        start: tuple[int, int] = Field(
            (-20, 60),
            description="Sprite centre at the start of a pass, base px (may be off-frame so the "
            "sprite enters cleanly).",
        )
        end: tuple[int, int] = Field(
            (340, 50), description="Sprite centre at the end of a pass, base px (may be off-frame)."
        )
        amplitude_px: int = Field(
            12, ge=0, le=512, description="Arc height / sine amplitude in base px."
        )
        sine_cycles: int = Field(
            2, ge=1, le=64, description="Number of sine periods along the whole path (path=sine)."
        )
        schedule_count: int = Field(
            1, ge=0, le=32, description="Passes per loop (windows placed by P.schedule). 0 = never."
        )
        duration_frames: int = Field(
            240,
            ge=1,
            le=100000,
            description="Length of one pass in frames (≤ N). schedule_count × (duration + "
            "min_gap) must fit into N.",
        )
        min_gap_frames: int = Field(
            120, ge=0, le=100000, description="Minimum frames between two passes (wrap-aware)."
        )
        ramp: RampName = Field("hull", description="Ramp for the silhouette color.")
        color_index: int = Field(
            0,
            ge=-7,
            le=6,
            description="Ramp entry used as the flat silhouette color (negative = from the "
            "light end). Ignored when colored=True.",
        )
        colored: bool = Field(
            False,
            description="True = use the sprite's own ramp colors (its ramps must exist in the "
            "palette); False = flat silhouette in ramp[color_index].",
        )
        flip_x: bool | None = Field(
            None,
            description="Mirror the sprite horizontally. None = automatic: bank sprites face "
            "right, so they are flipped when end.x < start.x.",
        )
        scale: Literal[1, 2] = Field(
            1, description="Nearest-neighbour integer upscale of the sprite (1 or 2)."
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {
            "sprite": "satellite_small",
            "path": "line",
            "start": (40, 70),
            "end": (470, 44),
            "schedule_count": 1,
            "duration_frames": 240,
            "min_gap_frames": 120,
        },
        {
            "sprite": "whale",
            "path": "sine",
            "start": (360, 120),
            "end": (-60, 140),
            "amplitude_px": 6,
            "sine_cycles": 2,
            "schedule_count": 1,
            "duration_frames": 240,
            "min_gap_frames": 100,
            "scale": 2,
        },
        {
            "sprite": "bird_flock",
            "path": "arc",
            "start": (-30, 90),
            "end": (350, 70),
            "amplitude_px": 20,
            "schedule_count": 2,
            "duration_frames": 96,
            "min_gap_frames": 60,
            "color_index": 1,
        },
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, MovingSilhouette.Params)
        self._check_ramps(sc, "ramp")
        cols = sc.palette.ramp(p.ramp)
        if not (-len(cols) <= p.color_index < len(cols)):
            raise EffectParamError(
                f"{self.effect_name}: color_index={p.color_index} out of range for ramp "
                f"{p.ramp!r} ({len(cols)} entries)"
            )
        try:
            if p.colored:
                spr = sc.sprites.get(p.sprite)
            else:
                spr = sc.sprites.silhouette(p.sprite).recolor(cols[p.color_index])
        except KeyError as e:
            raise EffectParamError(f"{self.effect_name}: sprite: {e}") from None
        spr = _scale_sprite(spr, int(p.scale))
        flip = p.flip_x if p.flip_x is not None else (p.end[0] < p.start[0])
        self.sprite = spr.flipped() if flip else spr
        self.half = (self.sprite.w // 2, self.sprite.h // 2)
        try:
            self.sched = P.schedule(
                sc, self.name, int(p.schedule_count), int(p.duration_frames), int(p.min_gap_frames)
            )
        except ValueError as e:
            raise EffectParamError(f"{self.effect_name}: {e}") from None
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def position(self, t: float) -> tuple[int, int]:
        """Integer sprite centre for local time ``t`` in [0, 1) of a pass (pure)."""
        p = self.params
        assert isinstance(p, MovingSilhouette.Params)
        x = p.start[0] + (p.end[0] - p.start[0]) * t
        y = p.start[1] + (p.end[1] - p.start[1]) * t
        if p.path == "arc":
            y -= p.amplitude_px * np.sin(np.pi * t)
        elif p.path == "sine":
            y += p.amplitude_px * np.sin(2.0 * np.pi * p.sine_cycles * t)
        return int(P.step(x)), int(P.step(y))

    def draw(self, fc: FrameCtx) -> RGBA:
        buf = self.buf
        buf[:] = 0.0
        for _i, t in self.sched.active(fc):
            cx, cy = self.position(t)
            blit(buf, self.sprite, cx - self.half[0], cy - self.half[1])
        return buf
