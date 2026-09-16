"""Shared test helpers: minimal valid specs and simple scene factories.

Fast-tier tests use the small 320×180 / 8 fps / 60 s configuration (N = 480 frames).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from loopwright.engine import FrameCtx, Layer, PostEffect, SceneCtx, Stack
from loopwright.engine import periodic as P
from loopwright.schema.spec import SceneSpec

RAMPS = {
    "void": ["#070812", "#0d1024", "#161b3a"],
    "star": ["#5a6394", "#a9b4de", "#eef0ff"],
    "planet_night": ["#0e1a2e", "#18304a", "#23496a"],
    "planet_day": ["#2f6f8f", "#4f9fb0", "#8fd0c8", "#e2f1d8"],
    "city": ["#c9803a", "#f3c26b", "#fff1c0"],
    "hull": ["#0a0b12", "#15172a", "#25283f", "#3b3f5c"],
    "led": ["#1f3b2e", "#3fbf7f", "#b8ffd8"],
}


def spec_dict(**overrides: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "spec_version": "1",
        "slug": "test-scene",
        "purpose": "focus",
        "concept": "A test scene.",
        "viewpoint": "test viewport",
        "setting": "test setting",
        "time_of_day": "night",
        "weather": None,
        "mood": ["quiet", "calm"],
        "duration_hours": 3,
        "seed": 1234,
        "render": {
            "base_w": 320,
            "base_h": 180,
            "scale": 12,
            "fps": 8,
            "loop_seconds": 60,
            "dither_strength": 0.3,
        },
        "aperture": {"shape": "rounded_rect", "bbox": [30, 12, 300, 150], "corner_radius": 12},
        "palette": {"name": "test", "ramps": RAMPS},
        "layers_plan": [
            {
                "name": "space",
                "stack": "EXTERIOR_FAR",
                "effect": "sky_gradient",
                "role": "static",
                "note": "",
            },
        ],
        "audio": {
            "target_lufs": -17.0,
            "layers": [
                {"name": "air", "kind": "bed", "description": "noise"},
                {"name": "hum", "kind": "texture", "description": "hum"},
                {"name": "clicks", "kind": "events", "description": "clicks"},
            ],
        },
        "dedup_text": (
            "purpose=focus; viewpoint=test viewport; setting=test setting; "
            "primary_motion=none; weather=none; time=night; soundscape=test"
        ),
        "publish": None,
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = {**d[k], **v}
        else:
            d[k] = v
    return d


def make_spec(**overrides: Any) -> SceneSpec:
    return SceneSpec.model_validate(spec_dict(**overrides))


def make_spec_4k(**overrides: Any) -> SceneSpec:
    """Production-size configuration: 480×270, 12 fps, 120 s (N = 1440)."""
    base = spec_dict(
        render={"base_w": 480, "base_h": 270, "scale": 8, "fps": 12, "loop_seconds": 120},
        aperture={"shape": "rounded_rect", "bbox": [52, 18, 452, 214], "corner_radius": 18},
    )
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return SceneSpec.model_validate(base)


class GradientLayer(Layer):
    """Static vertical gradient from a ramp (hand-written reference layer)."""

    def __init__(
        self, name: str = "bg", stack: Stack = Stack.EXTERIOR_FAR, ramp: str = "void"
    ) -> None:
        super().__init__(name, stack)
        self.ramp = ramp

    def setup(self, sc: SceneCtx) -> None:
        cols = sc.palette.ramp(self.ramp)
        t = np.linspace(1.0, 0.0, sc.h, dtype=np.float32)
        self.buf = np.ones((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = sc.palette.shade(self.ramp, t)[:, None, :]
        del cols

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.buf


class MovingDotLayer(Layer):
    """A 3×3 dot scrolling horizontally with integer cycles (moving reference layer)."""

    def __init__(
        self,
        name: str = "dot",
        stack: Stack = Stack.EXTERIOR_MID,
        cycles: int = 2,
        ramp: str = "star",
    ) -> None:
        super().__init__(name, stack)
        self.cycles = cycles
        self.ramp = ramp

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.color = sc.palette.color(self.ramp, -1)
        self.y = sc.h // 3

    def draw(self, fc: FrameCtx) -> np.ndarray:
        self.buf[:] = 0.0
        x = P.scroll(fc.phase, fc.w, self.cycles)
        y = self.y + P.step(P.osc(fc.phase, 1) * 6)
        for dx in (-1, 0, 1):
            xx = (x + dx) % fc.w
            self.buf[y - 1 : y + 2, xx, :3] = self.color
            self.buf[y - 1 : y + 2, xx, 3] = 1.0
        return self.buf


class DarkenPost(PostEffect):
    def __init__(self, name: str = "darken", amount: float = 0.1) -> None:
        super().__init__(name)
        self.amount = amount

    def apply(self, fc: FrameCtx, rgb: np.ndarray) -> np.ndarray:
        return (rgb * (1.0 - self.amount)).astype(np.float32)


class BrokenClosureLayer(Layer):
    """Deliberately violates I2: position derived from frame with a non-integer speed."""

    def __init__(self, name: str = "broken", stack: Stack = Stack.EXTERIOR_MID) -> None:
        super().__init__(name, stack)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def draw(self, fc: FrameCtx) -> np.ndarray:
        self.buf[:] = 0.0
        x = int(fc.phase * 1.37 * fc.w) % fc.w
        self.buf[10:20, x, :] = 1.0
        return self.buf


def simple_items(spec: SceneSpec, sc: SceneCtx) -> list[Layer | PostEffect]:
    """Three hand-written layers + one post effect; picklable via SceneSource.from_factory."""
    return [
        GradientLayer("bg"),
        MovingDotLayer("dot"),
        GradientLayer("frame", Stack.INTERIOR, "hull"),
        DarkenPost("darken"),
    ]


def broken_items(spec: SceneSpec, sc: SceneCtx) -> list[Layer | PostEffect]:
    return [GradientLayer("bg"), BrokenClosureLayer("broken")]
