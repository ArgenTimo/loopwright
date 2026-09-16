"""Frame and scene contexts, stable hashing, aperture masks (ARCHITECTURE §7.1–§7.3, §9)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from loopwright.engine.palette import Palette
    from loopwright.engine.sprite import SpriteBank

ApertureShape = Literal["none", "rect", "rounded_rect", "circle", "arched", "train_window"]

FloatMask = NDArray[np.float32]
BoolMask = NDArray[np.bool_]


def stable_hash(name: str) -> int:
    """First 8 bytes of blake2b(name) as an unsigned int. Never Python ``hash()`` (I3)."""
    return int.from_bytes(hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest(), "big")


def make_rng(seed: int, name: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stable_hash(name)])))


@dataclass(frozen=True)
class FrameCtx:
    """Per-frame context. Exposes only reduced time (frame in ``[0, n]``, phase in ``[0, 1]``)."""

    frame: int
    n: int
    fps: int
    phase: float
    w: int
    h: int

    @classmethod
    def at(cls, frame: int, n: int, fps: int, w: int, h: int) -> FrameCtx:
        f = int(frame) % n
        return cls(frame=f, n=n, fps=fps, phase=f / n, w=w, h=h)

    @classmethod
    def _closure_probe(cls, n: int, fps: int, w: int, h: int) -> FrameCtx:
        """``phase == 1.0`` probe used by tests and V6 to verify loop closure (I2)."""
        return cls(frame=n, n=n, fps=fps, phase=1.0, w=w, h=h)

    @property
    def loop_seconds(self) -> float:
        return self.n / self.fps


@dataclass(frozen=True)
class ApertureMask:
    """Boolean aperture mask plus its geometry."""

    shape: ApertureShape
    bbox: tuple[int, int, int, int]
    corner_radius: int
    mask: BoolMask  # (H, W)

    @property
    def maskf(self) -> FloatMask:
        return self.mask.astype(np.float32)

    @property
    def x0(self) -> int:
        return self.bbox[0]

    @property
    def y0(self) -> int:
        return self.bbox[1]

    @property
    def x1(self) -> int:
        return self.bbox[2]

    @property
    def y1(self) -> int:
        return self.bbox[3]

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x0 + self.x1) // 2, (self.y0 + self.y1) // 2)

    @property
    def area_fraction(self) -> float:
        return float(self.mask.mean())

    @classmethod
    def build(
        cls,
        w: int,
        h: int,
        shape: ApertureShape,
        bbox: tuple[int, int, int, int] | None,
        corner_radius: int = 0,
    ) -> ApertureMask:
        if shape == "none":
            return cls("none", (0, 0, w, h), 0, np.ones((h, w), dtype=np.bool_))
        if bbox is None:
            raise ValueError(f"aperture shape {shape!r} requires a bbox")
        x0, y0, x1, y1 = (int(v) for v in bbox)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"aperture bbox {bbox} not inside {w}x{h}")
        ys, xs = np.mgrid[0:h, 0:w]
        inside = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        bw, bh = x1 - x0, y1 - y0
        if shape == "rect":
            mask = inside
        elif shape == "rounded_rect":
            mask = inside & _rounded_corners(xs, ys, x0, y0, x1, y1, corner_radius, corner_radius)
        elif shape == "train_window":
            r_top = corner_radius if corner_radius > 0 else max(4, min(bw, bh) // 6)
            r_bot = max(2, r_top // 3)
            mask = inside & _rounded_corners(xs, ys, x0, y0, x1, y1, r_top, r_bot)
        elif shape == "circle":
            cx, cy = (x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0
            rx, ry = bw / 2.0, bh / 2.0
            mask = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0
        elif shape == "arched":
            # rectangle with a semicircular (elliptical) top of radius = half width
            r = bw / 2.0
            cx = (x0 + x1 - 1) / 2.0
            cy = y0 + r
            arch = ((xs - cx) ** 2 + (ys - cy) ** 2 <= r * r) & (ys < cy)
            body = inside & (ys >= cy)
            mask = (arch | body) & inside
        else:  # pragma: no cover - guarded by Literal
            raise ValueError(f"unknown aperture shape {shape!r}")
        return cls(shape, (x0, y0, x1, y1), corner_radius, np.asarray(mask, dtype=np.bool_))


def _rounded_corners(
    xs: NDArray[np.int64],
    ys: NDArray[np.int64],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    r_top: int,
    r_bot: int,
) -> BoolMask:
    """True where the pixel is not carved away by one of the four rounded corners."""
    keep = np.ones(xs.shape, dtype=np.bool_)
    for (cx, cy, r), (sx, sy) in (
        ((x0 + r_top, y0 + r_top, r_top), (-1, -1)),
        ((x1 - 1 - r_top, y0 + r_top, r_top), (1, -1)),
        ((x0 + r_bot, y1 - 1 - r_bot, r_bot), (-1, 1)),
        ((x1 - 1 - r_bot, y1 - 1 - r_bot, r_bot), (1, 1)),
    ):
        if r <= 0:
            continue
        dx, dy = xs - cx, ys - cy
        in_corner_box = ((dx * sx) > 0) & ((dy * sy) > 0)
        keep &= ~(in_corner_box & (dx * dx + dy * dy > r * r))
    return keep


@dataclass(frozen=True)
class SceneCtx:
    """Static scene context handed to ``build()`` and ``Layer.setup()``."""

    w: int
    h: int
    fps: int
    n: int
    seed: int
    palette: Palette
    aperture: ApertureMask
    sprites: SpriteBank

    def rng(self, name: str) -> np.random.Generator:
        """PCG64 seeded from ``(seed, stable_hash(name))`` — the only randomness source (I3)."""
        return make_rng(self.seed, name)

    def frame(self, i: int) -> FrameCtx:
        return FrameCtx.at(i, self.n, self.fps, self.w, self.h)

    @property
    def loop_seconds(self) -> float:
        return self.n / self.fps
