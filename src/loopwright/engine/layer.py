"""Layer and PostEffect base classes (ARCHITECTURE §7.3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.stacks import Blend, Stack

RGBA = NDArray[np.float32]  # (H, W, 4) straight alpha, sRGB-encoded, in [0, 1]
RGB = NDArray[np.float32]  # (H, W, 3)


class Layer(ABC):
    """Draws one RGBA image per frame. ``draw`` MUST be pure in ``fc`` (I1)."""

    name: str
    stack: Stack
    blend: Blend = Blend.NORMAL
    opacity: float = 1.0
    _siblings: dict[str, Layer | PostEffect]

    def __init__(
        self,
        name: str,
        stack: Stack,
        blend: Blend = Blend.NORMAL,
        opacity: float = 1.0,
    ) -> None:
        self.name = name
        self.stack = Stack(stack)
        self.blend = Blend(blend)
        self.opacity = float(opacity)

    def setup(self, sc: SceneCtx) -> None:  # noqa: B027 - optional hook
        """Static precompute; the only place randomness (``sc.rng(self.name)``) may be drawn."""

    @abstractmethod
    def draw(self, fc: FrameCtx) -> RGBA: ...

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} stack={self.stack.name}>"


class PostEffect(ABC):
    """Operates on the composited RGB frame. Always in ``Stack.POST``."""

    name: str
    stack: Literal[Stack.POST] = Stack.POST
    _siblings: dict[str, Layer | PostEffect]

    def __init__(self, name: str) -> None:
        self.name = name

    def setup(self, sc: SceneCtx) -> None:  # noqa: B027 - optional hook
        """Static precompute."""

    @abstractmethod
    def apply(self, fc: FrameCtx, rgb: RGB) -> RGB: ...

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} POST>"


SceneItem = Layer | PostEffect
