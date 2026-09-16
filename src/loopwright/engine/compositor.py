"""Frame compositing (ARCHITECTURE §7.3): stacks, aperture clipping, blend modes, post effects,
final palette quantization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import Layer, PostEffect, SceneItem
from loopwright.engine.stacks import APERTURE_CLIPPED, Blend, Stack

if TYPE_CHECKING:
    from loopwright.schema.spec import SceneSpec

F32 = NDArray[np.float32]
U8 = NDArray[np.uint8]


def blend_onto(dst: F32, src: F32, mode: Blend, opacity: float, mask: F32 | None) -> None:
    """In-place blend of straight-alpha ``src`` (H,W,4) onto opaque ``dst`` (H,W,3)."""
    a: F32 = (src[..., 3:4] * np.float32(opacity)).astype(np.float32)
    if mask is not None:
        a = (a * mask[..., None]).astype(np.float32)
    c = src[..., :3]
    res: F32
    if mode == Blend.NORMAL:
        res = c
    elif mode == Blend.ADD:
        res = np.minimum(dst + c, np.float32(1.0))
    elif mode == Blend.SCREEN:
        res = np.float32(1.0) - (np.float32(1.0) - dst) * (np.float32(1.0) - c)
    elif mode == Blend.MULTIPLY:
        res = dst * c
    elif mode == Blend.LIGHTEN:
        res = np.maximum(dst, c)
    else:  # pragma: no cover
        raise ValueError(f"unknown blend {mode!r}")
    dst += (res - dst) * a


@dataclass
class Scene:
    """A built scene: layers (setup done) + contexts. ``frame(i)`` is pure in ``i``."""

    spec: SceneSpec
    sc: SceneCtx
    items: list[SceneItem]
    layers: list[Layer] = field(init=False)
    posts: list[PostEffect] = field(init=False)

    def __post_init__(self) -> None:
        layers = [it for it in self.items if isinstance(it, Layer)]
        # stable sort by stack, preserving build() order within a stack
        self.layers = sorted(layers, key=lambda ly: int(ly.stack))
        self.posts = [it for it in self.items if isinstance(it, PostEffect)]
        names = [it.name for it in self.items]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate layer names: {sorted(dupes)}")

    @property
    def n(self) -> int:
        return self.sc.n

    def fc(self, frame: int) -> FrameCtx:
        return self.sc.frame(frame)

    def composite(self, fc: FrameCtx) -> F32:
        """Float RGB (H,W,3) before quantization."""
        dst = np.zeros((fc.h, fc.w, 3), dtype=np.float32)
        maskf = self.sc.aperture.maskf if self.sc.aperture.shape != "none" else None
        for ly in self.layers:
            out = ly.draw(fc)
            m = maskf if ly.stack in APERTURE_CLIPPED else None
            blend_onto(dst, out, ly.blend, ly.opacity, m)
        for pe in self.posts:
            dst = pe.apply(fc, dst)
        return dst

    def frame(self, i: int) -> U8:
        return self.render(self.fc(i))

    def render(self, fc: FrameCtx) -> U8:
        rgb = self.composite(fc)
        return self.sc.palette.quantize(rgb, self.spec.render.dither_strength)

    def layer_by_name(self, name: str) -> SceneItem:
        for it in self.items:
            if it.name == name:
                return it
        raise KeyError(name)


def setup_items(items: list[SceneItem], sc: SceneCtx) -> None:
    """Run ``setup`` on every item in build order.

    Before setup, each item receives ``_siblings`` (name → item) so effects that reference
    another layer by name (``point_lights.attach_to``, ``light_spill.source_layer``) can resolve
    it; resolved siblings are only ever *read* (``draw`` stays pure).
    """
    by_name: dict[str, SceneItem] = {}
    for it in items:
        if it.name in by_name:
            raise ValueError(f"duplicate layer name {it.name!r}")
        by_name[it.name] = it
    for it in items:
        if isinstance(it, Layer) and it.stack == Stack.POST:
            raise ValueError(f"layer {it.name!r} cannot be in Stack.POST; use a PostEffect")
        it._siblings = by_name
    for it in items:
        it.setup(sc)


def sibling(item: SceneItem, name: str) -> SceneItem:
    """Look up another item of the same scene by name (available from ``setup`` onwards)."""
    sibs: dict[str, SceneItem] = getattr(item, "_siblings", {})
    try:
        return sibs[name]
    except KeyError:
        raise KeyError(
            f"{item.name!r}: no layer named {name!r} in this scene; "
            f"available: {', '.join(sibs) or '(none)'}"
        ) from None
