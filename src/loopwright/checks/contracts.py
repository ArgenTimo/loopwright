"""Invariant checks usable on any Layer/PostEffect or whole scene (ARCHITECTURE §6, §12, §17).

Shared by the effect contract tests (library and ``effects_local.py``) and the visual checks.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from loopwright.engine.compositor import Scene
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import Layer, PostEffect, SceneItem
from loopwright.engine.palette import Palette
from loopwright.engine.source import SceneSource

U8 = NDArray[np.uint8]
F32 = NDArray[np.float32]


def _out(item: SceneItem, fc: FrameCtx) -> F32:
    if isinstance(item, PostEffect):
        base = np.full((fc.h, fc.w, 3), 0.5, dtype=np.float32)
        base[..., 0] = np.linspace(0, 1, fc.w, dtype=np.float32)[None, :]
        return np.asarray(item.apply(fc, base), dtype=np.float32)
    return np.asarray(item.draw(fc), dtype=np.float32)


def _quantized(item: SceneItem, fc: FrameCtx, pal: Palette, dither: float) -> U8:
    out = _out(item, fc)
    if out.shape[-1] == 4:
        rgb = out[..., :3] * out[..., 3:4]  # premultiply over black
        alpha_q = np.round(out[..., 3] * 255).astype(np.uint8)
        return np.concatenate([pal.quantize(rgb, dither), alpha_q[..., None]], axis=-1)
    return pal.quantize(out, dither)


@dataclass
class CheckResult:
    passed: bool
    value: float | int | str | None = None
    threshold: float | int | str | None = None
    details: dict[str, Any] | None = None


def check_shape(item: SceneItem, sc: SceneCtx) -> CheckResult:
    fc = sc.frame(0)
    if isinstance(item, PostEffect):
        base = np.full((fc.h, fc.w, 3), 0.5, dtype=np.float32)
        raw = item.apply(fc, base)
        want = (sc.h, sc.w, 3)
    else:
        raw = item.draw(fc)
        want = (sc.h, sc.w, 4)
    out = np.asarray(raw)
    ok = out.shape == want and out.dtype == np.float32
    finite = bool(np.isfinite(out).all())
    in_range = bool((out >= -1e-6).all() and (out <= 1 + 1e-6).all())
    return CheckResult(
        ok and finite and in_range,
        details={
            "shape": list(out.shape),
            "dtype": str(out.dtype),
            "finite": finite,
            "in_range": in_range,
        },
    )


def check_purity(item: SceneItem, sc: SceneCtx, frames: Sequence[int] | None = None) -> CheckResult:
    """Drawing the same frame again after other frames gives identical bytes (I1)."""
    n = sc.n
    frames = list(frames) if frames is not None else [0, 37 % n, n // 2, n - 1]
    first = {f: _out(item, sc.frame(f)).copy() for f in frames}
    for f in reversed(frames):
        _out(item, sc.frame((f * 7 + 3) % n))
        again = _out(item, sc.frame(f))
        if not np.array_equal(first[f], again):
            diff = float(np.abs(first[f] - again).max())
            return CheckResult(False, value=diff, threshold=0.0, details={"frame": f})
    return CheckResult(True, value=0.0, threshold=0.0)


def check_closure(item: SceneItem, sc: SceneCtx, dither: float = 0.35) -> CheckResult:
    """``draw(φ=0)`` ≡ ``draw(φ=1.0)`` after palette quantization (I2)."""
    a = _quantized(item, sc.frame(0), sc.palette, dither)
    b = _quantized(item, FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h), sc.palette, dither)
    diff = int(np.count_nonzero(np.any(a != b, axis=-1)))
    return CheckResult(diff == 0, value=diff, threshold=0, details={"pixels_differ": diff})


def check_perf(item: SceneItem, sc: SceneCtx, frames: int = 12, warmup: int = 2) -> CheckResult:
    """Median draw time in ms over ``frames`` frames (after warmup)."""
    n = sc.n
    for i in range(warmup):
        _out(item, sc.frame(i))
    ts: list[float] = []
    for i in range(frames):
        fc = sc.frame((i * 97) % n)
        t = time.perf_counter()
        _out(item, fc)
        ts.append((time.perf_counter() - t) * 1000)
    return CheckResult(
        True, value=float(np.median(ts)), details={"ms_all": [round(t, 3) for t in ts]}
    )


# ---------------------------------------------------------------- cross-process determinism
def _render_in_child(src: SceneSource, frames: list[int], q: Any) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    scene = src.build()
    q.put([scene.frame(f).tobytes() for f in frames])


def render_frames_in_subprocess(src: SceneSource, frames: Sequence[int]) -> list[bytes]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_render_in_child, args=(src, list(frames), q))
    p.start()
    try:
        result: list[bytes] = q.get(timeout=600)
    finally:
        p.join(timeout=30)
        if p.is_alive():
            p.kill()
    return result


def check_determinism(
    src: SceneSource, frames: Sequence[int] = (137,), processes: int = 2
) -> CheckResult:
    """Same frames rendered in ``processes`` fresh processes are byte-identical (I3)."""
    runs = [render_frames_in_subprocess(src, frames) for _ in range(processes)]
    same = all(r == runs[0] for r in runs[1:])
    return CheckResult(same, value=int(same), threshold=1, details={"frames": list(frames)})


def scene_layer_closure(scene: Scene, dither: float) -> dict[str, CheckResult]:
    return {it.name: check_closure(it, scene.sc, dither) for it in scene.items}


def scene_draw_ms(scene: Scene, frames: int = 12) -> float:
    n = scene.n
    scene.frame(0)
    ts: list[float] = []
    for i in range(frames):
        t = time.perf_counter()
        scene.frame((i * 97) % n)
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.mean(ts))


def is_layer(item: SceneItem) -> bool:
    return isinstance(item, Layer)
