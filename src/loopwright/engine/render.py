"""Parallel frame rendering (ARCHITECTURE §7.8).

A ``multiprocessing`` pool with the ``spawn`` start method; every worker builds the scene once
from a picklable :class:`SceneSource` (pool initializer) and then renders frames on demand.
Because ``draw(fc)`` is pure (I1) and all randomness is seeded from the spec (I3), frames can be
rendered in any process and come back byte-identical.

Frames are yielded in the *given* order via ``pool.imap`` (ordered); a cancel event is polled
between results so a cancel is honoured within a fraction of a second even while workers are busy.
"""

from __future__ import annotations

import multiprocessing as mp
import multiprocessing.pool
import os
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from loopwright.engine.compositor import Scene
from loopwright.engine.source import SceneSource
from loopwright.errors import JobCancelled

U8 = NDArray[np.uint8]
Progress = Callable[[int, int], None]

#: How often the parent polls the cancel event while waiting for a worker result.
CANCEL_POLL_S = 0.2

# Per-worker scene, built once in the pool initializer (each spawned process has its own copy).
_SCENE: Scene | None = None
# If the build failed, the formatted error; ``Pool`` would otherwise respawn dying workers forever.
_INIT_ERROR: str | None = None


class RenderWorkerError(RuntimeError):
    """A worker failed while rendering a frame; the message carries the frame index and the
    worker-side traceback (exception objects from scene code are not necessarily picklable)."""


def _init_worker(src: SceneSource) -> None:
    global _SCENE, _INIT_ERROR
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        _SCENE = src.build()
    except Exception as exc:
        _INIT_ERROR = (
            f"{type(exc).__name__}: {exc}\n--- worker traceback ---\n{traceback.format_exc()}"
        )


def _render_worker(frames: list[int]) -> list[tuple[int, U8]]:
    """Render one chunk of frames in a worker; the whole chunk travels back in one pickle."""
    if _SCENE is None:
        raise RenderWorkerError(f"scene build failed in worker: {_INIT_ERROR or 'unknown error'}")
    out: list[tuple[int, U8]] = []
    for frame in frames:
        try:
            out.append((frame, _SCENE.frame(frame)))
        except Exception as exc:
            tb = traceback.format_exc()
            raise RenderWorkerError(
                f"frame {frame}: {type(exc).__name__}: {exc}\n--- worker traceback ---\n{tb}"
            ) from None
    return out


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise JobCancelled("render cancelled")


def render_single(src: SceneSource, frame: int) -> U8:
    """Build the scene in-process and render one frame (convenience for tests and tools)."""
    return src.build().frame(frame)


def _render_inprocess(
    src: SceneSource,
    frames: list[int],
    cancel: threading.Event | None,
    progress: Progress | None,
) -> Iterator[tuple[int, U8]]:
    scene = src.build()
    total = len(frames)
    for done, f in enumerate(frames, start=1):
        _check_cancel(cancel)
        out = scene.frame(f)
        if progress is not None:
            progress(done, total)
        yield f, out


def render_frames(
    src: SceneSource,
    frames: Iterable[int],
    workers: int = 8,
    *,
    cancel: threading.Event | None = None,
    progress: Progress | None = None,
    chunksize: int = 8,
) -> Iterator[tuple[int, U8]]:
    """Yield ``(frame_index, rgb_u8 (H,W,3))`` for ``frames`` in the given order.

    ``workers <= 1`` renders in the calling process. Otherwise a spawn pool of ``workers``
    processes is used; every worker builds the scene once. ``progress(done, total)`` is called in
    the parent as frames arrive. If ``cancel`` is set the pool is terminated and
    :class:`JobCancelled` is raised. A worker exception re-raises here as
    :class:`RenderWorkerError` naming the frame.
    """
    frame_list = [int(f) for f in frames]
    if workers <= 1:
        yield from _render_inprocess(src, frame_list, cancel, progress)
        return
    _check_cancel(cancel)
    total = len(frame_list)
    if total == 0:
        return
    ctx = mp.get_context("spawn")
    pool: multiprocessing.pool.Pool = ctx.Pool(
        processes=min(workers, total), initializer=_init_worker, initargs=(src,)
    )
    clean = False
    step = max(1, chunksize)
    chunks = [frame_list[i : i + step] for i in range(0, total, step)]
    try:
        # chunksize=1 here: with chunksize>1 ``imap`` returns a plain generator without the
        # ``next(timeout)`` needed to poll ``cancel`` while workers are busy. Chunking of frames
        # is done explicitly above instead.
        it = pool.imap(_render_worker, chunks, chunksize=1)
        done = 0
        while done < total:
            try:
                chunk = it.next(timeout=CANCEL_POLL_S)
            except mp.TimeoutError:
                _check_cancel(cancel)
                continue
            for f, out in chunk:
                done += 1
                if progress is not None:
                    progress(done, total)
                yield f, out
                _check_cancel(cancel)
        pool.close()
        pool.join()
        clean = True
    finally:
        if not clean:
            pool.terminate()
            pool.join()


def render_all(
    src: SceneSource,
    workers: int = 8,
    *,
    cancel: threading.Event | None = None,
    progress: Progress | None = None,
) -> Iterator[tuple[int, U8]]:
    """All ``N`` frames of the loop in order."""
    n = src.spec().n
    yield from render_frames(src, range(n), workers, cancel=cancel, progress=progress)


def wait_for_children(timeout_s: float = 5.0) -> list[Any]:
    """Block until no multiprocessing children remain (or timeout); returns the survivors.

    Used by tests to assert that a terminated pool leaves nothing behind.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        alive = mp.active_children()
        if not alive:
            return []
        time.sleep(0.05)
    return list(mp.active_children())
