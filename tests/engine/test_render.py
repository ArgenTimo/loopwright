"""render_frames: parallel pool equals in-process rendering byte for byte, keeps order, cancels
promptly without leaking workers, reports progress, and surfaces worker errors with the frame."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from tests.helpers import make_spec

from loopwright.engine.render import (
    RenderWorkerError,
    render_frames,
    render_single,
    wait_for_children,
)
from loopwright.engine.source import SceneSource
from loopwright.errors import JobCancelled

FRAMES = [0, 5, 137]


@pytest.fixture(scope="module")
def src() -> SceneSource:
    return SceneSource.from_factory("tests.helpers:simple_items", make_spec())


def test_pool_matches_inprocess_bytes(src: SceneSource) -> None:
    one = list(render_frames(src, FRAMES, workers=1))
    two = list(render_frames(src, FRAMES, workers=2))
    assert [f for f, _ in one] == FRAMES
    assert [f for f, _ in two] == FRAMES
    for (fa, a), (fb, b) in zip(one, two, strict=True):
        assert fa == fb
        assert a.dtype == np.uint8 and a.shape == (180, 320, 3)
        assert a.tobytes() == b.tobytes(), f"frame {fa} differs between 1 and 2 workers"
        assert a.tobytes() == render_single(src, fa).tobytes()
    assert wait_for_children() == []


def test_order_preserved_and_progress_monotonic(src: SceneSource) -> None:
    order = [40, 3, 479, 3, 200, 0, 77, 78, 79, 80, 81, 82, 83, 84, 85]  # includes a repeat
    seen: list[tuple[int, int]] = []
    got = [
        f
        for f, _ in render_frames(
            src, order, workers=3, chunksize=4, progress=lambda d, t: seen.append((d, t))
        )
    ]
    assert got == order
    assert [d for d, _ in seen] == list(range(1, len(order) + 1))
    assert {t for _, t in seen} == {len(order)}


def test_cancel_midway_raises_and_leaves_no_workers(src: SceneSource) -> None:
    cancel = threading.Event()
    done_at_cancel = 5

    def progress(done: int, total: int) -> None:
        if done == done_at_cancel:
            cancel.set()

    t0 = time.perf_counter()
    consumed = 0
    with pytest.raises(JobCancelled):
        for _ in render_frames(src, range(480), workers=4, cancel=cancel, progress=progress):
            consumed += 1
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"cancel took {elapsed:.1f}s"
    assert consumed == done_at_cancel
    assert wait_for_children(timeout_s=10.0) == []


def test_cancel_set_before_start_raises_immediately(src: SceneSource) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        list(render_frames(src, range(10), workers=2, cancel=cancel))
    with pytest.raises(JobCancelled):
        list(render_frames(src, range(10), workers=1, cancel=cancel))
    assert wait_for_children() == []


def test_worker_error_names_frame() -> None:
    src = SceneSource.from_factory("tests.helpers:broken_items", make_spec())
    # broken_items renders fine; make the build itself fail to exercise the initializer guard
    bad = SceneSource.from_factory("tests.helpers:does_not_exist", make_spec())
    with pytest.raises(RenderWorkerError, match="scene build failed"):
        list(render_frames(bad, [0, 1], workers=2))
    assert wait_for_children() == []
    # a scene that raises inside draw() reports the frame index
    raising = SceneSource.from_factory("tests.engine.test_render:raising_items", make_spec())
    with pytest.raises(RenderWorkerError, match=r"frame 7: ValueError: boom at 7"):
        list(render_frames(raising, [1, 7], workers=2, chunksize=1))
    assert wait_for_children() == []
    del src


def test_empty_frames_and_early_close(src: SceneSource) -> None:
    assert list(render_frames(src, [], workers=2)) == []
    it = render_frames(src, range(100), workers=2)
    f, _ = next(it)
    assert f == 0
    it.close()  # consumer abandons the generator -> pool must be torn down
    assert wait_for_children() == []


# --- factory used by test_worker_error_names_frame (must be importable in a spawned worker)
def raising_items(spec, sc):  # type: ignore[no-untyped-def]
    from tests.helpers import GradientLayer, MovingDotLayer

    class Raising(MovingDotLayer):
        def draw(self, fc):  # type: ignore[no-untyped-def]
            if fc.frame == 7:
                raise ValueError(f"boom at {fc.frame}")
            return super().draw(fc)

    return [GradientLayer("bg"), Raising("dot")]
