"""In-process pipeline worker for the local UI (ARCHITECTURE §21.1, §21.4).

One background thread drives **one active pipeline job at a time**; further submissions wait in a
FIFO queue and carry ``flags.queued`` so every process (UI, ``lw status``) sees them as queued.
Each job gets its own ``threading.Event`` cancel token, handed to the ``RunContext`` the runner
uses, so Stop aborts the running stage immediately (§21.4).

The same thread runs a scheduler tick every ``tick_s`` seconds: ``WAITING_QUOTA`` jobs whose
``retry_at`` has passed are resubmitted automatically. Jobs left in a working state by a previous
process are **not** auto-resumed (the human decides) but are flagged ``stale_runner`` at start.
"""

from __future__ import annotations

import contextlib
import importlib
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loopwright.config import Config
from loopwright.log import get_logger
from loopwright.paths import Paths
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.db import Database, JobRow
from loopwright.pipeline.runner import (
    UNTIL,
    quota_due,
    run_job,
    runner_alive,
    stop_job,
)
from loopwright.pipeline.states import WORKING, JobState

log = get_logger(__name__)

RunJob = Callable[..., dict[str, Any]]
#: stages that only arrive with M6; the runner resolves them lazily the same way
_LAZY_STAGES = {JobState.RENDERING: "render", JobState.UPLOADING: "upload"}


def stage_implemented(state: JobState) -> bool:
    """Is a stage function available for ``state``? (RENDERING / UPLOADING land with M6.)

    Mirrors ``runner._stage_fn`` so the API can answer *before* queueing the job.
    """
    from loopwright.pipeline import stages

    if state in stages.STAGES:
        return True
    module = _LAZY_STAGES.get(state)
    if module is None:
        return False
    try:
        mod = importlib.import_module(f"loopwright.pipeline.stages.{module}")
    except ImportError:
        return False
    return getattr(mod, "run", None) is not None


@dataclass(frozen=True)
class Task:
    job_id: str
    until: str


class PipelineWorker:
    """Single-slot job runner. Thread-safe; every public method may be called from the event loop
    threadpool while the worker thread is running a job."""

    def __init__(
        self,
        db: Database,
        cfg: Config,
        paths: Paths,
        *,
        tick_s: float = 60.0,
        stop_wait_s: float = 20.0,
        run: RunJob = run_job,
    ) -> None:
        self.db = db
        self.cfg = cfg
        self.paths = paths
        self.tick_s = float(tick_s)
        self.stop_wait_s = float(stop_wait_s)
        self._run_job: RunJob = run
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._queue: deque[Task] = deque()
        self._active: Task | None = None
        self._cancels: dict[str, threading.Event] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._stopping.clear()
            self._reconcile()
            self._thread = threading.Thread(target=self._loop, name="lw-ui-worker", daemon=True)
            self._thread.start()

    def shutdown(self, timeout: float = 20.0) -> None:
        """Stop accepting work and cancel the active job (its workspace is kept, so the human can
        resume it after the next ``lw ui``)."""
        self._stopping.set()
        with self._lock:
            self._queue.clear()
            for ev in self._cancels.values():
                ev.set()
            self._wake.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout)

    def _reconcile(self) -> None:
        """First start in this process: clear stale ``queued`` flags, flag orphaned working jobs."""
        for job in self.db.list_jobs():
            updates: dict[str, Any] = {}
            if job.flags.get("queued"):
                updates["queued"] = None
            if job.state in WORKING and not runner_alive(job):
                updates.update(stale_runner=True, runner_pid=None, stop_requested=None)
            if updates:
                with contextlib.suppress(KeyError):
                    self.db.set_flags(job.id, **updates)

    # -------------------------------------------------------------------------------- queries
    def active_job_id(self) -> str | None:
        with self._lock:
            return self._active.job_id if self._active else None

    def pending(self) -> list[str]:
        with self._lock:
            return [t.job_id for t in self._queue]

    def is_queued(self, job_id: str) -> bool:
        """Submitted and waiting behind another job (the active job is not 'queued')."""
        with self._lock:
            return any(t.job_id == job_id for t in self._queue)

    def is_busy(self, job_id: str) -> bool:
        with self._lock:
            return (self._active is not None and self._active.job_id == job_id) or self.is_queued(
                job_id
            )

    def last_result(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._results.get(job_id)

    # --------------------------------------------------------------------------------- submit
    def submit(self, job_id: str, until: str = "approval") -> bool:
        """Enqueue a job. Returns True when it has to wait behind another one (``queued``)."""
        if until not in UNTIL:
            raise ValueError(f"until must be one of {sorted(UNTIL)}, got {until!r}")
        with self._lock:
            if self._active is not None and self._active.job_id == job_id:
                return False  # already running: Start is idempotent
            if any(t.job_id == job_id for t in self._queue):
                return True
            queued = self._active is not None or bool(self._queue)
            self._queue.append(Task(job_id, until))
            # written under the lock so the worker cannot clear ``queued`` before we set it
            self.db.set_flags(
                job_id, run_until=until, queued=True if queued else None, stale_runner=None
            )
            self._wake.notify_all()
        return queued

    def stop(self, job_id: str) -> JobRow:
        """Cancel the job: set its token (immediate for the active job), drop it from the queue,
        then let ``runner.stop_job`` settle the state. Raises ``LoopwrightError`` for jobs that
        are not in a stoppable state."""
        with self._lock:
            active = self._active is not None and self._active.job_id == job_id
            ev = self._cancels.get(job_id)
            if ev is not None:
                ev.set()
            if not active:
                self._queue = deque(t for t in self._queue if t.job_id != job_id)
                self._wake.notify_all()
        if not active:
            with contextlib.suppress(KeyError):
                self.db.set_flags(job_id, queued=None)
        return stop_job(self.db, job_id, wait_s=self.stop_wait_s)

    # ----------------------------------------------------------------------------- the thread
    def _loop(self) -> None:
        try:
            next_tick = time.monotonic() + self.tick_s
            while not self._stopping.is_set():
                wait_s = max(0.0, min(self.tick_s, next_tick - time.monotonic()))
                task = self._take(wait_s)
                if time.monotonic() >= next_tick:
                    self._tick()
                    next_tick = time.monotonic() + self.tick_s
                if task is not None:
                    self._run(task)
        except Exception:  # pragma: no cover - the worker thread must log, not vanish silently
            log.exception("pipeline worker thread died")
        finally:
            self.db.close()  # this thread's SQLite connection only

    def _take(self, timeout: float) -> Task | None:
        with self._lock:
            if not self._queue and not self._stopping.is_set():
                self._wake.wait(timeout=timeout)
            if self._stopping.is_set() or not self._queue:
                return None
            task = self._queue.popleft()
            self._active = task
            self._cancels[task.job_id] = threading.Event()
            with contextlib.suppress(KeyError):
                self.db.set_flags(task.job_id, queued=None)
            return task

    def _tick(self) -> None:
        """Scheduler: resume WAITING_QUOTA jobs whose backoff has elapsed."""
        try:
            parked = self.db.list_jobs(states={JobState.WAITING_QUOTA})
        except Exception:  # pragma: no cover - a DB hiccup must not kill the worker
            log.exception("worker tick: listing parked jobs failed")
            return
        for job in parked:
            if quota_due(job) and not self.is_busy(job.id):
                log.info("quota backoff elapsed for %s; resuming", job.id)
                self.submit(job.id, str(job.flags.get("run_until") or "approval"))

    def _run(self, task: Task) -> None:
        with self._lock:
            cancel = self._cancels[task.job_id]
        ctx = RunContext(
            job_id=task.job_id, db=self.db, cfg=self.cfg, paths=self.paths, cancel=cancel
        )
        result: dict[str, Any] | None = None
        try:
            result = self._run_job(task.job_id, until=task.until, ctx=ctx)
        except Exception as exc:  # a stage crash is handled by run_job; this is the runner itself
            log.exception("worker: run_job(%s) failed", task.job_id)
            with contextlib.suppress(Exception):
                ctx.error(task.until, f"worker error: {exc}")
        finally:
            with self._lock:
                self._active = None
                self._cancels.pop(task.job_id, None)
                if result is not None:
                    self._results[task.job_id] = result
                self._wake.notify_all()
        if result is not None:
            self._announce(ctx, result)

    @staticmethod
    def _announce(ctx: RunContext, result: dict[str, Any]) -> None:
        """Turn a non-failure refusal (M6 stage missing, another runner owns the job) into an
        event, so the UI shows it without the job being marked FAILED."""
        if not (result.get("not_implemented") or result.get("busy")):
            return
        message = str(result.get("error") or "stage unavailable")
        with contextlib.suppress(Exception):
            if result.get("state") in (JobState.RENDERING, JobState.UPLOADING):
                ctx.emit(
                    "render_progress",
                    phase="unavailable",
                    current=0,
                    total=0,
                    eta_s=None,
                    message=message,
                )
            ctx.error(str(result.get("state") or ""), message)


__all__ = ["PipelineWorker", "Task", "stage_implemented"]
