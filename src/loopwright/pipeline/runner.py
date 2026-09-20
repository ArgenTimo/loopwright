"""Pipeline runner (ARCHITECTURE §11, §21.4): drives one job through its stages.

    run_job(job_id, until="approval", ctx=RunContext(job_id, db, cancel=event))

Loop: read state → run ``STAGES[state]`` → transition. The loop ends when the ``until`` stage has
completed, the job reaches a waiting/terminal state, the stage is cancelled, quota is exhausted or
a stage fails. The function never raises for job-level problems and never reads stdin; the result
is ``{"job_id", "state", "flags", "error"}``.

Resume semantics (``lw run`` / UI Resume call ``run_job`` again):

* job in a working state (process died mid-stage): that stage runs again from its beginning;
* ``CANCELLED`` → re-enters ``flags.cancelled_in``; ``FAILED`` → ``flags.failed_in`` (and the
  per-job failure budgets ``check_failures`` / ``audio_qc_failures`` start over);
  ``WAITING_QUOTA`` → ``flags.quota.stage`` (immediately — honouring ``retry_at`` is the
  scheduler's job, see ``quota_due``);
* ``REJECTED`` / ``SCHEDULED`` are final; ``AWAITING_APPROVAL`` / ``PACKAGED`` wait for a human.

Cancellation: in-process callers set ``ctx.cancel``; other processes call ``request_cancel`` /
``stop_job`` which set ``flags.stop_requested`` — a small poller thread started by ``run_job``
turns that into ``ctx.cancel``. SIGINT in the main thread is mapped to the same token.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from loopwright.errors import JobCancelled, LoopwrightError, QuotaExceeded
from loopwright.log import get_logger
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.db import Database, JobRow, utcnow
from loopwright.pipeline.states import (
    RESUMABLE,
    STAGE_ORDER,
    TERMINAL,
    WORKING,
    JobState,
)
from loopwright.registry.store import Status as RegistryStatus

log = get_logger(__name__)

UNTIL: dict[str, JobState | None] = {
    "spec": JobState.SPEC,
    "check": JobState.CHECK,
    "approval": JobState.METADATA,
    "render": JobState.RENDERING,
    "upload": JobState.UPLOADING,
    "end": None,
}
QUOTA_BACKOFF_START_S = 30 * 60
QUOTA_BACKOFF_CAP_S = 5 * 3600
STOP_POLL_S = 0.5
#: flags that belong to one run attempt and are cleared when a job re-enters a stage
_RESUME_CLEAR = {"cancelled_in": None, "failed_in": None, "quota": None, "stop_requested": None}

_ACTIVE: set[str] = set()
_ACTIVE_LOCK = threading.Lock()


class JobBusy(LoopwrightError):
    """Another runner (thread or process) is already driving this job."""


# ---------------------------------------------------------------------------------- helpers
def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_iso(text: str) -> datetime:
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def quota_backoff_s(attempts: int, retry_after_s: float | None = None) -> float:
    """30 min doubling per consecutive attempt, capped at 5 h; an explicit hint wins (capped)."""
    if retry_after_s is not None and retry_after_s > 0:
        return float(min(max(retry_after_s, 60.0), QUOTA_BACKOFF_CAP_S))
    return float(min(QUOTA_BACKOFF_START_S * 2 ** max(attempts - 1, 0), QUOTA_BACKOFF_CAP_S))


def quota_due(job: JobRow, now: datetime | None = None) -> bool:
    """True when a WAITING_QUOTA job's ``retry_at`` has passed (used by the UI worker/scheduler)."""
    q = job.flags.get("quota") or {}
    try:
        return (now or datetime.now(UTC)) >= parse_iso(str(q["retry_at"]))
    except (KeyError, ValueError):
        return True


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie is not a runner
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[-1].split()[0] != "Z"
    except OSError:
        return True


def runner_alive(job: JobRow) -> bool:
    """Is some process currently inside ``run_job`` for this job?"""
    pid = job.flags.get("runner_pid")
    if not isinstance(pid, int):
        return False
    if pid == os.getpid():
        with _ACTIVE_LOCK:
            return job.id in _ACTIVE
    return pid_alive(pid)


def resume_stage(job: JobRow) -> JobState | None:
    """The stage a resumable job re-enters, or None when it cannot be resumed."""
    if job.state is JobState.CANCELLED:
        name = job.flags.get("cancelled_in")
    elif job.state is JobState.FAILED:
        name = job.flags.get("failed_in")
    elif job.state is JobState.WAITING_QUOTA:
        name = (job.flags.get("quota") or {}).get("stage")
    else:
        return None
    try:
        stage = JobState(str(name))
    except ValueError:
        return None
    return stage if stage in WORKING else None


# ------------------------------------------------------------------------------ cancellation
def request_cancel(db: Database, job_id: str) -> None:
    """Cross-process Stop: the job's runner sees the flag within ~0.5 s and cancels its stage."""
    db.set_flags(job_id, stop_requested=True)


def stop_job(db: Database, job_id: str, wait_s: float = 20.0) -> JobRow:
    """``lw stop``: cancel the running stage, or mark an orphaned working job CANCELLED.

    Returns the job row after the stop took effect (or after ``wait_s``). Raises
    ``LoopwrightError`` for jobs that are not in a working state.
    """
    job = _get(db, job_id)
    if job.state is JobState.CANCELLED:
        return job
    if job.state not in WORKING and job.state is not JobState.WAITING_QUOTA:
        raise LoopwrightError(f"job {job_id} is {job.state}; nothing to stop")
    if job.state is JobState.WAITING_QUOTA:
        stage = (job.flags.get("quota") or {}).get("stage") or JobState.SPEC
        db.set_flags(job_id, cancelled_in=str(stage), quota=None, stop_requested=None)
        return db.transition(job_id, JobState.CANCELLED, {"stage": str(stage), "by": "stop"})
    if not runner_alive(job):
        db.set_flags(job_id, cancelled_in=str(job.state), stop_requested=None, runner_pid=None)
        return db.transition(
            job_id, JobState.CANCELLED, {"stage": str(job.state), "by": "stop (no runner)"}
        )
    request_cancel(db, job_id)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        job = _get(db, job_id)
        if job.state not in WORKING or not runner_alive(job):
            break
        time.sleep(0.2)
    return _get(db, job_id)


def _get(db: Database, job_id: str) -> JobRow:
    job = db.get_job(job_id)
    if job is None:
        raise KeyError(job_id)
    return job


@contextlib.contextmanager
def _stop_poller(ctx: RunContext) -> Iterator[None]:
    done = threading.Event()

    def poll() -> None:
        try:
            while not done.wait(STOP_POLL_S):
                job = ctx.db.get_job(ctx.job_id)
                if job is not None and job.flags.get("stop_requested"):
                    ctx.cancel.set()
                    return
        except Exception:  # pragma: no cover - the poller must never take the runner down
            log.exception("stop poller failed for %s", ctx.job_id)
        finally:
            ctx.db.close()  # closes this thread's connection only

    t = threading.Thread(target=poll, name=f"lw-stop-{ctx.job_id}", daemon=True)
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join(timeout=5)


@contextlib.contextmanager
def _sigint_as_cancel(ctx: RunContext) -> Iterator[None]:
    """Ctrl-C in the CLI cancels the stage cleanly (children live in their own sessions)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(_sig: int, _frame: Any) -> None:
        ctx.cancel.set()

    try:
        previous = signal.signal(signal.SIGINT, handler)
    except ValueError:  # not installable here (embedded interpreter)
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@contextlib.contextmanager
def _claim(ctx: RunContext) -> Iterator[None]:
    job = ctx.job()
    with _ACTIVE_LOCK:
        if ctx.job_id in _ACTIVE:
            raise JobBusy(f"job {ctx.job_id} is already running in this process")
        pid = job.flags.get("runner_pid")
        if isinstance(pid, int) and pid != os.getpid() and pid_alive(pid):
            raise JobBusy(f"job {ctx.job_id} is already being run by process {pid}")
        _ACTIVE.add(ctx.job_id)
    try:
        ctx.db.set_flags(ctx.job_id, runner_pid=os.getpid(), stop_requested=None)
        yield
    finally:
        try:
            ctx.db.set_flags(ctx.job_id, runner_pid=None, stop_requested=None)
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE.discard(ctx.job_id)


# ----------------------------------------------------------------------------- stage lookup
def _stage_fn(state: JobState) -> Any:
    from loopwright.pipeline import stages

    fn = stages.STAGES.get(state)
    if fn is not None:
        return fn
    module = {JobState.RENDERING: "render", JobState.UPLOADING: "upload"}.get(state)
    if module is None:
        return None
    try:
        import importlib

        mod = importlib.import_module(f"loopwright.pipeline.stages.{module}")
    except ImportError:
        return None
    return getattr(mod, "run", None)


def _cleanup(ctx: RunContext, stage: JobState) -> None:
    from loopwright.pipeline import stages

    try:
        fn = stages.CLEANUPS.get(stage)
        if fn is not None:
            fn(ctx)
        for f in ctx.job_dir.rglob("*.part"):
            f.unlink(missing_ok=True)
    except Exception:
        log.exception("cleanup after %s failed for %s", stage, ctx.job_id)


# ------------------------------------------------------------------------------ the runner
def _result(ctx: RunContext, error: str | None = None) -> dict[str, Any]:
    job = ctx.job()
    return {
        "job_id": job.id,
        "state": str(job.state),
        "flags": job.flags,
        "error": error if error is not None else job.error,
    }


def exit_code(result: dict[str, Any]) -> int:
    """CLI exit code for a ``run_job`` result (§15): 4 quota, 1 failed/busy, 0 otherwise."""
    if result["state"] == JobState.WAITING_QUOTA:
        return 4
    if result["state"] == JobState.FAILED or result.get("busy") or result.get("not_implemented"):
        return 1
    return 0


def _reenter(ctx: RunContext, job: JobRow) -> bool:
    """Move a CANCELLED / FAILED / WAITING_QUOTA job back into the stage it stopped in."""
    stage = resume_stage(job)
    if stage is None:
        return False
    updates: dict[str, Any] = dict(_RESUME_CLEAR)
    if job.state is JobState.WAITING_QUOTA:
        updates["quota_attempts"] = int((job.flags.get("quota") or {}).get("attempts", 0))
    if job.state is JobState.FAILED:
        updates.update(check_failures=None, audio_qc_failures=None)
    ctx.db.set_flags(ctx.job_id, **updates)
    ctx.db.transition(ctx.job_id, stage, {"resume_from": str(job.state)}, error=None)
    return True


def _on_cancel(ctx: RunContext, stage: JobState) -> None:
    _cleanup(ctx, stage)
    ctx.db.set_flags(ctx.job_id, cancelled_in=str(stage), stop_requested=None)
    ctx.db.transition(ctx.job_id, JobState.CANCELLED, {"stage": str(stage)})


def _on_quota(ctx: RunContext, stage: JobState, exc: QuotaExceeded) -> None:
    attempts = int(ctx.job().flags.get("quota_attempts", 0)) + 1
    wait_s = quota_backoff_s(attempts, exc.retry_after_s)
    retry_at = _iso(datetime.now(UTC) + timedelta(seconds=wait_s))
    quota = {"stage": str(stage), "retry_at": retry_at, "attempts": attempts, "message": str(exc)}
    ctx.db.set_flags(ctx.job_id, quota=quota, quota_attempts=attempts)
    ctx.emit("quota", stage=str(stage), retry_at=retry_at, attempts=attempts, message=str(exc))
    ctx.db.transition(
        ctx.job_id, JobState.WAITING_QUOTA, {"stage": str(stage), "retry_at": retry_at}
    )


def _on_failure(ctx: RunContext, stage: JobState, exc: BaseException) -> None:
    message = f"{stage}: {exc}" if str(exc) else f"{stage}: {type(exc).__name__}"
    log.error("job %s failed in %s: %s", ctx.job_id, stage, exc, exc_info=exc)
    ctx.error(str(stage), str(exc) or type(exc).__name__)
    ctx.db.set_flags(ctx.job_id, failed_in=str(stage))
    ctx.db.transition(
        ctx.job_id, JobState.FAILED, {"stage": str(stage), "error": message[:500]}, error=message
    )


def _commit(ctx: RunContext, stage: JobState, outcome: Any) -> None:
    """State change + flag updates + the state event in ONE transaction (crash-safe counters)."""
    fields = dict(outcome.fields)
    flag_updates: dict[str, Any] = {"quota_attempts": None, **outcome.flags}
    if outcome.next in (JobState.REJECTED, JobState.FAILED):
        fields["error"] = outcome.error
    if outcome.next is JobState.FAILED:
        flag_updates["failed_in"] = str(stage)
        ctx.error(str(stage), outcome.error or "failed")
    db = ctx.db
    with db.tx() as c:
        row = c.execute("SELECT state, flags FROM jobs WHERE id = ?", (ctx.job_id,)).fetchone()
        flags = json.loads(row["flags"] or "{}")
        for k, v in flag_updates.items():
            if v is None:
                flags.pop(k, None)
            else:
                flags[k] = v
        cols = {"state": str(outcome.next), "updated_at": utcnow(), "flags": json.dumps(flags)}
        cols.update(fields)
        sets = ", ".join(f"{k} = ?" for k in cols)
        c.execute(f"UPDATE jobs SET {sets} WHERE id = ?", (*cols.values(), ctx.job_id))
        db._append_event(c, ctx.job_id, "state", row["state"], str(outcome.next), outcome.detail)
    if outcome.next is JobState.REJECTED:
        _mark_registry(ctx.db, ctx.job_id, "rejected")


def _mark_registry(db: Database, job_id: str, status: RegistryStatus) -> None:
    """Keep the dedup registry in step with the job's fate (§13). Never fails the pipeline."""
    try:
        from loopwright.registry import mark_job
    except ImportError:  # pragma: no cover - registry is part of the package
        return
    try:
        mark_job(db, job_id, status)
    except Exception as exc:
        log.warning("registry mark_job(%s, %s) failed: %s", job_id, status, exc)


def run_job(
    job_id: str, until: str = "approval", *, ctx: RunContext | None = None
) -> dict[str, Any]:
    """Drive ``job_id`` forward until ``until`` (spec|check|approval|render|upload|end)."""
    if until not in UNTIL:
        raise ValueError(f"until must be one of {sorted(UNTIL)}, got {until!r}")
    own_db = ctx is None
    if ctx is None:
        ctx = RunContext(job_id=job_id, db=Database())
    try:
        try:
            with _claim(ctx), _stop_poller(ctx), _sigint_as_cancel(ctx):
                result = _drive(ctx, UNTIL[until])
            # flags are re-read after the claim is released (no runner_pid in the result)
            return {**result, "flags": ctx.job().flags}
        except JobBusy as exc:
            return {**_result(ctx, str(exc)), "busy": True}
    finally:
        if own_db:
            ctx.db.close()


def _drive(ctx: RunContext, stop_after: JobState | None) -> dict[str, Any]:
    job = ctx.job()
    if job.state in RESUMABLE and not _reenter(ctx, job):
        return _result(ctx, job.error or f"job is {job.state} and has no stage to resume from")

    while True:
        job = ctx.job()
        stage = job.state
        if stage in TERMINAL or stage not in WORKING:
            return _result(ctx)  # REJECTED/FAILED/SCHEDULED or waiting for a human
        fn = _stage_fn(stage)
        if fn is None:
            msg = f"stage {stage} is not implemented yet (M6)"
            return {**_result(ctx, msg), "not_implemented": True}
        try:
            ctx.check_cancel()
            outcome = fn(ctx)
            ctx.check_cancel()
        except JobCancelled:
            _on_cancel(ctx, stage)
            return _result(ctx)
        except QuotaExceeded as exc:
            _on_quota(ctx, stage, exc)
            return _result(ctx)
        except NotImplementedError as exc:  # M6 placeholder stages: leave the job untouched
            msg = f"stage {stage} is not implemented yet ({exc})"
            return {**_result(ctx, msg), "not_implemented": True}
        except Exception as exc:
            if ctx.cancel.is_set():  # collateral damage of a kill during cancellation
                _on_cancel(ctx, stage)
            else:
                _on_failure(ctx, stage, exc)
            return _result(ctx)

        _commit(ctx, stage, outcome)

        advanced = STAGE_ORDER.get(outcome.next, -1) > STAGE_ORDER[stage]
        if stop_after is not None and stage is stop_after and advanced:
            return _result(ctx)


__all__ = [
    "UNTIL",
    "JobBusy",
    "exit_code",
    "quota_backoff_s",
    "quota_due",
    "request_cancel",
    "resume_stage",
    "run_job",
    "runner_alive",
    "stop_job",
]
