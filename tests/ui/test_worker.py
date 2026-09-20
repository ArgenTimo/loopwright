"""The in-process pipeline worker (ARCHITECTURE §21.1, §21.4).

Two layers:

* the worker itself, driven with a stub runner, so queueing, cancellation, the WAITING_QUOTA
  scheduler and the startup reconciliation are deterministic;
* M8 DoD (b) through the HTTP API with the real runner and the fake `claude` CLI: Stop during
  AUTHOR kills the CLI process group, Stop during a render leaves no partial ``final.mp4``, and
  Resume completes the job.
"""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.fakes.claude_fixture import pid_alive
from tests.ui.conftest import wait_for

from loopwright.paths import get_paths
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import read_json
from loopwright.pipeline.states import JobState
from loopwright.ui.worker import PipelineWorker, stage_implemented


class StubRun:
    """Stands in for ``runner.run_job``: blocks until released, honours the cancel token."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls: list[tuple[str, str]] = []
        self.cancelled: list[str] = []
        self.finished: list[str] = []

    def __call__(self, job_id: str, until: str = "approval", *, ctx: RunContext) -> dict[str, Any]:
        self.calls.append((job_id, until))
        self.started.set()
        while not self.release.wait(0.01):
            if ctx.cancel.is_set():
                self.cancelled.append(job_id)
                ctx.db.transition(job_id, JobState.CANCELLED, {"by": "stub"})
                return {"job_id": job_id, "state": "CANCELLED", "flags": {}, "error": None}
        self.finished.append(job_id)
        return {"job_id": job_id, "state": "AWAITING_APPROVAL", "flags": {}, "error": None}


@pytest.fixture
def stub_worker(pipe):
    """A worker with a stub runner; started, and shut down at the end of the test."""
    run = StubRun()
    worker = PipelineWorker(pipe.db, pipe.cfg, get_paths(), tick_s=0.05, stop_wait_s=10.0, run=run)
    worker.start()
    try:
        yield worker, run
    finally:
        run.release.set()
        worker.shutdown(timeout=10)


# ----------------------------------------------------------------------------- one at a time
def test_one_job_runs_at_a_time_and_the_queue_is_fifo(stub_worker, pipe):
    worker, run = stub_worker
    first, second, third = (pipe.new_job(f"prompt {i}") for i in range(3))

    assert worker.submit(first) is False  # the worker was idle: starts at once
    assert run.started.wait(5)
    assert worker.submit(second) is True  # behind the active job
    assert worker.submit(third) is True
    assert worker.submit(second) is True  # idempotent, not enqueued twice

    assert worker.active_job_id() == first
    assert worker.pending() == [second, third]
    assert pipe.db.get_job(second).flags["queued"] is True
    assert pipe.db.get_job(first).flags.get("queued") is None
    assert run.calls == [(first, "approval")]

    run.release.set()
    assert wait_for(lambda: len(run.finished) == 3 or None, 10), run.finished
    assert run.finished == [first, second, third]
    assert [j for j, _ in run.calls] == [first, second, third]
    assert pipe.db.get_job(second).flags.get("queued") is None  # cleared when it started


def test_submitting_the_active_job_again_does_not_queue_it(stub_worker, pipe):
    worker, run = stub_worker
    job_id = pipe.new_job()
    worker.submit(job_id)
    assert run.started.wait(5)
    assert worker.submit(job_id) is False
    assert worker.pending() == []


def test_the_until_of_a_submission_is_remembered_for_the_scheduler(stub_worker, pipe):
    worker, run = stub_worker
    job_id = pipe.new_job()
    worker.submit(job_id, "render")
    assert run.started.wait(5)
    assert pipe.db.get_job(job_id).flags["run_until"] == "render"


# ------------------------------------------------------------------------------- cancellation
def test_stop_cancels_the_active_job_through_its_token(stub_worker, pipe):
    worker, run = stub_worker
    job_id = pipe.new_job()
    worker.submit(job_id)
    assert run.started.wait(5)
    job = worker.stop(job_id)
    assert job.state is JobState.CANCELLED
    # the stage is aborted through the per-job token, not by waiting for it to finish
    assert wait_for(lambda: run.cancelled == [job_id] or None, 5), "the cancel token never arrived"
    assert run.finished == []


def test_stop_of_a_queued_job_drops_it_from_the_queue_and_cancels_it(stub_worker, pipe):
    worker, run = stub_worker
    active, queued = pipe.new_job("active"), pipe.new_job("queued")
    worker.submit(active)
    assert run.started.wait(5)
    worker.submit(queued)

    job = worker.stop(queued)
    assert job.state is JobState.CANCELLED and job.flags["cancelled_in"] == "CREATED"
    assert worker.pending() == []
    assert queued not in [j for j, _ in run.calls]  # it never ran
    run.release.set()
    assert wait_for(lambda: run.finished == [active] or None, 10)


def test_shutdown_cancels_the_active_job_so_the_workspace_survives(stub_worker, pipe):
    worker, run = stub_worker
    job_id = pipe.new_job()
    worker.submit(job_id)
    assert run.started.wait(5)
    worker.shutdown(timeout=10)
    assert run.cancelled == [job_id]
    assert pipe.db.get_job(job_id).state is JobState.CANCELLED


# -------------------------------------------------------------------------------- scheduler
def _park(pipe, job_id: str, *, retry_in_s: float, stage: str = "SPEC") -> None:
    retry_at = (datetime.now(UTC) + timedelta(seconds=retry_in_s)).isoformat(timespec="seconds")
    pipe.db.set_flags(job_id, quota={"stage": stage, "retry_at": retry_at.replace("+00:00", "Z")})
    pipe.db.transition(job_id, JobState.WAITING_QUOTA, {"stage": stage})


def test_a_parked_job_is_resumed_when_its_backoff_has_elapsed(stub_worker, pipe):
    _, run = stub_worker
    job_id = pipe.new_job()
    _park(pipe, job_id, retry_in_s=-60)
    assert run.started.wait(5), "the scheduler tick never picked the parked job up"
    assert [j for j, _ in run.calls] == [job_id]


def test_a_parked_job_whose_retry_is_in_the_future_is_left_alone(stub_worker, pipe):
    _, run = stub_worker
    job_id = pipe.new_job()
    _park(pipe, job_id, retry_in_s=3600)
    assert not run.started.wait(1.0)
    assert run.calls == []
    assert pipe.db.get_job(job_id).state is JobState.WAITING_QUOTA


# ---------------------------------------------------------------------------- reconciliation
def test_jobs_left_working_by_a_dead_process_are_flagged_and_not_resumed(pipe):
    """The UI reports ``stale_runner``; the human decides whether to resume (§21.1)."""
    job_id = pipe.new_job()
    pipe.db.transition(job_id, JobState.AUTHOR, {"by": "test"})
    pipe.db.set_flags(job_id, runner_pid=2**22 + 4321, queued=True)  # dead pid from last run
    run = StubRun()
    worker = PipelineWorker(pipe.db, pipe.cfg, get_paths(), tick_s=0.05, run=run)
    worker.start()
    try:
        assert not run.started.wait(0.5)
        flags = pipe.db.get_job(job_id).flags
        assert flags["stale_runner"] is True
        assert "runner_pid" not in flags and "queued" not in flags
        assert pipe.db.get_job(job_id).state is JobState.AUTHOR
    finally:
        run.release.set()
        worker.shutdown(timeout=10)


# ----------------------------------------------------------------------------- announcements
def test_a_not_implemented_result_is_announced_as_events_not_as_a_failure(pipe):
    job_id = pipe.new_job()
    ctx = RunContext(job_id=job_id, db=pipe.db, cfg=pipe.cfg, paths=get_paths())
    PipelineWorker._announce(
        ctx,
        {"state": "UPLOADING", "not_implemented": True, "error": "stage UPLOADING is not ready"},
    )
    kinds = [(e.kind, e.detail) for e in pipe.db.events(job_id) if e.kind != "state"]
    assert [k for k, _ in kinds] == ["render_progress", "error"]
    assert kinds[0][1]["phase"] == "unavailable"
    assert kinds[1][1] == {"stage": "UPLOADING", "message": "stage UPLOADING is not ready"}
    assert pipe.db.get_job(job_id).state is JobState.CREATED  # untouched


def test_a_plain_result_is_not_announced(pipe):
    job_id = pipe.new_job()
    ctx = RunContext(job_id=job_id, db=pipe.db, cfg=pipe.cfg, paths=get_paths())
    PipelineWorker._announce(ctx, {"state": "AWAITING_APPROVAL", "error": None})
    assert [e.kind for e in pipe.db.events(job_id)] == ["state"]


def test_stage_implemented_knows_which_stages_exist():
    assert stage_implemented(JobState.SPEC) is True
    assert stage_implemented(JobState.CANCELLED) is False  # not a stage at all


# --------------------------------------------------------------------------- DoD (b) via HTTP
@pytest.mark.slow
def test_stop_during_author_kills_the_cli_process_group_and_resume_completes(ui, fast_heavy):
    ui.pipe.claude.scenario("scene_author:hang,ok")
    job_id = ui.create()
    state = ui.pipe.claude.state
    assert wait_for(lambda: (state / "pid").is_file() or None, 60), "the fake CLI never started"
    pids = [int((state / name).read_text()) for name in ("pid", "child_pid")]
    assert all(pid_alive(p) for p in pids)
    ui.wait_state(job_id, "AUTHOR")

    t0 = time.monotonic()
    r = ui.client.post(f"/api/jobs/{job_id}/stop")
    took = time.monotonic() - t0
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "CANCELLED"
    assert r.json()["flags"]["cancelled_in"] == "AUTHOR"
    assert took < 15, f"stop took {took:.1f}s"
    assert wait_for(lambda: (not any(pid_alive(p) for p in pids)) or None, 15), pids
    assert (ui.pipe.job_dir(job_id) / "spec.json").is_file()  # workspace kept
    assert list((ui.pipe.job_dir(job_id) / "scene").iterdir()) == []  # partial output removed

    ui.pipe.claude.scenario("ok")
    assert ui.client.post(f"/api/jobs/{job_id}/resume").status_code == 202
    ui.wait_state(job_id, "AWAITING_APPROVAL", timeout_s=120)
    states = ui.pipe.states(job_id)
    assert states[states.index("CANCELLED") + 1] == "AUTHOR"


@pytest.mark.slow
def test_stop_during_a_render_leaves_no_partial_final_mp4_and_resume_completes(
    ui, fast_heavy, render_stage
):
    render_stage(steps=400, step_s=0.02)  # ~8 s of "rendering" to cancel into
    job_id = ui.pipe.new_job()
    render_dir = ui.pipe.job_dir(job_id) / "render"
    ui.pipe.db.transition(job_id, JobState.AWAITING_APPROVAL, {"by": "test"})

    assert ui.client.post(f"/api/jobs/{job_id}/render", json={"hours": 1}).status_code == 202
    ui.wait_state(job_id, "RENDERING")
    assert wait_for(lambda: (render_dir / "final.mp4.part").is_file() or None, 30)

    r = ui.client.post(f"/api/jobs/{job_id}/stop")
    assert r.status_code == 200 and r.json()["state"] == "CANCELLED"
    assert ui.row(job_id).flags["cancelled_in"] == "RENDERING"
    assert not (render_dir / "final.mp4").exists(), "a partial render was left in place"
    assert not list(render_dir.glob("*.part")), "the aborted stage left its temp file behind"
    assert ui.job(job_id)["has_final"] is False

    render_stage(steps=1)  # the retry is quick
    assert ui.client.post(f"/api/jobs/{job_id}/render", json={"hours": 1}).status_code == 202
    ui.wait_state(job_id, "PACKAGED", timeout_s=60)
    assert (render_dir / "final.mp4").is_file()
    assert ui.job(job_id)["has_final"] is True


@pytest.mark.slow
def test_a_second_start_is_queued_and_runs_after_the_first(ui, fast_heavy, render_stage):
    """§21.1: one active job, further Starts queue and run when the slot frees up.

    The occupying job is a render so the slot is held deterministically.
    """
    render_stage(steps=300, step_s=0.02)  # ~6 s in the slot
    first = ui.pipe.new_job("a long render")
    ui.pipe.db.transition(first, JobState.AWAITING_APPROVAL, {"by": "test"})
    assert ui.client.post(f"/api/jobs/{first}/render", json={"hours": 1}).status_code == 202
    ui.wait_state(first, "RENDERING")

    r = ui.client.post("/api/jobs", json={"prompt": "rain on a mountain hut window"})
    assert r.status_code == 201, r.text
    second = r.json()["id"]
    assert r.json()["queued"] is True, "a second Start must wait for the active job"
    assert ui.row(second).state is JobState.CREATED
    assert ui.worker.pending() == [second]
    listed = {j["id"]: j for j in ui.jobs()}
    assert listed[second]["queued"] is True and listed[first]["queued"] is False

    ui.wait_state(first, "PACKAGED", timeout_s=60)
    ui.wait_state(second, "AWAITING_APPROVAL", timeout_s=180)
    assert ui.job(second)["queued"] is False
    assert ui.pipe.states(second)[-1] == "AWAITING_APPROVAL"


@pytest.mark.slow
def test_creating_a_job_while_an_llm_stage_runs_leaves_both_jobs_intact(ui, fast_heavy):
    """Creating a job writes ``jobs/<new-id>/input.json`` while another job's `claude` call is in
    flight. That used to trip the running job's sandbox and FAIL it; sibling workspaces are now
    reported as ``foreign`` instead (D-036)."""
    # the second spec must be a genuinely different concept, or DEDUP rejects it (correctly)
    ui.pipe.claude.scenario("ok,spec_rainy_train")
    first = ui.create("night shift in an orbital observatory")
    second = ui.create("rain on a mountain hut window")  # while `first` is in SPEC
    state = ui.wait_state(first, "AWAITING_APPROVAL", "FAILED", timeout_s=120)
    assert state == "AWAITING_APPROVAL", ui.row(first).error
    assert (ui.pipe.job_dir(second) / "input.json").is_file()
    ui.wait_state(second, "AWAITING_APPROVAL", timeout_s=180)

    # no LLM call of the running job was blamed for the sibling workspace; anything it did notice
    # there is reported as `foreign`, never as a violation (D-036; the sandbox unit tests cover
    # the reporting itself deterministically, this one covers the end-to-end outcome)
    sandbox = read_json(ui.pipe.job_dir(first) / "reports" / "sandbox.json")
    assert all(not e["violations"] for e in sandbox["history"]), sandbox["history"]
    foreign = [p for e in sandbox["history"] for p in e.get("foreign", [])]
    assert all(p.startswith("jobs/") for p in foreign), foreign
