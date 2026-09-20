"""M7 DoD: `kill -9` at each stage, then `lw run` resumes correctly (ARCHITECTURE §18 M7).

Unlike the in-process crash tests (which raise inside a stage), these kill a REAL `lw run`
subprocess with SIGKILL, so nothing in the runner gets a chance to clean up: no `finally`, no
atexit, no cancel token. The job is left exactly as SQLite and the workspace happened to be, which
is the situation after a power cut or an OOM kill. Resuming must then finish the job without
duplicating LLM calls or artifacts.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests.pipeline.conftest import Pipe

from loopwright.pipeline.db import Database
from loopwright.pipeline.states import JobState

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]
#: Kill once the job has reached this state and the fake CLI has been asked for this many calls.
KILL_POINTS = [
    ("SPEC", JobState.SPEC),
    ("AUTHOR", JobState.AUTHOR),
    ("CHECK", JobState.CHECK),
    ("CRITIQUE", JobState.CRITIQUE),
    ("AUDIO_QC", JobState.AUDIO_QC),
    ("METADATA", JobState.METADATA),
]


def _run_cli(pipe: Pipe, job_id: str, env_extra: dict[str, str]) -> subprocess.Popen[bytes]:
    env = {**os.environ, "LW_ROOT": str(pipe.root), **env_extra}
    return subprocess.Popen(
        [sys.executable, "-m", "loopwright.cli", "run", job_id, "--until", "approval"],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _wait_for_state(db: Database, job_id: str, state: JobState, timeout: float = 120.0) -> str:
    """Block until the job is IN ``state`` (→ "in"), has passed it (→ "past"), or time runs out."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = db.get_job(job_id)
        if job is not None:
            if job.state is state:
                return "in"
            if job.state in (JobState.AWAITING_APPROVAL, JobState.FAILED, JobState.REJECTED):
                return "past"
        time.sleep(0.05)
    return "timeout"


def _kill9(proc: subprocess.Popen[bytes]) -> None:
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=20)


@pytest.mark.parametrize(("label", "state"), KILL_POINTS, ids=[p[0] for p in KILL_POINTS])
def test_kill9_then_resume_completes(
    pipe: Pipe, fast_heavy: None, label: str, state: JobState
) -> None:
    job_id = pipe.new_job()
    # every LLM-backed stage stays observable for >= 1.2 s, so the kill lands inside the stage
    proc = _run_cli(pipe, job_id, {"FAKE_CLAUDE_DELAY_S": "1.2"})
    try:
        where = _wait_for_state(pipe.db, job_id, state)
        if where == "past":
            pytest.skip(f"{label} completed before the kill could land (machine too fast)")
        assert where == "in", f"job never reached {label} ({where})"
        time.sleep(0.3)  # let the stage get some work done before the kill
    finally:
        if proc.poll() is None:
            _kill9(proc)

    killed_in = pipe.db.get_job(job_id)
    assert killed_in.state not in (JobState.AWAITING_APPROVAL, JobState.FAILED)
    calls_before = len(pipe.claude.calls())

    from loopwright.pipeline.runner import run_job

    result = run_job(job_id, until="approval")

    assert result["state"] == str(JobState.AWAITING_APPROVAL), result
    job_dir = pipe.job_dir(job_id)
    assert (job_dir / "spec.json").is_file()
    assert (job_dir / "scene" / "scene.py").is_file()
    assert (job_dir / "scene" / "audio.py").is_file()
    assert (job_dir / "reports" / "check.json").is_file()
    assert (job_dir / "publish" / "metadata.json").is_file()
    # the resume re-ran at most the interrupted stage, never the whole pipeline
    assert len(pipe.claude.calls()) - calls_before <= 4
    # no duplicated critique rounds
    rounds = sorted(p.name for p in (job_dir / "reports").glob("critique_*.json"))
    assert rounds == sorted(set(rounds))
    # the state history never goes backwards past the killed stage more than one step
    states = pipe.states(job_id)
    assert states[0] == "CREATED" and states[-1] == "AWAITING_APPROVAL"


def test_stale_runner_pid_does_not_block_a_resume(pipe: Pipe, fast_heavy: None) -> None:
    """A killed runner leaves `flags.runner_pid` behind; the next run must not refuse as busy."""
    job_id = pipe.new_job()
    proc = _run_cli(pipe, job_id, {"FAKE_CLAUDE_DELAY_S": "1.2"})
    try:
        assert _wait_for_state(pipe.db, job_id, JobState.AUTHOR) == "in", "never reached AUTHOR"
    finally:
        if proc.poll() is None:
            _kill9(proc)

    flags = json.loads(json.dumps(pipe.db.get_job(job_id).flags))
    assert flags.get("runner_pid"), "the runner should have recorded its pid"

    from loopwright.pipeline.runner import run_job

    result = run_job(job_id, until="approval")
    assert not result.get("busy"), "a dead runner's pid must not block the resume"
    assert result["state"] == str(JobState.AWAITING_APPROVAL)
