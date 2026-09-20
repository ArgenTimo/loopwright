"""Pipeline runner: happy path, stop points, crash/cancel/quota resume, loops and rejections.

Everything runs against the fake `claude` CLI (real subprocess, real files) on an isolated root.
Outcomes are asserted from the workspace, the jobs table and the events table.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.fakes.claude_fixture import pid_alive

from loopwright.pipeline import stages
from loopwright.pipeline.review import approve_job
from loopwright.pipeline.runner import (
    parse_iso,
    quota_backoff_s,
    quota_due,
    request_cancel,
    run_job,
    stop_job,
)
from loopwright.pipeline.states import JobState
from loopwright.schema.spec import validate_spec_file

MAIN = [
    "CREATED",
    "SPEC",
    "DEDUP",
    "AUTHOR",
    "CHECK",
    "CRITIQUE",
    "AUDIO",
    "AUDIO_QC",
    "METADATA",
    "AWAITING_APPROVAL",
]
HAPPY_ROLES = ["spec_writer", "scene_author", "critic", "metadata_writer"]
LLM_STAGES = [JobState.SPEC, JobState.AUTHOR, JobState.CRITIQUE, JobState.METADATA]
ALL_STAGES = [
    JobState.SPEC,
    JobState.DEDUP,
    JobState.AUTHOR,
    JobState.CHECK,
    JobState.CRITIQUE,
    JobState.AUDIO,
    JobState.AUDIO_QC,
    JobState.METADATA,
]


def _wait_for(predicate, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------------------------- happy path
def test_happy_path_reaches_approval_with_all_outputs(pipe, fast_heavy):
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))

    assert res == {
        "job_id": job_id,
        "state": "AWAITING_APPROVAL",
        "flags": res["flags"],
        "error": None,
    }
    assert "runner_pid" not in res["flags"] and "stop_requested" not in res["flags"]
    assert pipe.states(job_id) == MAIN
    assert pipe.roles_called() == HAPPY_ROLES

    jd = pipe.job_dir(job_id)
    spec, errors = validate_spec_file(jd / "spec.json")
    assert spec is not None, errors
    assert spec.publish is not None and spec.publish.title
    for rel in (
        "scene/scene.py",
        "scene/audio.py",
        "scene/NOTES.md",
        "reports/spec.json",
        "reports/dedup.json",
        "reports/author_1.json",
        "reports/check.json",
        "reports/critique_1.json",
        "reports/audio_qc.json",
        "reports/sandbox.json",
        "preview/contact.png",
        "preview/key_7.png",
        "preview/audio_excerpt.flac",
        "preview/preview.mp4",
        "publish/metadata.json",
    ):
        assert (jd / rel).is_file(), rel
    # M5: the registry exists, so DEDUP really runs (it was a recorded skip before M5). The first
    # job in an empty registry passes without a judge call and is registered as a candidate.
    dedup = json.loads((jd / "reports/dedup.json").read_text())
    assert dedup["rejected"] is False and dedup["judged"] is False and dedup["neighbours"] == []
    assert dedup["registered_slug"] == spec.slug
    assert [(r.slug, r.job_id, r.status) for r in pipe.db.registry_rows()] == [
        (spec.slug, job_id, "candidate")
    ]
    assert json.loads((jd / "reports/critique_1.json").read_text())["computed_pass"] is True
    assert not list(jd.rglob("*.part*"))

    job = pipe.db.get_job(job_id)
    assert job.slug == spec.slug and job.purpose == spec.purpose
    assert job.title == spec.publish.title

    logs = sorted(p.name for p in (jd / "llm").glob("*.json"))
    assert [n.split("_", 1)[1].removesuffix(".json") for n in logs] == HAPPY_ROLES
    for call in pipe.claude.calls():
        assert call["env"]["LW_RUNTIME"] == "1"
        assert call["cwd"] == str(jd)


def test_events_tell_the_story_in_order(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, ctx=pipe.ctx(job_id))
    events = pipe.db.events(job_id)
    assert [e.seq for e in events] == sorted(e.seq for e in events)

    def first(pred) -> int:
        return next(i for i, e in enumerate(events) if pred(e))

    to_author = first(lambda e: e.kind == "state" and e.to_state == "AUTHOR")
    to_check = first(lambda e: e.kind == "state" and e.to_state == "CHECK")
    author_llm = [
        i for i, e in enumerate(events) if e.kind == "llm" and e.detail["role"] == "scene_author"
    ]
    assert len(author_llm) >= 2  # start + end
    assert to_author < author_llm[0] and author_llm[-1] < to_check
    assert events[author_llm[-1]].detail["status"] == "ok"

    artifacts = [e.detail["path"] for e in events if e.kind == "artifact"]
    for expected in (
        "spec.json",
        "reports/author_1.json",
        "reports/check.json",
        "preview/contact.png",
        "preview/motion.png",
        "preview/seam.png",
        *[f"preview/key_{k}.png" for k in range(8)],
        "reports/critique_1.json",
        "reports/audio_qc.json",
        "preview/preview.mp4",
        "publish/metadata.json",
    ):
        assert expected in artifacts, expected
    assert artifacts.index("preview/key_0.png") < artifacts.index("reports/critique_1.json")
    progress = [e.detail for e in events if e.kind == "progress"]
    assert {p["stage"] for p in progress} >= {"SPEC", "AUTHOR", "CHECK", "AUDIO_QC", "METADATA"}
    assert all({"stage", "current", "total", "label", "eta_s"} <= set(p) for p in progress)


def test_until_stop_points_then_continue(pipe, fast_heavy):
    job_id = pipe.new_job()
    res = run_job(job_id, until="spec", ctx=pipe.ctx(job_id))
    assert res["state"] == "DEDUP"  # SPEC completed; the next stage has not started
    assert pipe.roles_called() == ["spec_writer"]
    assert (pipe.job_dir(job_id) / "spec.json").is_file()

    res = run_job(job_id, until="check", ctx=pipe.ctx(job_id))
    assert res["state"] == "CRITIQUE"
    assert pipe.roles_called() == ["spec_writer", "scene_author"]
    assert (pipe.job_dir(job_id) / "preview" / "contact.png").is_file()

    res = run_job(job_id, until="approval", ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert pipe.roles_called() == HAPPY_ROLES
    assert pipe.states(job_id) == MAIN

    # running an already waiting job is a no-op
    before = pipe.db.last_event_seq()
    assert run_job(job_id, ctx=pipe.ctx(job_id))["state"] == "AWAITING_APPROVAL"
    assert [e.kind for e in pipe.db.events(job_id, after_seq=before)] == []


def test_unknown_until_is_a_programming_error(pipe):
    with pytest.raises(ValueError, match="until"):
        run_job(pipe.new_job(), until="forever", ctx=None)


def test_run_job_without_ctx_builds_its_own(pipe, fast_heavy):
    job_id = pipe.new_job()
    res = run_job(job_id, until="spec")
    assert res["state"] == "DEDUP"


# ----------------------------------------------------------------------------- crash resume
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("stage", ALL_STAGES, ids=str)
def test_resume_after_crash_in_any_stage(pipe, fast_heavy, monkeypatch, stage, when):
    """A stage that dies before doing anything, or after doing everything but before the state
    transition, is re-entered by the next run_job; finished LLM work is not paid for twice."""
    real = stages.STAGES[stage]
    crashed = []

    def crashing(ctx):
        if crashed:
            return real(ctx)
        crashed.append(True)
        if when == "after":
            real(ctx)
        raise RuntimeError("simulated crash")

    monkeypatch.setitem(stages.STAGES, stage, crashing)
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED"
    assert res["error"] == f"{stage}: simulated crash"
    assert res["flags"]["failed_in"] == str(stage)
    errors = [e.detail for e in pipe.db.events(job_id, kinds={"error"})]
    assert errors == [{"stage": str(stage), "message": "simulated crash"}]

    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL", res
    assert res["error"] is None and "failed_in" not in res["flags"]
    assert pipe.db.get_job(job_id).error is None
    assert pipe.roles_called() == HAPPY_ROLES  # nothing called twice, even for when="after"
    jd = pipe.job_dir(job_id)
    assert sorted(p.name for p in (jd / "reports").glob("author_*.json")) == ["author_1.json"]
    assert sorted(p.name for p in (jd / "reports").glob("critique_*.json")) == ["critique_1.json"]
    states = pipe.states(job_id)
    assert states[states.index("FAILED") + 1] == str(stage)


def test_job_left_in_a_working_state_by_a_killed_process_reruns_that_stage(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, until="check", ctx=pipe.ctx(job_id))
    # kill -9 during CRITIQUE: state says CRITIQUE, a dead pid still claims the job
    pipe.db.set_flags(job_id, runner_pid=2**22 + 12345)
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"


def test_second_runner_is_refused_while_the_first_is_alive(pipe, fast_heavy):
    job_id = pipe.new_job()
    pipe.db.set_flags(job_id, runner_pid=os.getppid())  # some other live process
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["busy"] is True and res["state"] == "CREATED"
    assert "already being run" in res["error"]
    assert pipe.roles_called() == []


# -------------------------------------------------------------------------- CHECK failures
def test_check_failure_goes_to_reviser_then_passes(pipe, fast_heavy):
    pipe.claude.scenario("author_forbidden_import,ok")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert res["flags"]["check_failures"] == 1
    assert pipe.roles_called() == [
        "spec_writer",
        "scene_author",
        "scene_reviser",
        "critic",
        "metadata_writer",
    ]
    states = pipe.states(job_id)
    assert states[states.index("AUTHOR") :][:4] == ["AUTHOR", "CHECK", "CHECK", "CRITIQUE"]
    jd = pipe.job_dir(job_id)
    assert "import random" not in (jd / "scene" / "scene.py").read_text()
    check = json.loads((jd / "reports" / "check.json").read_text())
    assert check["passed"] is True
    reviser = pipe.claude.calls()[2]
    assert str(jd / "reports" / "check.json") in reviser["prompt"]
    author_session = pipe.claude.calls()[1]["session_id"]
    assert reviser["argv"][reviser["argv"].index("--resume") + 1] == author_session
    assert (jd / "reports" / "author_2.json").is_file()


@pytest.mark.slow
def test_three_check_failures_fail_the_job_and_resume_gets_a_new_budget(pipe, fast_heavy):
    pipe.claude.scenario("author_forbidden_import")  # sticky: every revision is bad again
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED"
    assert res["flags"]["check_failures"] == 3 and res["flags"]["failed_in"] == "CHECK"
    assert "V2" in res["error"] and res["error"].startswith("CHECK:")
    assert pipe.roles_called().count("scene_reviser") == 2
    check = json.loads((pipe.job_dir(job_id) / "reports" / "check.json").read_text())
    v2 = next(c for c in check["checks"] if c["id"] == "V2")
    assert v2["passed"] is False

    pipe.claude.scenario("ok")
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert res["flags"]["check_failures"] == 1


# ------------------------------------------------------------------------------- critique
@pytest.mark.slow
def test_critic_revise_then_pass_uses_fresh_critic_sessions(pipe, fast_heavy):
    pipe.claude.scenario("critic_revise_then_pass")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert res["flags"]["critique_round"] == 2
    assert "critic_unresolved" not in res["flags"]
    assert "check_failures" not in res["flags"]  # a critique round is not a CHECK failure
    states = pipe.states(job_id)
    i = states.index("CRITIQUE")
    assert states[i : i + 4] == ["CRITIQUE", "CHECK", "CRITIQUE", "AUDIO"]

    jd = pipe.job_dir(job_id)
    c1 = json.loads((jd / "reports" / "critique_1.json").read_text())
    c2 = json.loads((jd / "reports" / "critique_2.json").read_text())
    assert (c1["computed_pass"], c2["computed_pass"]) == (False, True)
    calls = pipe.claude.calls()
    critics = [c for c in calls if c["role"] == "critic"]
    assert len(critics) == 2
    assert all("--resume" not in c["argv"] for c in critics)
    assert critics[0]["session_id"] != critics[1]["session_id"]
    reviser = next(c for c in calls if c["role"] == "scene_reviser")
    assert str(jd / "reports" / "critique_1.json") in reviser["prompt"]
    assert "--resume" in reviser["argv"]


@pytest.mark.slow
def test_critic_never_satisfied_continues_with_unresolved_flag(pipe, fast_heavy):
    pipe.cfg.checks.critic_max_rounds = 2
    pipe.claude.scenario("critic_revise")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert res["flags"]["critic_unresolved"] is True
    assert res["flags"]["critique_round"] == 2
    roles = pipe.roles_called()
    assert roles.count("critic") == 2 and roles.count("scene_reviser") == 1


def test_pass_is_computed_not_trusted(pipe, fast_heavy, monkeypatch):
    """A critic that says "pass" with a blocking issue does not pass."""
    from loopwright.llm.contracts import Critique, Issue
    from loopwright.pipeline.stages import critique as critique_stage

    real = critique_stage.call_role

    def lying(ctx, role, **kw):
        result = real(ctx, role, **kw)
        assert isinstance(result.parsed, Critique)
        result.parsed = result.parsed.model_copy(
            update={
                "verdict": "pass",
                "issues": [
                    Issue(id="C1-1", area="loop", severity="blocking", description="seam pops")
                ],
            }
        )
        return result

    pipe.cfg.checks.critic_max_rounds = 1
    monkeypatch.setattr(critique_stage, "call_role", lying)
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["flags"]["critic_unresolved"] is True
    saved = json.loads((pipe.job_dir(job_id) / "reports" / "critique_1.json").read_text())
    assert saved["verdict"] == "pass" and saved["computed_pass"] is False


def test_critic_reject_rejects_the_job(pipe, fast_heavy):
    pipe.claude.scenario("critic_reject")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "REJECTED"
    assert res["error"].startswith("rejected by the critic")
    assert pipe.states(job_id)[-2:] == ["CRITIQUE", "REJECTED"]
    # final: running again changes nothing
    assert run_job(job_id, ctx=pipe.ctx(job_id))["state"] == "REJECTED"
    assert pipe.roles_called().count("critic") == 1


def test_author_reject_concept_rejects_the_job(pipe, fast_heavy):
    pipe.claude.scenario("author_reject_concept")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "REJECTED"
    assert "franchise" in res["error"]
    report = json.loads((pipe.job_dir(job_id) / "reports" / "author_1.json").read_text())
    assert report["status"] == "reject_concept"
    assert pipe.states(job_id)[-2:] == ["AUTHOR", "REJECTED"]


def test_author_blocked_fails_the_job(pipe, fast_heavy):
    pipe.claude.scenario("author_blocked")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED" and res["flags"]["failed_in"] == "AUTHOR"
    assert "blocked" in res["error"]


def test_llm_crash_fails_the_stage_with_its_name(pipe, fast_heavy):
    pipe.claude.scenario("critic:crash")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED" and res["error"].startswith("CRITIQUE:")
    pipe.claude.scenario("ok")
    assert run_job(job_id, ctx=pipe.ctx(job_id))["state"] == "AWAITING_APPROVAL"


# -------------------------------------------------------------------------------- sandbox
def test_sandbox_violation_fails_and_removes_the_file(pipe, fast_heavy):
    pipe.claude.scenario("writes_outside_sandbox,ok")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    evil = pipe.root / "src" / "loopwright" / "evil.py"
    assert res["state"] == "FAILED" and res["flags"]["failed_in"] == "AUTHOR"
    assert "SANDBOX_VIOLATION" in res["error"] and "src/loopwright/evil.py" in res["error"]
    assert not evil.exists()
    assert (pipe.root / "src" / "loopwright" / "keep.py").is_file()
    jd = pipe.job_dir(job_id)
    last = json.loads((jd / "reports" / "sandbox.json").read_text())["last"]
    assert last["clean"] is False and last["violations"] == ["src/loopwright/evil.py"]
    assert last["restored"] == ["src/loopwright/evil.py"]
    quarantined = jd / "reports" / "sandbox_quarantine" / "src" / "loopwright" / "evil.py"
    assert "outside the sandbox" in quarantined.read_text()
    assert not (jd / "reports" / "author_1.json").exists()  # the call did not count

    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    check = json.loads((jd / "reports" / "check.json").read_text())
    v14 = next(c for c in check["checks"] if c["id"] == "V14")
    assert v14["passed"] is True and v14["value"] == "clean"


def test_sandbox_violation_by_the_reviser_marks_v14_failed(pipe, fast_heavy):
    pipe.claude.scenario("author_forbidden_import,writes_outside_sandbox,ok")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED" and res["flags"]["failed_in"] == "CHECK"
    assert "SANDBOX_VIOLATION" in res["error"]
    check = json.loads((pipe.job_dir(job_id) / "reports" / "check.json").read_text())
    v14 = next(c for c in check["checks"] if c["id"] == "V14")
    assert v14["passed"] is False and v14["value"] == "violation"
    assert check["passed"] is False
    assert not (pipe.root / "src" / "loopwright" / "evil.py").exists()


# ---------------------------------------------------------------------------------- quota
def test_usage_limit_parks_the_job_and_resume_finishes_it(pipe, fast_heavy):
    pipe.claude.scenario("usage_limit")
    job_id = pipe.new_job()
    t0 = datetime.now(UTC)
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "WAITING_QUOTA" and res["error"] is None
    quota = res["flags"]["quota"]
    assert quota["stage"] == "SPEC" and quota["attempts"] == 1
    wait_s = (parse_iso(quota["retry_at"]) - t0).total_seconds()
    assert 3300 <= wait_s <= 3900  # the CLI said "resets in one hour"
    assert not quota_due(pipe.db.get_job(job_id))
    assert quota_due(pipe.db.get_job(job_id), now=parse_iso(quota["retry_at"]))
    ev = pipe.db.events(job_id, kinds={"quota"})
    assert len(ev) == 1 and ev[0].detail["retry_at"] == quota["retry_at"]

    # still limited: attempts grow, the job stays parked
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "WAITING_QUOTA" and res["flags"]["quota"]["attempts"] == 2

    pipe.claude.scenario("ok")
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert "quota" not in res["flags"] and "quota_attempts" not in res["flags"]


def test_usage_limit_mid_pipeline_resumes_in_the_same_stage(pipe, fast_heavy):
    pipe.claude.scenario("critic:usage_limit_json,ok")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "WAITING_QUOTA" and res["flags"]["quota"]["stage"] == "CRITIQUE"
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    states = pipe.states(job_id)
    assert states[states.index("WAITING_QUOTA") + 1] == "CRITIQUE"
    assert pipe.roles_called().count("scene_author") == 1


def test_quota_backoff_doubles_from_30_min_to_5_h():
    assert [quota_backoff_s(n) for n in (1, 2, 3, 4, 5, 9)] == [
        1800,
        3600,
        7200,
        14400,
        18000,
        18000,
    ]
    assert quota_backoff_s(3, retry_after_s=600) == 600
    assert quota_backoff_s(1, retry_after_s=10) == 60
    assert quota_backoff_s(1, retry_after_s=10**6) == 18000


# ---------------------------------------------------------------------------- cancellation
def _run_in_thread(pipe, job_id, cancel):
    box: dict = {}

    def target():
        box["res"] = run_job(job_id, ctx=pipe.ctx(job_id, cancel))
        pipe.db.close()

    t = threading.Thread(target=target)
    t.start()
    return t, box


def _hang_pids(state: Path) -> list[int]:
    return [int((state / n).read_text()) for n in ("pid", "child_pid")]


@pytest.mark.parametrize("how", ["token", "db_flag"])
def test_cancel_during_author_kills_the_cli_and_resume_completes(pipe, fast_heavy, how):
    pipe.claude.scenario("scene_author:hang,ok")
    job_id = pipe.new_job()
    cancel = threading.Event()
    t, box = _run_in_thread(pipe, job_id, cancel)
    assert _wait_for((pipe.claude.state / "pid").is_file)  # written after child_pid
    pids = _hang_pids(pipe.claude.state)
    assert all(pid_alive(p) for p in pids)
    # the model got as far as a half-written scene
    (pipe.job_dir(job_id) / "scene" / "scene.py").write_text("def build(sc):\n    retur")

    t0 = time.monotonic()
    if how == "token":
        cancel.set()  # UI worker
    else:
        request_cancel(pipe.db, job_id)  # `lw stop` from another process
    t.join(timeout=30)
    took = time.monotonic() - t0
    assert not t.is_alive()
    assert took < 8.0, f"cancel took {took:.1f}s"

    res = box["res"]
    assert res["state"] == "CANCELLED" and res["flags"]["cancelled_in"] == "AUTHOR"
    assert "stop_requested" not in res["flags"] and "runner_pid" not in res["flags"]
    assert _wait_for(lambda: not any(pid_alive(p) for p in pids), 10)
    assert list((pipe.job_dir(job_id) / "scene").iterdir()) == []  # partial output removed
    assert (pipe.job_dir(job_id) / "spec.json").is_file()  # workspace kept
    statuses = [e.detail["status"] for e in pipe.db.events(job_id, kinds={"llm"})]
    assert statuses[-1] == "cancelled"

    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL" and "cancelled_in" not in res["flags"]
    states = pipe.states(job_id)
    assert states[states.index("CANCELLED") + 1] == "AUTHOR"


def test_cancel_set_before_start_cancels_without_calling_the_model(pipe, fast_heavy):
    job_id = pipe.new_job()
    cancel = threading.Event()
    cancel.set()
    res = run_job(job_id, ctx=pipe.ctx(job_id, cancel))
    assert res["state"] == "CANCELLED" and res["flags"]["cancelled_in"] == "CREATED"
    assert pipe.roles_called() == []
    assert run_job(job_id, until="spec", ctx=pipe.ctx(job_id))["state"] == "DEDUP"


def test_stop_job_on_an_orphaned_working_job_marks_it_cancelled(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, until="spec", ctx=pipe.ctx(job_id))  # left in DEDUP, nobody running it
    job = stop_job(pipe.db, job_id, wait_s=1)
    assert job.state is JobState.CANCELLED and job.flags["cancelled_in"] == "DEDUP"
    assert run_job(job_id, ctx=pipe.ctx(job_id))["state"] == "AWAITING_APPROVAL"


def test_stop_job_on_a_parked_quota_job(pipe, fast_heavy):
    pipe.claude.scenario("usage_limit")
    job_id = pipe.new_job()
    run_job(job_id, ctx=pipe.ctx(job_id))
    job = stop_job(pipe.db, job_id, wait_s=1)
    assert job.state is JobState.CANCELLED and job.flags["cancelled_in"] == "SPEC"
    assert "quota" not in job.flags


# ------------------------------------------------------------------------ beyond approval
def test_rendering_is_entered_only_after_approval_and_leads_to_packaged(pipe, fast_heavy):
    """Was "RENDERING is not implemented (M6)"; M6 landed, so this now asserts the real path.

    The heavy parts are the ``fast_heavy`` stand-ins (the real stage is covered by
    ``tests/publish/test_render_stage.py`` with real ffmpeg); what matters here is the gate:
    ``until="render"`` waits for the human, and after ``approve_job`` the runner walks
    RENDERING → PACKAGED without ever marking the job FAILED.
    """
    job_id = pipe.new_job()
    run_job(job_id, ctx=pipe.ctx(job_id))
    # not approved yet: asking for more than approval still waits for the human
    assert run_job(job_id, until="render", ctx=pipe.ctx(job_id))["state"] == "AWAITING_APPROVAL"
    approve_job(pipe.db, job_id, cfg=pipe.cfg)

    res = run_job(job_id, until="render", ctx=pipe.ctx(job_id))

    assert res["state"] == "PACKAGED", res.get("error")
    assert "not_implemented" not in res
    job = pipe.db.get_job(job_id)
    assert job.error is None and job.publish_at
    jd = pipe.job_dir(job_id)
    assert (jd / "render" / "final.mp4").is_file()
    assert (jd / "render" / "thumbnail.jpg").is_file()
    assert json.loads((jd / "reports" / "metadata_lint.json").read_text())["passed"] is True
    payload = json.loads((jd / "publish" / "metadata.json").read_text())
    assert payload["status"]["privacyStatus"] == "private"
    assert payload["status"]["publishAt"] == job.publish_at


# -------------------------------------------------------------------- the real thing (slow)
@pytest.mark.slow
def test_happy_path_with_real_checks_previews_and_audio(pipe, monkeypatch):
    monkeypatch.setenv("LW_AUDIO_QC_SECONDS", "20")
    pipe.cfg.render.workers = 4
    job_id = pipe.new_job("night shift in an orbital observatory, for focus", purpose="focus")
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL", res
    jd = pipe.job_dir(job_id)
    check = json.loads((jd / "reports" / "check.json").read_text())
    assert check["passed"] is True and len(check["checks"]) == 14
    v14 = next(c for c in check["checks"] if c["id"] == "V14")
    assert v14["value"] == "clean"
    qc = json.loads((jd / "reports" / "audio_qc.json").read_text())
    assert qc["passed"] is True
    assert (jd / "preview" / "audio_excerpt.flac").stat().st_size > 10_000
    assert (jd / "preview" / "preview.mp4").stat().st_size > 10_000
    assert not list(jd.rglob("*.part*"))
