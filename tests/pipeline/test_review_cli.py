"""Human gate: review/approve/reject/revise functions, publish slots, and the CLI commands
run/review/approve/reject/revise/stop (typer CliRunner — no stdin is ever needed)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from loopwright.cli import app
from loopwright.config import Config
from loopwright.pipeline.jobs import create_job
from loopwright.pipeline.review import (
    GateError,
    approve_job,
    next_publish_slot,
    pending_assets,
    reject_job,
    review_summary,
    revise_job,
)
from loopwright.pipeline.runner import run_job
from loopwright.pipeline.states import JobState

NOW = datetime(2026, 9, 19, 10, 0, tzinfo=UTC)


@pytest.fixture
def awaiting(pipe, fast_heavy) -> str:
    job_id = pipe.new_job()
    assert run_job(job_id, ctx=pipe.ctx(job_id))["state"] == "AWAITING_APPROVAL"
    return job_id


# ---------------------------------------------------------------------------- publish slots
def _scheduled(db, publish_at: str, state: JobState = JobState.SCHEDULED) -> None:
    job = create_job(db, f"scheduled scene {publish_at} {state}")
    db.transition(job.id, state, publish_at=publish_at)


def test_first_slot_is_today_when_the_time_is_still_ahead(db):
    assert next_publish_slot(db, Config(), now=NOW) == "2026-09-19T14:00:00Z"


def test_slot_moves_to_tomorrow_once_todays_time_has_passed(db):
    late = NOW.replace(hour=14, minute=0)
    assert next_publish_slot(db, Config(), now=late) == "2026-09-20T14:00:00Z"


def test_slots_keep_the_cadence_to_scheduled_jobs_and_fill_gaps(db):
    cfg = Config()  # cadence 2 days at 14:00 UTC
    _scheduled(db, "2026-09-19T14:00:00Z")
    _scheduled(db, "2026-09-21T14:00:00Z")
    _scheduled(db, "2026-09-27T14:00:00Z")
    assert next_publish_slot(db, cfg, now=NOW) == "2026-09-23T14:00:00Z"
    _scheduled(db, "2026-09-23T14:00:00Z")
    assert next_publish_slot(db, cfg, now=NOW) == "2026-09-25T14:00:00Z"
    _scheduled(db, "2026-09-25T14:00:00Z")
    assert next_publish_slot(db, cfg, now=NOW) == "2026-09-29T14:00:00Z"


def test_rejected_and_failed_jobs_free_their_slot(db):
    _scheduled(db, "2026-09-19T14:00:00Z", JobState.REJECTED)
    _scheduled(db, "2026-09-20T14:00:00Z", JobState.FAILED)
    assert next_publish_slot(db, Config(), now=NOW) == "2026-09-19T14:00:00Z"


def test_cadence_and_time_come_from_config(db):
    cfg = Config()
    cfg.publish.cadence_days = 7
    cfg.publish.time_utc = "06:30"
    _scheduled(db, "2026-09-20T06:30:00Z")
    assert next_publish_slot(db, cfg, now=NOW) == "2026-09-27T06:30:00Z"


# -------------------------------------------------------------------------------- functions
def test_approve_moves_to_rendering_with_the_next_slot(pipe, awaiting):
    job = approve_job(pipe.db, awaiting, cfg=pipe.cfg, now=NOW)
    assert job.state is JobState.RENDERING and job.publish_at == "2026-09-19T14:00:00Z"
    assert job.flags["approved_at"] == "2026-09-19T10:00:00Z"
    ev = pipe.db.events(awaiting, kinds={"state"})[-1]
    assert (ev.from_state, ev.to_state) == ("AWAITING_APPROVAL", "RENDERING")
    assert ev.detail == {"by": "human", "publish_at": "2026-09-19T14:00:00Z"}
    with pytest.raises(GateError, match="RENDERING"):
        approve_job(pipe.db, awaiting, cfg=pipe.cfg, now=NOW)


def test_approve_with_explicit_publish_at_is_normalised_to_utc(pipe, awaiting):
    job = approve_job(pipe.db, awaiting, "2026-10-01T16:00:00+02:00", cfg=pipe.cfg, now=NOW)
    assert job.publish_at == "2026-10-01T14:00:00Z"


@pytest.mark.parametrize("bad", ["next tuesday", "2020-01-01T00:00:00Z"])
def test_approve_refuses_unparseable_or_past_dates(pipe, awaiting, bad):
    with pytest.raises(GateError):
        approve_job(pipe.db, awaiting, bad, cfg=pipe.cfg, now=NOW)
    assert pipe.db.get_job(awaiting).state is JobState.AWAITING_APPROVAL


def test_reject_records_the_reason_and_is_final(pipe, awaiting):
    job = reject_job(pipe.db, awaiting, "too close to last week's upload")
    assert job.state is JobState.REJECTED
    assert job.error == "rejected: too close to last week's upload"
    assert job.flags["rejected_by"] == "human"
    assert run_job(awaiting, ctx=pipe.ctx(awaiting))["state"] == "REJECTED"
    with pytest.raises(GateError):
        reject_job(pipe.db, awaiting, "again")


def test_reject_needs_a_reason_and_a_stopped_job(pipe, fast_heavy):
    job_id = pipe.new_job()
    with pytest.raises(GateError, match="CREATED"):
        reject_job(pipe.db, job_id, "no")
    run_job(job_id, ctx=pipe.ctx(job_id))
    with pytest.raises(GateError, match="reason"):
        reject_job(pipe.db, job_id, "   ")


def test_revise_sends_the_note_to_the_reviser_and_returns_to_approval(pipe, awaiting):
    pipe.db.set_flags(awaiting, critic_unresolved=True, check_failures=2)
    before = len(pipe.claude.calls())
    job = revise_job(pipe.ctx(awaiting), "make the planet 20% larger; dim the console LEDs")
    assert job.state is JobState.AUTHOR and job.flags["revise_note"].startswith("make the planet")
    assert "check_failures" not in job.flags and "critic_unresolved" not in job.flags

    res = run_job(awaiting, ctx=pipe.ctx(awaiting))
    assert res["state"] == "AWAITING_APPROVAL"
    assert "revise_note" not in res["flags"] and res["flags"]["revisions"] == 1
    new_calls = pipe.claude.calls()[before:]
    assert [c["role"] for c in new_calls] == ["scene_reviser", "critic"]  # metadata is kept
    assert "make the planet 20% larger" in new_calls[0]["prompt"]
    assert "--resume" in new_calls[0]["argv"]
    states = pipe.states(awaiting)
    i = len(states) - 1 - states[::-1].index("AUTHOR")
    assert states[i:] == [
        "AUTHOR",
        "CHECK",
        "CRITIQUE",
        "AUDIO",
        "AUDIO_QC",
        "METADATA",
        "AWAITING_APPROVAL",
    ]
    assert (pipe.job_dir(awaiting) / "reports" / "critique_2.json").is_file()


def test_revision_gets_a_fresh_critic_budget(pipe, fast_heavy):
    pipe.cfg.checks.critic_max_rounds = 1
    pipe.claude.scenario("critic_revise")
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["flags"]["critic_unresolved"] is True and res["flags"]["critique_round"] == 1
    pipe.claude.scenario("ok")
    revise_job(pipe.ctx(job_id), "fix what the critic said")
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert res["flags"]["critique_round"] == 2 and "critic_unresolved" not in res["flags"]


def test_revise_is_refused_without_a_scene_or_in_the_wrong_state(pipe, fast_heavy):
    job_id = pipe.new_job()
    with pytest.raises(GateError, match="CREATED"):
        revise_job(pipe.ctx(job_id), "note")
    pipe.claude.scenario("spec_writer:crash")
    run_job(job_id, ctx=pipe.ctx(job_id))  # FAILED before any scene exists
    with pytest.raises(GateError, match="no scene yet"):
        revise_job(pipe.ctx(job_id), "note")
    with pytest.raises(GateError, match="needs a note"):
        revise_job(pipe.ctx(job_id), " ")


def test_revise_a_job_that_failed_after_authoring(pipe, fast_heavy):
    pipe.claude.scenario("author_forbidden_import")
    job_id = pipe.new_job()
    assert run_job(job_id, ctx=pipe.ctx(job_id))["state"] == "FAILED"
    pipe.claude.scenario("ok")
    revise_job(pipe.ctx(job_id), "do not import random; use sc.rng")
    assert run_job(job_id, ctx=pipe.ctx(job_id))["state"] == "AWAITING_APPROVAL"
    assert pipe.db.get_job(job_id).error is None


# ---------------------------------------------------------------------------------- summary
def test_review_summary_has_everything_the_gate_needs(pipe, awaiting):
    s = review_summary(pipe.db, awaiting, cfg=pipe.cfg)
    spec = json.loads((pipe.job_dir(awaiting) / "spec.json").read_text())
    assert s["concept"] == spec["concept"] and s["purpose"] == "focus"
    assert s["palette"] == spec["palette"]["ramps"]
    assert s["critique"]["computed_pass"] is True and s["critique"]["round"] == 1
    assert set(s["critique"]["scores"]) >= {"composition", "atmosphere"}
    assert s["audio_qc"]["passed"] is True and s["audio_qc"]["checks"][0]["id"] == "A1"
    assert s["metadata"]["title"] == spec["publish"]["title"]
    assert s["preview"] == str(pipe.job_dir(awaiting) / "preview" / "preview.mp4")
    assert s["pending_assets"] == []
    assert s["suggested_publish_at"].endswith("T14:00:00Z")
    json.dumps(s)  # the UI serialises it as is


def test_pending_assets_come_from_a10_until_they_are_approved(pipe, awaiting):
    from loopwright.audio.assets import AssetInfo, AssetLibrary

    lib = AssetLibrary(pipe.root / "assets" / "audio")
    (pipe.root / "assets" / "audio" / "fs_rain.flac").write_bytes(b"fLaC")
    lib.add(
        AssetInfo(
            id="fs_rain",
            file="fs_rain.flac",
            tags=("rain",),
            duration_s=30.0,
            sr=48000,
            channels=2,
            source_url="https://freesound.org/s/1/",
            status="pending",
        )
    )
    qc_path = pipe.job_dir(awaiting) / "reports" / "audio_qc.json"
    qc = json.loads(qc_path.read_text())
    qc["checks"].append(
        {"id": "A10", "name": "asset license", "passed": True, "details": {"pending": ["fs_rain"]}}
    )
    qc_path.write_text(json.dumps(qc))
    got = pending_assets(pipe.job_dir(awaiting))
    assert [a["id"] for a in got] == ["fs_rain"] and got[0]["source_url"].startswith("https://")
    AssetLibrary(pipe.root / "assets" / "audio").approve("fs_rain")
    assert pending_assets(pipe.job_dir(awaiting)) == []


# -------------------------------------------------------------------------------------- CLI
def test_cli_review_prints_one_screen_and_never_opens_without_a_tty(pipe, awaiting, cli_runner):
    out = cli_runner.invoke(app, ["review", awaiting])
    assert out.exit_code == 0, out.output
    text = out.output
    spec = json.loads((pipe.job_dir(awaiting) / "spec.json").read_text())
    for needle in (
        awaiting,
        "[AWAITING_APPROVAL]",
        spec["concept"][:40],
        spec["palette"]["ramps"]["void"][0],
        "critic  : round 1",
        "PASS",
        "audio QC: 1/1 passed",
        "pending assets: none",
        spec["publish"]["title"],
        "preview/preview.mp4",
        f"lw approve {awaiting}",
    ):
        assert needle in text, needle
    assert len(text.splitlines()) <= 45
    as_json = cli_runner.invoke(app, ["review", awaiting, "--json", "--no-open"])
    assert json.loads(as_json.output)["job"]["id"] == awaiting


def test_cli_approve_reject_and_errors(pipe, awaiting, cli_runner):
    bad = cli_runner.invoke(app, ["approve", awaiting, "--publish-at", "yesterday"])
    assert bad.exit_code == 2 and "ISO-8601" in bad.output
    ok = cli_runner.invoke(app, ["approve", awaiting, "--publish-at", "2031-01-05T14:00:00Z"])
    assert ok.exit_code == 0 and "RENDERING" in ok.output
    assert pipe.db.get_job(awaiting).publish_at == "2031-01-05T14:00:00Z"
    again = cli_runner.invoke(app, ["approve", awaiting])
    assert again.exit_code == 2
    assert cli_runner.invoke(app, ["approve", "nope"]).exit_code == 2

    # M5: the default fake spec would be a duplicate of `awaiting` and stop at DEDUP.
    pipe.claude.scenario("spec_rainy_train")
    other = pipe.new_job("a second scene about rain on a tin roof")
    run_job(other, ctx=pipe.ctx(other))
    assert pipe.db.get_job(other).state is JobState.AWAITING_APPROVAL
    assert cli_runner.invoke(app, ["reject", other]).exit_code == 2  # --reason is required
    rej = cli_runner.invoke(app, ["reject", other, "--reason", "not this week"])
    assert rej.exit_code == 0 and pipe.db.get_job(other).state is JobState.REJECTED


def test_cli_revise_runs_until_approval_again(pipe, awaiting, cli_runner):
    out = cli_runner.invoke(app, ["revise", awaiting, "--note", "warmer city lights"])
    assert out.exit_code == 0, out.output
    assert "AWAITING_APPROVAL" in out.output
    assert "warmer city lights" in pipe.claude.calls()[-2]["prompt"]

    queued = cli_runner.invoke(app, ["revise", awaiting, "--note", "again", "--no-run"])
    assert queued.exit_code == 0 and pipe.db.get_job(awaiting).state is JobState.AUTHOR


def test_cli_run_resumes_and_reports_exit_codes(pipe, fast_heavy, cli_runner):
    job_id = pipe.new_job()
    assert cli_runner.invoke(app, ["run", job_id, "--until", "nonsense"]).exit_code == 2
    pipe.claude.scenario("usage_limit")
    out = cli_runner.invoke(app, ["run", job_id])
    assert out.exit_code == 4 and "WAITING_QUOTA" in out.output
    pipe.claude.scenario("critic:crash")
    out = cli_runner.invoke(app, ["run", job_id])
    assert out.exit_code == 1 and "FAILED" in out.output and "CRITIQUE:" in out.output
    pipe.claude.scenario("ok")
    out = cli_runner.invoke(app, ["run", job_id, "--json"])
    assert out.exit_code == 0
    assert json.loads(out.output)["state"] == "AWAITING_APPROVAL"


def test_cli_stop(pipe, fast_heavy, cli_runner):
    job_id = pipe.new_job()
    run_job(job_id, until="spec", ctx=pipe.ctx(job_id))
    out = cli_runner.invoke(app, ["stop", job_id])
    assert out.exit_code == 0 and "CANCELLED" in out.output
    assert pipe.db.get_job(job_id).flags["cancelled_in"] == "DEDUP"
    assert cli_runner.invoke(app, ["stop", job_id]).exit_code == 0  # idempotent
    run_job(job_id, ctx=pipe.ctx(job_id))
    out = cli_runner.invoke(app, ["stop", job_id])  # waiting for a human: nothing to stop
    assert out.exit_code == 2 and "nothing to stop" in out.output


def test_review_summary_carries_full_check_tables_and_the_layers_plan(pipe, fast_heavy) -> None:
    """§21.2: the Details drawer renders check.json and audio_qc.json as pass/fail TABLES, so the
    summary must expose every row, not just the headline."""
    from loopwright.pipeline.review import review_summary
    from loopwright.pipeline.runner import run_job

    job_id = pipe.new_job()
    run_job(job_id, until="approval")
    s = review_summary(pipe.db, job_id)

    for key in ("visual_checks", "audio_qc"):
        table = s[key]
        assert table is not None, key
        assert table["checks"], f"{key} has no rows"
        row = table["checks"][0]
        assert set(row) == {"id", "name", "passed", "warning", "value", "threshold", "fix_hint"}
    assert s["layers_plan"] and all("effect" in lp for lp in s["layers_plan"])
