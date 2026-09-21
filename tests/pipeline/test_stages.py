"""Stage behaviour that the runner tests do not pin down: spec enforcement, audio stages,
metadata, V14 reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.pipeline.conftest import BAD_AUDIO_MARKER, FORCE_BAD_AUDIO

from loopwright.pipeline.runner import run_job
from loopwright.pipeline.stages.common import StageError
from loopwright.pipeline.states import JobState
from loopwright.schema.spec import validate_spec_file

REPO_ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------ SPEC
def test_requested_purpose_wins_over_the_spec_writer(pipe, fast_heavy):
    job_id = pipe.new_job(purpose="sleep", hours=3)  # the fake writes a focus / 8 h spec
    res = run_job(job_id, until="spec", ctx=pipe.ctx(job_id))
    assert res["state"] == "DEDUP"
    spec, errors = validate_spec_file(pipe.job_dir(job_id) / "spec.json")
    assert spec is not None, errors
    assert spec.purpose == "sleep" and spec.dedup_text.startswith("purpose=sleep;")
    assert spec.audio.target_lufs == pipe.cfg.audio.target_lufs["sleep"]
    assert spec.duration_hours == 3
    assert pipe.db.get_job(job_id).purpose == "sleep"
    report = json.loads((pipe.job_dir(job_id) / "reports" / "spec.json").read_text())
    assert report["purpose_enforced"] is True
    prompt = pipe.claude.calls()[0]["prompt"]
    assert "sleep" in prompt and pipe.db.get_job(job_id).prompt in prompt


def test_auto_purpose_keeps_the_spec_writers_choice(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, until="spec", ctx=pipe.ctx(job_id))
    job = pipe.db.get_job(job_id)
    assert job.purpose == "focus" and job.slug.startswith("fake-observatory-")
    report = json.loads((pipe.job_dir(job_id) / "reports" / "spec.json").read_text())
    assert report["purpose_enforced"] is False and report["banned_terms"] == []


def test_banned_terms_reject_the_spec(pipe, fast_heavy):
    pipe.cfg.lint.banned_terms = ["lofi girl", "Orbital Station"]
    job_id = pipe.new_job()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "REJECTED"
    assert "Orbital Station" in res["error"] and "lofi girl" not in res["error"]
    assert pipe.roles_called() == ["spec_writer"]


def test_spec_file_is_rebuilt_from_the_answer_when_the_model_did_not_write_it(
    pipe, fast_heavy, monkeypatch
):
    from loopwright.pipeline.stages import spec as spec_stage

    real = spec_stage.call_sandboxed

    def forgetful(ctx, role, **kw):
        result = real(ctx, role, **kw)
        (ctx.job_dir / "spec.json").unlink()  # the model answered but never wrote the file
        return result

    monkeypatch.setattr(spec_stage, "call_sandboxed", forgetful)
    job_id = pipe.new_job()
    assert run_job(job_id, until="spec", ctx=pipe.ctx(job_id))["state"] == "DEDUP"
    spec, errors = validate_spec_file(pipe.job_dir(job_id) / "spec.json")
    assert spec is not None, errors


def test_invalid_spec_fails_the_stage(pipe, fast_heavy, monkeypatch):
    from loopwright.pipeline.stages import spec as spec_stage

    real = spec_stage.call_sandboxed

    def vandal(ctx, role, **kw):
        result = real(ctx, role, **kw)
        (ctx.job_dir / "spec.json").write_text('{"slug": "x"}')
        result.parsed = None
        return result

    monkeypatch.setattr(spec_stage, "call_sandboxed", vandal)
    job_id = pipe.new_job()
    res = run_job(job_id, until="spec", ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED" and res["error"].startswith("SPEC: spec_writer produced no")


def test_spec_writer_is_sandboxed_too(pipe, fast_heavy, monkeypatch):
    """spec_writer has Write/Edit, so its call is verified like the author's."""
    from loopwright.pipeline.stages import common

    real = common.call_role

    def wandering(ctx, role, **kw):
        result = real(ctx, role, **kw)
        if role == "spec_writer":
            (ctx.paths.root / "docs_note.md").write_text("spec_writer was here\n")
        return result

    monkeypatch.setattr(common, "call_role", wandering)
    job_id = pipe.new_job()
    res = run_job(job_id, until="spec", ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED" and res["flags"]["failed_in"] == "SPEC"
    assert "SANDBOX_VIOLATION" in res["error"] and "docs_note.md" in res["error"]
    assert not (pipe.root / "docs_note.md").exists()
    last = json.loads((pipe.job_dir(job_id) / "reports" / "sandbox.json").read_text())["last"]
    assert last["role"] == "spec_writer" and last["clean"] is False


# ----------------------------------------------------------------------------------- CHECK
def test_check_report_carries_the_sandbox_result_as_v14(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, until="check", ctx=pipe.ctx(job_id))
    check = json.loads((pipe.job_dir(job_id) / "reports" / "check.json").read_text())
    v14 = next(c for c in check["checks"] if c["id"] == "V14")
    assert v14["passed"] is True and v14["value"] == "clean"
    assert v14["details"]["role"] == "scene_author" and v14["details"]["mode"] == "hash"


# ----------------------------------------------------------------------------------- AUDIO
def test_missing_audio_py_is_written_by_the_reviser(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, until="check", ctx=pipe.ctx(job_id))
    audio_py = pipe.job_dir(job_id) / "scene" / "audio.py"
    audio_py.unlink()
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert audio_py.is_file()
    reviser = next(c for c in pipe.claude.calls() if c["role"] == "scene_reviser")
    assert "scene/audio.py does not exist yet" in reviser["prompt"]
    states = pipe.states(job_id)
    assert states[states.index("AUDIO") :][:2] == ["AUDIO", "AUDIO_QC"]  # visuals untouched


def test_audio_qc_failure_goes_to_the_reviser_then_passes(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, until="check", ctx=pipe.ctx(job_id))
    audio_py = pipe.job_dir(job_id) / "scene" / "audio.py"
    audio_py.write_text(audio_py.read_text() + f"\n{BAD_AUDIO_MARKER}\n")
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    assert res["flags"]["audio_qc_failures"] == 1
    reviser = next(c for c in pipe.claude.calls() if c["role"] == "scene_reviser")
    assert str(pipe.job_dir(job_id) / "reports" / "audio_qc.json") in reviser["prompt"]
    qc = json.loads((pipe.job_dir(job_id) / "reports" / "audio_qc.json").read_text())
    assert qc["passed"] is True
    states = pipe.states(job_id)
    assert states[states.index("AUDIO_QC") :][:3] == ["AUDIO_QC", "AUDIO_QC", "METADATA"]


def test_audio_qc_gives_up_after_two_revisions(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, until="check", ctx=pipe.ctx(job_id))
    (pipe.job_dir(job_id) / FORCE_BAD_AUDIO).write_text("")
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "FAILED" and res["flags"]["failed_in"] == "AUDIO_QC"
    assert "A1" in res["error"]
    assert pipe.roles_called().count("scene_reviser") == 2
    assert not (pipe.job_dir(job_id) / "preview" / "preview.mp4").exists()


def test_reviser_touching_the_scene_during_audio_qc_sends_the_job_back_to_check(
    pipe, fast_heavy, monkeypatch
):
    job_id = pipe.new_job()
    run_job(job_id, until="check", ctx=pipe.ctx(job_id))
    jd = pipe.job_dir(job_id)
    (jd / "scene" / "audio.py").write_text(
        (jd / "scene" / "audio.py").read_text() + f"\n{BAD_AUDIO_MARKER}\n"
    )
    # the human-visible scene differs from what the (fake) reviser will write back
    (jd / "scene" / "scene.py").write_text((jd / "scene" / "scene.py").read_text() + "\n# tweak\n")
    res = run_job(job_id, ctx=pipe.ctx(job_id))
    assert res["state"] == "AWAITING_APPROVAL"
    states = pipe.states(job_id)
    i = states.index("AUDIO_QC")
    assert states[i : i + 3] == ["AUDIO_QC", "CHECK", "CRITIQUE"]


def test_audio_qc_seconds_come_from_flags_then_env(pipe, fast_heavy, monkeypatch):
    from loopwright.pipeline.stages.audio import qc_seconds

    job_id = pipe.new_job()
    ctx = pipe.ctx(job_id)
    monkeypatch.delenv("LW_AUDIO_QC_SECONDS", raising=False)
    assert qc_seconds(ctx) == 600.0
    monkeypatch.setenv("LW_AUDIO_QC_SECONDS", "25")
    assert qc_seconds(ctx) == 25.0
    pipe.db.set_flags(job_id, audio_qc_seconds=12)
    assert qc_seconds(ctx) == 12.0
    run_job(job_id, ctx=ctx)
    qc = json.loads((pipe.job_dir(job_id) / "reports" / "audio_qc.json").read_text())
    assert qc["checks"][0]["details"]["seconds"] == 12.0


# -------------------------------------------------------------------------------- METADATA
def test_metadata_lands_in_spec_publish_metadata_json_and_job_title(pipe, fast_heavy):
    job_id = pipe.new_job()
    run_job(job_id, ctx=pipe.ctx(job_id))
    jd = pipe.job_dir(job_id)
    spec, _ = validate_spec_file(jd / "spec.json")
    meta = json.loads((jd / "publish" / "metadata.json").read_text())
    assert spec is not None and spec.publish is not None
    assert meta["plan"] == spec.publish.model_dump(mode="json")
    assert meta["category_id"] == pipe.cfg.publish.category_id
    assert meta["production_note"] == pipe.cfg.publish.production_note
    assert pipe.db.get_job(job_id).title == spec.publish.title
    prompt = next(c for c in pipe.claude.calls() if c["role"] == "metadata_writer")["prompt"]
    assert str(jd / "preview" / "contact.png") in prompt


class TestTurnsExhaustedIsRecoverable:
    """A role that ran out of turns may already have written its real output (D-041).

    The closing JSON block is how the model reports; the file on disk is the actual work. Judging
    the stage by the conversation instead of the artefact threw away a valid spec and a valid
    scene on two separate live runs.
    """

    def test_spec_written_before_the_turns_ran_out_is_accepted(self, pipe, monkeypatch) -> None:
        from loopwright.llm.bridge import LLMTurnsExhausted
        from loopwright.pipeline.stages import spec as spec_stage

        job_id = pipe.new_job()
        job_dir = pipe.job_dir(job_id)
        golden = json.loads((REPO_ROOT / "examples/orbital_observatory/spec.json").read_text())
        golden["slug"] = "written-before-the-cutoff"

        def write_then_run_out(ctx, role, **kw):
            (job_dir / "spec.json").write_text(json.dumps(golden))
            raise LLMTurnsExhausted("spec_writer: ran out of turns (max_turns=30) before answering")

        monkeypatch.setattr(spec_stage, "call_sandboxed", write_then_run_out)
        outcome = spec_stage.run(pipe.ctx(job_id))

        assert outcome.next is JobState.DEDUP, outcome.error
        # the stage returns the fields; the runner commits them, so assert on the outcome
        assert outcome.fields.get("slug") == "written-before-the-cutoff"
        assert validate_spec_file(job_dir / "spec.json")[0] is not None
        kinds = [(e.kind, e.detail.get("status")) for e in pipe.db.events(job_id)]
        assert ("llm", "turns_exhausted") in kinds  # recorded, not hidden

    def test_no_spec_on_disk_still_fails(self, pipe, monkeypatch) -> None:
        from loopwright.llm.bridge import LLMTurnsExhausted
        from loopwright.pipeline.stages import spec as spec_stage

        job_id = pipe.new_job()

        def just_run_out(ctx, role, **kw):
            raise LLMTurnsExhausted("spec_writer: ran out of turns (max_turns=30) before answering")

        monkeypatch.setattr(spec_stage, "call_sandboxed", just_run_out)
        with pytest.raises(StageError, match="ran out of turns"):
            spec_stage.run(pipe.ctx(job_id))

    def test_a_scene_written_before_the_turns_ran_out_is_handed_to_check(
        self, pipe, monkeypatch
    ) -> None:
        from loopwright.llm.bridge import LLMTurnsExhausted
        from loopwright.pipeline.stages import common

        job_id = pipe.new_job()
        job_dir = pipe.job_dir(job_id)
        (job_dir / "spec.json").write_text(
            (REPO_ROOT / "examples/orbital_observatory/spec.json").read_text()
        )
        (job_dir / "scene").mkdir(exist_ok=True)
        (job_dir / "scene" / "scene.py").write_text("def build(spec, sc):\n    return []\n")

        def run_out(ctx, role, **kw):
            raise LLMTurnsExhausted(
                "scene_author: ran out of turns (max_turns=60) before answering"
            )

        monkeypatch.setattr(common, "call_sandboxed", run_out)
        report = common.call_author(pipe.ctx(job_id), "scene_author")

        assert report.status == "ok" and "scene.py" in report.files
        assert "ran out of turns" in report.notes  # CHECK now judges the code, as it should
