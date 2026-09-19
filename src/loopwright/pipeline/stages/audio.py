"""AUDIO and AUDIO_QC stages (ARCHITECTURE §8.5, §11.1).

AUDIO makes sure ``scene/audio.py`` exists (the author normally writes it together with the
scene). AUDIO_QC renders a sample through the master chain, runs the §8.5 checks, sends failures
to the reviser (≤ 2 attempts), then renders the mastered excerpt and ``preview/preview.mp4``.
"""

from __future__ import annotations

import os
from pathlib import Path

from loopwright.checks.audio import run_audio_checks
from loopwright.checks.report import report_path
from loopwright.engine.preview import make_previews
from loopwright.pipeline.audio_render import render_job_audio
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.stages.common import (
    Outcome,
    StageError,
    author_outcome,
    call_author,
    rel,
    scene_code_digest,
    throttled_progress,
)
from loopwright.pipeline.states import JobState

MAX_AUDIO_REVISIONS = 2
DEFAULT_QC_SECONDS = 600.0
EXCERPT_SECONDS = 60.0


def qc_seconds(ctx: RunContext) -> float:
    """``flags.audio_qc_seconds`` > env ``LW_AUDIO_QC_SECONDS`` > 600 s (§11.1: 10 minutes)."""
    v = ctx.job().flags.get("audio_qc_seconds") or os.environ.get("LW_AUDIO_QC_SECONDS")
    try:
        return max(5.0, float(v)) if v else DEFAULT_QC_SECONDS
    except (TypeError, ValueError):
        return DEFAULT_QC_SECONDS


# ----------------------------------------------------------------------------------- AUDIO
def run_audio(ctx: RunContext) -> Outcome:
    audio_py = ctx.job_dir / "scene" / "audio.py"
    if audio_py.is_file():
        return Outcome(JobState.AUDIO_QC, detail={"audio": "present"})
    ctx.progress(JobState.AUDIO, 0, 1, label="scene_reviser (write audio.py)")
    before = scene_code_digest(ctx.job_dir)
    report = call_author(
        ctx,
        "scene_reviser",
        report_files=[],
        human_note=(
            "scene/audio.py does not exist yet. Write it now following SCENE_AUTHORING §7 "
            "(three tiers, spec.audio plan), run `lw check . --audio` until it passes, and do "
            "not change scene/scene.py."
        ),
        revision=int(ctx.job().flags.get("author_calls", 0)) + 1,
    )
    outcome = author_outcome(report, JobState.AUDIO_QC)
    if outcome.next is JobState.AUDIO_QC:
        if not audio_py.is_file():
            raise StageError("scene_reviser reported ok but scene/audio.py does not exist")
        if scene_code_digest(ctx.job_dir) != before:
            return Outcome(JobState.CHECK, detail={"reason": "scene code changed during AUDIO"})
    ctx.progress(JobState.AUDIO, 1, 1, label="done")
    return outcome


# -------------------------------------------------------------------------------- AUDIO_QC
def run_audio_qc(ctx: RunContext) -> Outcome:
    stage = JobState.AUDIO_QC
    seconds = qc_seconds(ctx)
    ctx.progress(stage, 0, 3, label=f"audio QC ({seconds:g} s sample)")
    rep = run_audio_checks(ctx.job_dir, ctx.cfg, seconds=seconds)
    qc_path = report_path(ctx.job_dir, "audio")
    ctx.artifact(rel(ctx, qc_path))
    ctx.check_cancel()

    if not rep.passed:
        flags = ctx.job().flags
        n = int(flags.get("audio_qc_failures", 0)) + 1
        failed = ", ".join(rep.failed_ids())
        if n > MAX_AUDIO_REVISIONS:
            ctx.db.set_flags(ctx.job_id, audio_qc_failures=n)
            raise StageError(f"audio QC failed after {n - 1} revisions (last: {failed})")
        ctx.progress(stage, 1, 3, label=f"scene_reviser (failed: {failed})")
        before = scene_code_digest(ctx.job_dir)
        report = call_author(
            ctx,
            "scene_reviser",
            report_files=[str(qc_path)],
            human_note=None,
            revision=int(flags.get("author_calls", 0)) + 1,
        )
        outcome = author_outcome(report, stage)
        if outcome.next is stage:
            outcome.detail = {"audio_qc_failures": n, "failed": rep.failed_ids()}
            if scene_code_digest(ctx.job_dir) != before:
                # The reviser touched the visuals too: they must be re-verified.
                outcome = Outcome(JobState.CHECK, detail={"reason": "scene code changed"})
        outcome.flags = {"audio_qc_failures": n}
        return outcome

    ctx.progress(stage, 1, 3, label="mastered excerpt")
    excerpt = ctx.job_dir / "preview" / "audio_excerpt.flac"
    _render_excerpt(ctx, excerpt, min(EXCERPT_SECONDS, seconds))
    ctx.artifact(rel(ctx, excerpt))
    ctx.check_cancel()

    ctx.progress(stage, 2, 3, label="preview video")
    out = make_previews(
        ctx.job_dir,
        workers=ctx.cfg.render.workers,
        with_video=True,
        audio_path=excerpt,
        cancel=ctx.cancel,
        progress=throttled_progress(ctx, stage),
    )
    ctx.check_cancel()
    if "preview" in out:
        ctx.artifact(rel(ctx, out["preview"]))
    ctx.progress(stage, 3, 3, label="done")
    return Outcome(JobState.METADATA, detail={"audio_qc": rep.summary})


def _render_excerpt(ctx: RunContext, out: Path, seconds: float) -> None:
    """Render to a temp name and rename so a cancelled render never leaves a half file."""
    tmp = out.with_name(out.stem + ".part" + out.suffix)  # keep .flac so the encoder is chosen
    tmp.parent.mkdir(parents=True, exist_ok=True)
    progress = throttled_progress(ctx, JobState.AUDIO_QC)
    try:
        render_job_audio(
            ctx.job_dir, ctx.cfg, seconds, tmp, qc=False, cancel=ctx.cancel, progress=progress
        )
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def cleanup_audio_qc(ctx: RunContext) -> None:
    prev = ctx.job_dir / "preview"
    for pattern in ("*.part", "*.part.*"):
        for f in prev.glob(pattern):
            f.unlink(missing_ok=True)
