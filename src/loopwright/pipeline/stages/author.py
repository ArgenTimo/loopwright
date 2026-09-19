"""AUTHOR stage: ``scene_author`` writes the scene; also the entry point of a human revision
(``flags.revise_note`` → ``scene_reviser`` with the note → CHECK).
"""

from __future__ import annotations

import shutil

from loopwright.pipeline.context import RunContext
from loopwright.pipeline.stages.common import (
    Outcome,
    StageError,
    author_outcome,
    call_author,
    load_spec,
)
from loopwright.pipeline.states import JobState

NAME = JobState.AUTHOR


def run(ctx: RunContext) -> Outcome:
    load_spec(ctx)
    flags = ctx.job().flags
    note = flags.get("revise_note")
    scene_py = ctx.job_dir / "scene" / "scene.py"
    if note:
        ctx.progress(NAME, 0, 1, label="scene_reviser (human note)")
        report = call_author(
            ctx,
            "scene_reviser",
            human_note=str(note),
            report_files=[],
            revision=int(flags.get("author_calls", 0)) + 1,
        )
        ctx.progress(NAME, 1, 1, label="done")
        outcome = author_outcome(report, JobState.CHECK)
        outcome.flags = {"revise_note": None}
        return outcome
    if int(flags.get("author_calls", 0)) >= 1 and scene_py.is_file():
        # Already authored (crash between the call and the transition): do not pay twice.
        return Outcome(JobState.CHECK, detail={"author": "reused"})
    ctx.progress(NAME, 0, 1, label="scene_author")
    report = call_author(ctx, "scene_author")
    if report.status == "ok" and not scene_py.is_file():
        raise StageError("scene_author reported ok but scene/scene.py does not exist")
    ctx.progress(NAME, 1, 1, label="done")
    return author_outcome(report, JobState.CHECK)


def cleanup(ctx: RunContext) -> None:
    """Cancelled first authoring pass: drop the half-written scene (a revision keeps its files)."""
    if int(ctx.job().flags.get("author_calls", 0)) >= 1:
        return
    scene = ctx.job_dir / "scene"
    if scene.is_dir():
        shutil.rmtree(scene, ignore_errors=True)
    scene.mkdir(parents=True, exist_ok=True)
