"""CHECK stage: visual checks V1–V14 + preview sheets; failures go to ``scene_reviser``."""

from __future__ import annotations

from loopwright.checks.report import report_path, write_report
from loopwright.checks.visual import run_visual_checks
from loopwright.engine.preview import make_previews
from loopwright.pipeline import sandbox
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.stages.common import (
    Outcome,
    StageError,
    apply_v14,
    author_outcome,
    call_author,
    rel,
    throttled_progress,
)
from loopwright.pipeline.states import JobState
from loopwright.schema.reports import CheckReport

NAME = JobState.CHECK
MAX_CHECK_FAILURES = 3
PREVIEW_STILLS = ("contact.png", "motion.png", "seam.png")


def _checks(ctx: RunContext) -> CheckReport:
    rep = run_visual_checks(ctx.job_dir, ctx.cfg, write=False)
    last = sandbox.last_result(ctx.job_dir)
    items = [apply_v14(c, last) if c.id == "V14" else c for c in rep.checks]
    rep = CheckReport.build("visual", items, job_id=rep.job_id, git_sha=rep.git_sha)
    write_report(ctx.job_dir, rep)
    return rep


def run(ctx: RunContext) -> Outcome:
    ctx.progress(NAME, 0, 3, label="visual checks")
    rep = _checks(ctx)
    ctx.artifact(rel(ctx, report_path(ctx.job_dir, "visual")))
    ctx.check_cancel()

    if not rep.passed:
        flags = ctx.job().flags
        n = int(flags.get("check_failures", 0)) + 1
        failed = ", ".join(rep.failed_ids())
        if n >= MAX_CHECK_FAILURES:
            ctx.db.set_flags(ctx.job_id, check_failures=n)
            raise StageError(f"visual checks failed {n} times (last: {failed}); giving up")
        ctx.progress(NAME, 1, 3, label=f"scene_reviser (failed: {failed})")
        report = call_author(
            ctx,
            "scene_reviser",
            report_files=[str(report_path(ctx.job_dir, "visual"))],
            human_note=None,
            revision=int(flags.get("author_calls", 0)) + 1,
        )
        # Counted only once the revision completed, so a crash mid-revision is not a failure.
        outcome = author_outcome(report, JobState.CHECK)
        outcome.flags = {"check_failures": n}
        if outcome.next is JobState.CHECK:
            outcome.detail = {"check_failures": n, "failed": rep.failed_ids()}
        return outcome

    ctx.progress(NAME, 1, 3, label="previews")
    out = make_previews(
        ctx.job_dir,
        workers=ctx.cfg.render.workers,
        with_video=False,
        cancel=ctx.cancel,
        progress=throttled_progress(ctx, NAME),
    )
    ctx.check_cancel()
    for _name, path in sorted(out.items()):
        ctx.artifact(rel(ctx, path))
    ctx.progress(NAME, 3, 3, label="done")
    return Outcome(JobState.CRITIQUE, detail={"check": rep.summary})


def cleanup(ctx: RunContext) -> None:
    prev = ctx.job_dir / "preview"
    for f in prev.glob("*.part"):
        f.unlink(missing_ok=True)
