"""Packaging (ARCHITECTURE §14.1, §14.2): thumbnail, metadata lint, upload payload.

PACKAGED is a **waiting** state (``states.WORKING`` excludes it): the human or the UI decides
when to upload. The packaging *work* therefore runs at the end of the RENDERING stage —
``render.run`` calls :func:`run` and returns its outcome — and this module keeps it separate so
it can be re-run on its own and tested on its own.

Outputs: ``render/thumbnail.jpg``, ``reports/metadata_lint.json`` and ``publish/metadata.json``
(the METADATA stage's document, extended in place with the ``videos.insert`` body under
``snippet`` / ``status``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import read_json, write_json_atomic
from loopwright.pipeline.stages.common import Outcome, StageError, load_spec, rel
from loopwright.pipeline.states import JobState
from loopwright.publish.metadata import build_payload, lint_metadata, retitle_for_hours
from loopwright.publish.thumbnail import make_thumbnail

NAME = JobState.PACKAGED


def run(ctx: RunContext) -> Outcome:
    from loopwright.pipeline.stages.render import render_hours

    spec = load_spec(ctx)
    if spec.publish is None:
        raise StageError("spec.publish is missing; the METADATA stage has not run for this job")
    hours = render_hours(ctx, spec)

    # 0. the title states the planned duration; this render may be a different length, which is
    #    the one mismatch we can fix mechanically rather than fail on (D-039).
    retitled = retitle_for_hours(spec.publish.title, hours)
    if retitled != spec.publish.title:
        spec = spec.model_copy(
            update={"publish": spec.publish.model_copy(update={"title": retitled})}
        )
        write_json_atomic(ctx.job_dir / "spec.json", spec.model_dump(mode="json"))
        ctx.emit("progress", stage=str(JobState.RENDERING), label=f"title set to {hours} h")

    # 1. lint first: a bad title costs nothing to detect and the human fixes it before we
    #    spend a frame render on the thumbnail.
    ctx.progress(JobState.RENDERING, 0, 2, label="metadata lint")
    report = lint_metadata(spec, ctx.cfg, rendered_hours=hours)
    lint_path = ctx.job_dir / "reports" / "metadata_lint.json"
    write_json_atomic(lint_path, report.model_dump(mode="json"))
    ctx.artifact(rel(ctx, lint_path))
    if not report.passed:
        failed = [c for c in report.checks if not c.passed]
        detail = "; ".join(f"{c.id} {c.name}: {c.fix_hint}" for c in failed)
        raise StageError(
            f"metadata lint failed ({', '.join(c.id for c in failed)}) — {detail}. "
            f"Fix the title/description/tags (edit spec.json `publish` or `lw revise`) and run "
            f"`lw render {ctx.job_id}` again; the loop and audio renders are reused."
        )
    ctx.check_cancel()

    # 2. thumbnail
    ctx.progress(JobState.RENDERING, 1, 2, label="thumbnail")
    thumb = make_thumbnail(ctx.job_dir, spec, sprites_dir=ctx.paths.assets_sprites)
    ctx.artifact(rel(ctx, thumb))
    ctx.check_cancel()

    # 3. upload payload
    meta_path = write_payload(ctx)
    ctx.artifact(rel(ctx, meta_path))
    ctx.progress(JobState.RENDERING, 2, 2, label="packaged")
    return Outcome(
        JobState.PACKAGED,
        detail={"metadata_lint": report.summary, "thumbnail": rel(ctx, thumb)},
    )


def write_payload(ctx: RunContext) -> Path:
    """(Re)write ``publish/metadata.json`` with the ``videos.insert`` body for this job.

    Keeps the keys the METADATA stage wrote (``plan``, ``category_id``, …) so re-entering that
    stage still finds its ``PublishPlan``; ``snippet``/``status`` are the API request body.
    """
    spec = load_spec(ctx)
    if spec.publish is None:
        raise StageError("spec.publish is missing")
    job = ctx.job()
    meta_path = ctx.job_dir / "publish" / "metadata.json"
    doc: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            existing = read_json(meta_path)
            if isinstance(existing, dict):
                doc = existing
        except (OSError, ValueError):
            doc = {}
    doc.setdefault("plan", spec.publish.model_dump(mode="json"))
    doc.update(
        category_id=ctx.cfg.publish.category_id,
        contains_synthetic_media=ctx.cfg.publish.contains_synthetic_media,
        production_note=ctx.cfg.publish.production_note,
        **build_payload(spec.publish, ctx.cfg, publish_at=job.publish_at),
    )
    write_json_atomic(meta_path, doc)
    return meta_path


__all__ = ["NAME", "run", "write_payload"]
