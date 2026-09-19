"""METADATA stage: ``metadata_writer`` → ``spec.json.publish`` + ``publish/metadata.json``."""

from __future__ import annotations

from loopwright.llm.contracts import PublishPlan
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import read_json, write_json_atomic
from loopwright.pipeline.stages.common import Outcome, StageError, call_role, load_spec, rel
from loopwright.pipeline.states import JobState
from loopwright.schema.spec import SceneSpec

NAME = JobState.METADATA


def run(ctx: RunContext) -> Outcome:
    spec = load_spec(ctx)
    meta_path = ctx.job_dir / "publish" / "metadata.json"
    plan: PublishPlan | None = None
    if meta_path.is_file():  # finished earlier (crash before the transition, or a human revision)
        try:
            plan = PublishPlan.model_validate(read_json(meta_path).get("plan"))
        except (ValueError, AttributeError):
            plan = None
    if plan is None:
        ctx.progress(NAME, 0, 1, label="metadata_writer")
        hours = ctx.job().flags.get("render_hours") or spec.duration_hours
        result = call_role(ctx, "metadata_writer", rendered_hours=hours)
        if not isinstance(result.parsed, PublishPlan):
            raise StageError("metadata_writer returned no PublishPlan")
        plan = result.parsed
    ctx.check_cancel()

    raw = read_json(ctx.job_dir / "spec.json")
    raw["publish"] = plan.model_dump(mode="json")
    SceneSpec.model_validate(raw)
    write_json_atomic(ctx.job_dir / "spec.json", raw)
    write_json_atomic(
        meta_path,
        {
            "plan": plan.model_dump(mode="json"),
            "category_id": ctx.cfg.publish.category_id,
            "contains_synthetic_media": ctx.cfg.publish.contains_synthetic_media,
            "production_note": ctx.cfg.publish.production_note,
        },
    )
    ctx.artifact(rel(ctx, meta_path))
    ctx.progress(NAME, 1, 1, label="done")
    return Outcome(
        JobState.AWAITING_APPROVAL, detail={"title": plan.title}, fields={"title": plan.title}
    )
