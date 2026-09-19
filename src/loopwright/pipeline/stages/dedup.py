"""DEDUP stage: registry similarity + judge (ARCHITECTURE §13). The registry lands in M5; until
then the stage records that it was skipped and lets the job through.
"""

from __future__ import annotations

import importlib
from typing import Any

from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import write_json_atomic
from loopwright.pipeline.stages.common import Outcome, load_spec
from loopwright.pipeline.states import JobState

NAME = JobState.DEDUP


def run(ctx: RunContext) -> Outcome:
    spec = load_spec(ctx)
    report_path = ctx.job_dir / "reports" / "dedup.json"
    try:
        dedup = importlib.import_module("loopwright.registry.dedup")
        check = getattr(dedup, "check_candidate", None)
    except ImportError:
        check = None
    if not callable(check):
        write_json_atomic(report_path, {"skipped": "registry not available"})
        return Outcome(JobState.AUTHOR, detail={"dedup": "skipped"})

    verdict = check(ctx, spec)
    ctx.check_cancel()
    rejected = bool(getattr(verdict, "rejected", False))
    info: dict[str, Any] = {
        "rejected": rejected,
        "reason": getattr(verdict, "reason", "") or "",
        "nearest_slug": getattr(verdict, "nearest_slug", None),
    }
    dump = getattr(verdict, "model_dump", None)
    if callable(dump):
        info = {**dump(mode="json"), **info}
    write_json_atomic(report_path, info)
    if rejected:
        return Outcome(
            JobState.REJECTED,
            detail={"by": "dedup", **info},
            error=f"duplicate of {info['nearest_slug']}: {info['reason']}"[:1000],
        )
    return Outcome(JobState.AUTHOR, detail={"dedup": "passed"})
