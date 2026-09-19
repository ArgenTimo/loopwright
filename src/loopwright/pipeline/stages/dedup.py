"""DEDUP stage: registry similarity + judge (ARCHITECTURE §13). The decision lives in
``loopwright.registry.dedup.check_candidate``. A registry that cannot be imported is a bug, not a
reason to let duplicates through, so the import is not guarded.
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
    dedup = importlib.import_module("loopwright.registry.dedup")
    verdict = dedup.check_candidate(ctx, spec)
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
    return Outcome(
        JobState.AUTHOR,
        detail={"dedup": "passed", "judged": bool(info.get("judged")), "score": info.get("score")},
    )
