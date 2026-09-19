"""CRITIQUE stage (ARCHITECTURE §10.5): fresh-session critic, pass computed by the pipeline."""

from __future__ import annotations

from loopwright.llm.contracts import Critique
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import read_json, write_json_atomic
from loopwright.pipeline.stages.common import (
    Outcome,
    StageError,
    author_outcome,
    call_author,
    call_role,
    rel,
)
from loopwright.pipeline.states import JobState

NAME = JobState.CRITIQUE


def run(ctx: RunContext) -> Outcome:
    flags = ctx.job().flags
    done = int(flags.get("critique_round", 0))  # rounds completed over the job's life
    cycle_start = int(flags.get("critique_cycle_start", 0))  # reset point of a human revision
    r = done + 1
    cycle_round = r - cycle_start
    max_rounds = max(1, int(ctx.cfg.checks.critic_max_rounds))
    path = ctx.job_dir / "reports" / f"critique_{r}.json"

    critique: Critique | None = None
    if path.is_file():  # written before a crash/cancel in the revision below: do not re-judge
        try:
            critique = Critique.model_validate(read_json(path))
        except ValueError:
            critique = None
    if critique is None:
        ctx.progress(NAME, 0, 2, label=f"critic round {cycle_round}")
        result = call_role(ctx, "critic", round=r)  # never resumes: fresh eyes every round
        if not isinstance(result.parsed, Critique):
            raise StageError("critic returned no Critique")
        critique = result.parsed
        passed = critique.computed_pass()
        write_json_atomic(
            path,
            {
                **critique.model_dump(mode="json"),
                "round": r,
                "computed_pass": passed,
                "session_id": result.session_id,
            },
        )
        ctx.artifact(rel(ctx, path))
    passed = critique.computed_pass()
    summary = {"round": r, "overall": critique.overall, "passed": passed}

    if critique.verdict == "reject":
        blocking = [i.description for i in critique.issues if i.severity == "blocking"]
        reason = "; ".join(blocking) or "critic verdict: reject"
        return Outcome(
            JobState.REJECTED,
            detail={"by": "critic", **summary},
            error=f"rejected by the critic: {reason}"[:1000],
            flags={"critique_round": r},
        )
    if passed:
        return Outcome(
            JobState.AUDIO, detail=summary, flags={"critique_round": r, "critic_unresolved": None}
        )
    if cycle_round >= max_rounds:
        return Outcome(
            JobState.AUDIO,
            detail={**summary, "critic_unresolved": True},
            flags={"critique_round": r, "critic_unresolved": True},
        )

    ctx.progress(NAME, 1, 2, label="scene_reviser (critique)")
    report = call_author(
        ctx,
        "scene_reviser",
        report_files=[str(path)],
        human_note=None,
        revision=int(flags.get("author_calls", 0)) + 1,
    )
    outcome = author_outcome(report, JobState.CHECK)
    outcome.flags = {"critique_round": r}
    if outcome.next is JobState.CHECK:
        outcome.detail = {**summary, "revised": True}
    return outcome
