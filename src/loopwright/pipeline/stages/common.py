"""Shared plumbing for pipeline stages: the stage outcome type, LLM calls with event forwarding,
author/reviser calls wrapped in sandbox verification, throttled progress, spec loading.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopwright.errors import LoopwrightError
from loopwright.llm.bridge import LLMTurnsExhausted
from loopwright.llm.contracts import AuthorReport
from loopwright.pipeline import sandbox
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import write_json_atomic
from loopwright.pipeline.states import JobState
from loopwright.schema.spec import SceneSpec, validate_spec_file

if TYPE_CHECKING:
    from loopwright.llm.bridge import LLMResult, LLMTurnsExhausted

SCENE_CODE_FILES = ("scene/scene.py", "scene/effects_local.py")


class StageError(LoopwrightError):
    """A stage cannot complete; the runner marks the job FAILED with this message."""


@dataclass
class Outcome:
    """What a stage decided: the next state plus optional event detail / job column updates."""

    next: JobState
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None  # stored in jobs.error for REJECTED / FAILED
    fields: dict[str, Any] = field(default_factory=dict)  # extra jobs columns (title, slug…)
    #: flag updates (None deletes) committed in the same transaction as the state change, so a
    #: crash can never leave "counter bumped, state not advanced"
    flags: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------------------ helpers
def load_spec(ctx: RunContext) -> SceneSpec:
    spec, errors = validate_spec_file(ctx.job_dir / "spec.json")
    if spec is None:
        raise StageError("spec.json is missing or invalid: " + "; ".join(errors[:5]))
    return spec


def rel(ctx: RunContext, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ctx.job_dir.resolve()))
    except ValueError:
        return str(path)


def throttled_progress(
    ctx: RunContext, stage: str, min_interval_s: float = 0.5
) -> Callable[[str, int, int], None]:
    """``progress(label, done, total)`` callback that writes at most ~2 events/s per label."""
    last: dict[str, float] = {}

    def cb(label: str, done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and now - last.get(label, 0.0) < min_interval_s:
            return
        last[label] = now
        ctx.progress(stage, int(done), int(total), label=label)

    return cb


def scene_code_digest(job_dir: Path) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    for name in SCENE_CODE_FILES:
        f = job_dir / name
        h.update(name.encode())
        h.update(f.read_bytes() if f.is_file() else b"<missing>")
    return h.hexdigest()


# ---------------------------------------------------------------------------------- LLM calls
def call_role(
    ctx: RunContext, role: str, *, resume_session: str | None = None, **prompt_ctx: Any
) -> LLMResult:
    """Render the role's prompt and run it through the bridge; ``llm`` events go to the job."""
    from loopwright.llm import bridge, roles

    def on_event(kind: str, detail: dict[str, Any]) -> None:
        ctx.emit(kind, **detail)

    def _run(session: str | None) -> LLMResult:
        call = roles.build_call(
            role,  # type: ignore[arg-type]
            job_dir=ctx.job_dir,
            cfg=ctx.cfg,
            paths=ctx.paths,
            resume_session=session,
            **prompt_ctx,
        )
        call.job_id = ctx.job_id
        return bridge.run(
            call, cfg=ctx.cfg, cancel=ctx.cancel, log_dir=ctx.job_dir / "llm", on_event=on_event
        )

    ctx.check_cancel()
    if resume_session is None:
        return _run(None)
    try:
        return _run(resume_session)
    except bridge.LLMProcessError:
        # The stored session may have expired or belong to another machine; the workspace holds
        # everything the reviser needs, so fall back to a fresh session once.
        ctx.check_cancel()
        return _run(None)


def call_sandboxed(
    ctx: RunContext, role: str, *, resume_session: str | None = None, **prompt_ctx: Any
) -> LLMResult:
    """``call_role`` for roles with write tools (spec_writer, author, reviser): snapshot the tree
    before, verify after (§10.3). Raises ``SandboxViolation`` with the paths already restored."""
    snap = sandbox.snapshot(ctx.paths.root, ctx.job_id)
    try:
        result = call_role(ctx, role, resume_session=resume_session, **prompt_ctx)
    finally:
        # Verify even when the call failed or was cancelled: a killed model may already have
        # written outside its directory.
        verdict = sandbox.verify(snap)
        sandbox.record(ctx.job_dir, verdict, role)
    if not verdict.clean:
        _mark_v14_failed(ctx, verdict)
        raise sandbox.SandboxViolation(verdict.violations)
    return result


def call_author(ctx: RunContext, role: str, **prompt_ctx: Any) -> AuthorReport:
    """``scene_author`` / ``scene_reviser`` call + sandbox verification + ``author_<n>.json``.

    Raises ``SandboxViolation`` (offending paths already restored) when the model wrote outside
    ``jobs/<id>/`` / ``assets/audio/``. The report file is written only after a clean verification,
    so its existence means the call fully completed.
    """
    flags = ctx.job().flags
    session = flags.get("author_session") if role == "scene_reviser" else None
    try:
        result = call_sandboxed(ctx, role, resume_session=session, **prompt_ctx)
    except LLMTurnsExhausted as exc:
        # The role may have written a complete scene and only lost its closing JSON block. If the
        # scene is on disk, accept it with a synthesised report and let CHECK judge the code —
        # that is what CHECK is for. If it is not, the call really did fail (D-041).
        scene = ctx.job_dir / "scene" / "scene.py"
        if not scene.is_file():
            raise StageError(f"{exc} and wrote no scene.py") from None
        ctx.emit("llm", role=role, status="turns_exhausted", message=str(exc))
        return AuthorReport(
            status="ok",
            files=[p.name for p in sorted((ctx.job_dir / "scene").glob("*.py"))],
            notes=f"{exc}; the scene on disk is used and CHECK judges it",
        )
    report = result.parsed
    if not isinstance(report, AuthorReport):
        raise StageError(f"{role} returned no AuthorReport")
    n = int(flags.get("author_calls", 0)) + 1
    path = ctx.job_dir / "reports" / f"author_{n}.json"
    write_json_atomic(
        path,
        {
            "role": role,
            "session_id": result.session_id,
            "num_turns": result.num_turns,
            "duration_s": result.duration_s,
            **report.model_dump(mode="json"),
        },
    )
    new_flags: dict[str, Any] = {"author_calls": n}
    if result.session_id:
        new_flags["author_session"] = result.session_id
    ctx.db.set_flags(ctx.job_id, **new_flags)
    ctx.artifact(rel(ctx, path))
    return report


def _mark_v14_failed(ctx: RunContext, verdict: sandbox.SandboxResult) -> None:
    """Reflect a violation in an existing ``reports/check.json`` (V14 = failed)."""
    from loopwright.checks.report import load_report, report_path, write_report
    from loopwright.schema.reports import CheckReport

    path = report_path(ctx.job_dir, "visual")
    if not path.is_file():
        return
    try:
        rep = load_report(path)
    except (OSError, ValueError):
        return
    items = [
        apply_v14(c, verdict.to_dict(), at_violation=True) if c.id == "V14" else c
        for c in rep.checks
    ]
    write_report(ctx.job_dir, CheckReport.build("visual", items, rep.job_id, rep.git_sha))


def apply_v14(item: Any, last: dict[str, Any] | None, *, at_violation: bool = False) -> Any:
    """Return the V14 ``CheckItem`` filled from the latest sandbox verification.

    At the moment of a violation V14 fails (the stage fails with it). When CHECK runs later — the
    human resumed the job — a violation whose paths were all restored no longer blocks.
    """
    if last is None:
        return item.model_copy(
            update={"details": {"note": "no runtime LLM call has been verified for this job"}}
        )
    clean = bool(last.get("clean"))
    foreign = list(last.get("foreign") or [])
    restored = not clean and not last.get("unrestorable")
    passed = clean or (restored and not at_violation)
    if clean:
        value = "foreign_changes" if foreign else "clean"
    else:
        value = "violation_restored" if passed else "violation"
    return item.model_copy(
        update={
            "passed": passed,
            "warning": passed and (not clean or bool(foreign)),
            "value": value,
            "details": {
                k: last.get(k)
                for k in ("mode", "role", "violations", "restored", "unrestorable", "foreign")
            },
            "fix_hint": (
                None
                if passed and not foreign
                else (
                    f"another job's workspace changed while this call ran ({len(foreign)} path(s)); "
                    "that is normal when jobs run concurrently and did not affect this job"
                    if passed
                    else "write only under your job directory "
                    "(and assets/audio/ via lw assets fetch)"
                )
            ),
        }
    )


def author_outcome(report: AuthorReport, ok_next: JobState) -> Outcome:
    """Map an ``AuthorReport`` status to the stage outcome."""
    if report.status == "reject_concept":
        return Outcome(
            JobState.REJECTED,
            detail={"by": "scene_author", "reason": report.notes},
            error=f"concept rejected by the author: {report.notes}"[:1000],
        )
    if report.status == "blocked":
        raise StageError(f"author blocked: {report.notes}"[:1000])
    return Outcome(ok_next)


__all__ = [
    "Outcome",
    "StageError",
    "apply_v14",
    "author_outcome",
    "call_author",
    "call_role",
    "call_sandboxed",
    "load_spec",
    "rel",
    "scene_code_digest",
    "throttled_progress",
]
