"""SPEC stage: ``spec_writer`` → validated ``spec.json`` (ARCHITECTURE §9, §11.1, H8)."""

from __future__ import annotations

import re
from typing import Any

from loopwright.llm.bridge import LLMTurnsExhausted
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import read_json, write_json_atomic
from loopwright.pipeline.stages.common import Outcome, StageError, call_sandboxed, rel
from loopwright.pipeline.states import JobState
from loopwright.schema.spec import SceneSpec, validate_spec_file

NAME = JobState.SPEC


def _nearest(ctx: RunContext, prompt: str) -> list[dict[str, Any]]:
    """Nearest registry items for the spec_writer; [] until the M5 registry exists."""
    try:
        from loopwright import registry

        fn = getattr(registry, "nearest_for_prompt", None)
    except ImportError:
        return []
    if not callable(fn):
        return []
    try:
        return list(fn(ctx, prompt))
    except Exception:  # registry problems must never block spec writing
        return []


def _banned_hits(spec: SceneSpec, banned: list[str]) -> list[str]:
    text = " ".join([spec.concept, spec.viewpoint, spec.setting]).lower()
    hits = []
    for term in banned:
        t = term.strip().lower()
        if t and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text):
            hits.append(term)
    return hits


def _enforce_purpose(ctx: RunContext, spec: SceneSpec, requested: str | None) -> SceneSpec:
    """The human's explicit purpose wins over the spec_writer's choice."""
    if not requested or spec.purpose == requested:
        return spec
    raw = spec.model_dump(mode="json")
    raw["purpose"] = requested
    raw["dedup_text"] = re.sub(r"^purpose=\w+;", f"purpose={requested};", raw["dedup_text"])
    target = ctx.cfg.audio.target_lufs.get(requested)
    if target is not None and isinstance(raw.get("audio"), dict):
        raw["audio"]["target_lufs"] = target
    fixed = SceneSpec.model_validate(raw)
    write_json_atomic(ctx.job_dir / "spec.json", raw)
    return fixed


def _enforce_hours(ctx: RunContext, spec: SceneSpec, requested: Any) -> SceneSpec:
    if requested not in (3, 8, 10) or spec.duration_hours == requested:
        return spec
    raw = read_json(ctx.job_dir / "spec.json")
    raw["duration_hours"] = requested
    fixed = SceneSpec.model_validate(raw)
    write_json_atomic(ctx.job_dir / "spec.json", raw)
    return fixed


def run(ctx: RunContext) -> Outcome:
    job = ctx.job()
    job_dir = ctx.job_dir
    spec_path = job_dir / "spec.json"
    report_path = job_dir / "reports" / "spec.json"
    inp = read_json(job_dir / "input.json") if (job_dir / "input.json").is_file() else {}
    requested_purpose = inp.get("purpose") or None
    requested_hours = inp.get("hours")

    spec: SceneSpec | None = None
    if report_path.is_file() and spec_path.is_file():  # completed before a crash: reuse
        spec, _ = validate_spec_file(spec_path)
    turns_exhausted: str | None = None
    if spec is None:
        ctx.progress(NAME, 0, 2, label="spec_writer")
        result = None
        try:
            result = call_sandboxed(
                ctx,
                "spec_writer",
                user_prompt=job.prompt,
                purpose=requested_purpose or "auto",
                hours=requested_hours or "auto",
                neighbours=_nearest(ctx, job.prompt),
            )
        except LLMTurnsExhausted as exc:
            # The role may have written a perfectly good spec.json and only lost the closing JSON
            # block. Judge it by what is on disk, not by how the conversation ended (D-041).
            turns_exhausted = str(exc)
            ctx.emit("llm", role="spec_writer", status="turns_exhausted", message=turns_exhausted)
        ctx.check_cancel()
        spec, errors = validate_spec_file(spec_path) if spec_path.is_file() else (None, [])
        if spec is None and result is not None and isinstance(result.parsed, SceneSpec):
            # The file is missing/invalid but the final answer validated: the answer wins.
            write_json_atomic(spec_path, result.parsed.model_dump(mode="json"))
            spec, errors = validate_spec_file(spec_path)
        if spec is None:
            if turns_exhausted is not None:
                raise StageError(
                    f"{turns_exhausted} and left no valid spec.json: "
                    + "; ".join(errors[:5] or ["the file was never written"])
                ) from None
            raise StageError("spec_writer produced no valid spec.json: " + "; ".join(errors[:5]))
    ctx.progress(NAME, 1, 2, label="validate")

    if spec.publish is not None:  # publish is the metadata_writer's job
        raw = read_json(spec_path)
        raw["publish"] = None
        write_json_atomic(spec_path, raw)
        spec = SceneSpec.model_validate(raw)
    enforced = spec.purpose != requested_purpose and bool(requested_purpose)
    spec = _enforce_purpose(ctx, spec, requested_purpose)
    spec = _enforce_hours(ctx, spec, requested_hours)

    hits = _banned_hits(spec, list(ctx.cfg.lint.banned_terms))
    write_json_atomic(
        report_path,
        {
            "valid": True,
            "slug": spec.slug,
            "purpose": spec.purpose,
            "purpose_enforced": enforced,
            "duration_hours": spec.duration_hours,
            "banned_terms": hits,
        },
    )
    ctx.artifact(rel(ctx, spec_path))
    fields = {"slug": spec.slug, "purpose": spec.purpose, "title": None}
    if hits:
        return Outcome(
            JobState.REJECTED,
            detail={"by": "lint", "banned_terms": hits},
            error=f"spec uses banned terms (H8): {', '.join(hits)}",
            fields=fields,
        )
    ctx.progress(NAME, 2, 2, label="done")
    return Outcome(JobState.DEDUP, detail={"slug": spec.slug}, fields=fields)
