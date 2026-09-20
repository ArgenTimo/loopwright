"""JSON API for the local UI — the §21.3 table, verbatim.

Every endpoint is a thin wrapper over the same pipeline functions the CLI calls
(``jobs.create_job``, ``review.*``, ``runner`` via :class:`~loopwright.ui.worker.PipelineWorker`),
so a job started in the UI is a normal job: visible in ``lw status``, resumable with ``lw run``.

Shapes::

    Job       = {id, slug, title, purpose, state, stage_detail, created_at, updated_at,
                 flags, has_preview, has_final, error, queued}
    JobDetail = Job + {review: review_summary(), llm: [...], artifacts: [...], events_seq: int}

Status codes: 201 create, 202 accepted-for-the-worker, 404 unknown job/asset, 409 the action does
not fit the job's state (or YouTube is not connected), 422 invalid body.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from loopwright.config import Config
from loopwright.errors import LoopwrightError
from loopwright.log import get_logger
from loopwright.paths import Paths
from loopwright.pipeline import review as gate
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.db import Database, JobRow
from loopwright.pipeline.jobs import create_job
from loopwright.pipeline.runner import parse_iso, resume_stage
from loopwright.pipeline.states import RESUMABLE, TERMINAL, WORKING, JobState
from loopwright.ui import events as sse
from loopwright.ui.worker import PipelineWorker, stage_implemented

log = get_logger(__name__)

PURPOSES = ("auto", "sleep", "focus", "relax")
HOURS = (1, 3, 8, 10)
#: artifacts the UI may reference (relative to the job dir); see ui/files.py for the served set
ARTIFACT_GLOBS = (
    "preview/*.png",
    "preview/preview.mp4",
    "render/final.mp4",
    "render/thumbnail.jpg",
)
YOUTUBE_TOKEN = ".config/loopwright/youtube_token.json"


# ------------------------------------------------------------------------------------- bodies
class CreateJob(BaseModel):
    prompt: str = Field(min_length=1)
    purpose: Literal["auto", "sleep", "focus", "relax"] = "auto"
    hours: Literal[1, 3, 8, 10] | None = None


class ReviseJob(BaseModel):
    note: str = Field(min_length=1)


class RenderJob(BaseModel):
    hours: Literal[1, 3, 8, 10] | None = None


class UploadJob(BaseModel):
    publish_at: str | None = None


# ---------------------------------------------------------------------------- capability probes
def youtube_token_path() -> Path:
    """OAuth token written by the M6 installed-app flow (§14.3)."""
    return Path.home() / YOUTUBE_TOKEN


def capabilities(cfg: Config) -> dict[str, bool]:
    return {
        "youtube": youtube_token_path().is_file(),
        "freesound": bool(os.environ.get(cfg.freesound.api_key_env)),
    }


# ------------------------------------------------------------------------------ serialization
def _hhmm(iso: str) -> str:
    try:
        return parse_iso(iso).strftime("%H:%MZ")
    except (ValueError, TypeError):
        return iso


def stage_detail(job: JobRow, cfg: Config) -> str:
    """Short human string for the stage chip, e.g. ``CRITIQUE r2/3``, ``WAITING_QUOTA until 21:50Z``."""
    flags = job.flags
    state = job.state
    if state is JobState.CRITIQUE:
        done = int(flags.get("critique_round", 0))
        start = int(flags.get("critique_cycle_start", 0))
        return f"CRITIQUE r{max(done + 1 - start, 1)}/{max(1, int(cfg.checks.critic_max_rounds))}"
    if state is JobState.WAITING_QUOTA:
        retry = (flags.get("quota") or {}).get("retry_at")
        return f"WAITING_QUOTA until {_hhmm(str(retry))}" if retry else "WAITING_QUOTA"
    if state is JobState.CANCELLED and flags.get("cancelled_in"):
        return f"CANCELLED in {flags['cancelled_in']}"
    if state is JobState.FAILED and flags.get("failed_in"):
        return f"FAILED in {flags['failed_in']}"
    if state is JobState.CHECK and flags.get("check_failures"):
        return f"CHECK retry {flags['check_failures']}"
    if state is JobState.AUTHOR and flags.get("revise_note"):
        return "AUTHOR (revision)"
    if state is JobState.RENDERING and flags.get("render_hours"):
        return f"RENDERING {flags['render_hours']} h"
    return str(state)


def job_json(
    job: JobRow, cfg: Config, paths: Paths, worker: PipelineWorker | None = None
) -> dict[str, Any]:
    job_dir = paths.job_dir(job.id)
    queued = bool(job.flags.get("queued")) or bool(worker and worker.is_queued(job.id))
    title = job.title or job.prompt.strip().splitlines()[0][:80] if job.prompt else job.title
    return {
        "id": job.id,
        "slug": job.slug,
        "title": title,
        "purpose": job.purpose,
        "state": str(job.state),
        "stage_detail": stage_detail(job, cfg),
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "flags": job.flags,
        "has_preview": (job_dir / "preview" / "preview.mp4").is_file(),
        "has_final": (job_dir / "render" / "final.mp4").is_file(),
        "error": job.error,
        "queued": queued,
    }


def llm_log(job_dir: Path) -> list[dict[str, Any]]:
    """The job's ``llm/NN_<role>.json`` call log, oldest first (§21.2 details drawer)."""
    out: list[dict[str, Any]] = []
    for path in sorted((job_dir / "llm").glob("*.json")):
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        out.append(
            {
                "seq": rec.get("seq"),
                "role": rec.get("role"),
                "status": rec.get("status"),
                "turns": rec.get("num_turns"),
                "duration_s": rec.get("duration_s"),
                "ts": rec.get("started_at"),
                "retry": bool(rec.get("is_contract_retry")),
                "error": rec.get("error"),
            }
        )
    out.sort(key=lambda r: (r["seq"] is None, r["seq"]))
    return out


def artifacts(job_dir: Path) -> list[str]:
    """Relative paths of the artifacts that exist and may be fetched through ``/files``."""
    found: list[str] = []
    for pattern in ARTIFACT_GLOBS:
        for path in sorted(job_dir.glob(pattern)):
            if path.is_file():
                found.append(path.relative_to(job_dir).as_posix())
    return found


# ------------------------------------------------------------------------------------- router
def build_router(
    db: Database, cfg: Config, paths: Paths, worker: PipelineWorker | None = None
) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["api"])

    def job_or_404(job_id: str) -> JobRow:
        job = db.get_job(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        return job

    def out(job_id: str, status_code: int = 200, **extra: Any) -> JSONResponse:
        body = {**job_json(job_or_404(job_id), cfg, paths, worker), **extra}
        return JSONResponse(body, status_code=status_code)

    def submit(job_id: str, until: str) -> bool:
        if worker is None:  # a UI built without a worker only reads (tests, read-only mode)
            raise HTTPException(503, "no pipeline worker is running")
        return worker.submit(job_id, until)

    # ------------------------------------------------------------------------------ capabilities
    @router.get("/capabilities")
    def get_capabilities() -> dict[str, bool]:
        return capabilities(cfg)

    # ------------------------------------------------------------------------------------- jobs
    @router.get("/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        return [job_json(j, cfg, paths, worker) for j in db.list_jobs()]

    @router.post("/jobs")
    def post_job(body: CreateJob) -> JSONResponse:
        if not body.prompt.strip():
            raise HTTPException(422, "prompt must not be empty")
        job = create_job(
            db, body.prompt.strip(), purpose=body.purpose, hours=body.hours, paths=paths
        )
        submit(job.id, "approval")
        return out(job.id, 201)

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = job_or_404(job_id)
        job_dir = paths.job_dir(job.id)
        rows = db.events(job.id)
        return {
            **job_json(job, cfg, paths, worker),
            "review": gate.review_summary(db, job.id, cfg=cfg, paths=paths),
            "llm": llm_log(job_dir),
            "artifacts": artifacts(job_dir),
            "events_seq": rows[-1].seq if rows else 0,
        }

    @router.post("/jobs/{job_id}/stop")
    def stop(job_id: str) -> JSONResponse:
        job_or_404(job_id)
        if worker is None:
            raise HTTPException(503, "no pipeline worker is running")
        try:
            worker.stop(job_id)
        except LoopwrightError as exc:
            raise HTTPException(409, str(exc)) from None
        return out(job_id)

    @router.post("/jobs/{job_id}/resume")
    def resume(job_id: str) -> JSONResponse:
        job = job_or_404(job_id)
        if job.state in RESUMABLE and resume_stage(job) is None:
            raise HTTPException(409, f"job {job_id} is {job.state} and has no stage to resume from")
        if job.state not in RESUMABLE and job.state not in WORKING:
            raise HTTPException(409, f"job {job_id} is {job.state}; nothing to resume")
        queued = submit(job_id, "approval")
        return out(job_id, 202, queued=queued)

    @router.post("/jobs/{job_id}/revise")
    def revise(job_id: str, body: ReviseJob) -> JSONResponse:
        job_or_404(job_id)
        ctx = RunContext(job_id=job_id, db=db, cfg=cfg, paths=paths)
        try:
            gate.revise_job(ctx, body.note)
        except LoopwrightError as exc:
            raise HTTPException(409, str(exc)) from None
        queued = submit(job_id, "approval")
        return out(job_id, 202, queued=queued)

    @router.post("/jobs/{job_id}/render")
    def render(job_id: str, body: RenderJob = Body(default_factory=RenderJob)) -> JSONResponse:
        job = job_or_404(job_id)
        if not _render_ready(job):
            raise HTTPException(409, f"job {job_id} is {job.state}; it cannot be rendered")
        hours = body.hours or _spec_hours(paths.job_dir(job_id)) or 8
        db.set_flags(job_id, render_hours=hours)
        if job.state is JobState.AWAITING_APPROVAL:
            try:
                gate.approve_job(db, job_id, cfg=cfg)
            except LoopwrightError as exc:
                raise HTTPException(409, str(exc)) from None
        queued = submit(job_id, "render")
        missing = not stage_implemented(JobState.RENDERING)
        return out(job_id, 202, queued=queued, not_implemented=missing)

    @router.post("/jobs/{job_id}/upload")
    def upload(job_id: str, body: UploadJob = Body(default_factory=UploadJob)) -> JSONResponse:
        job = job_or_404(job_id)
        if not capabilities(cfg)["youtube"]:
            raise HTTPException(409, "no YouTube OAuth token; connect an account first")
        if job.state not in (JobState.PACKAGED, JobState.UPLOADING):
            raise HTTPException(409, f"job {job_id} is {job.state}; only PACKAGED can be uploaded")
        if body.publish_at:
            try:
                parse_iso(body.publish_at)
            except ValueError:
                raise HTTPException(422, "publish_at must be ISO-8601") from None
            db.update_job(job_id, publish_at=body.publish_at)
        queued = submit(job_id, "upload")
        missing = not stage_implemented(JobState.UPLOADING)
        return out(job_id, 202, queued=queued, not_implemented=missing)

    # ----------------------------------------------------------------------------------- events
    @router.get("/jobs/{job_id}/events")
    def job_events(job_id: str, request: Request, last_event_id: str | None = None) -> Any:
        job_or_404(job_id)
        return sse.sse_response(
            request, db, job_id, last_event_id=sse.parse_last_event_id(request, last_event_id)
        )

    # ----------------------------------------------------------------------------------- assets
    @router.post("/assets/{asset_id}/approve")
    def approve_asset(asset_id: str) -> dict[str, str]:
        from loopwright.audio.assets import AssetLibrary

        try:
            info = AssetLibrary(paths.assets_audio).approve(asset_id)
        except KeyError:
            raise HTTPException(404, f"unknown asset: {asset_id}") from None
        return {"asset_id": asset_id, "status": info.status}

    return router


def _render_ready(job: JobRow) -> bool:
    """Save video is valid at the approval gate, while rendering, and for a stopped render."""
    if job.state in (JobState.AWAITING_APPROVAL, JobState.RENDERING):
        return True
    if job.state in TERMINAL or job.state not in RESUMABLE:
        return False
    return resume_stage(job) is JobState.RENDERING


def _spec_hours(job_dir: Path) -> int | None:
    try:
        hours = json.loads((job_dir / "spec.json").read_text()).get("duration_hours")
    except (OSError, ValueError, AttributeError):
        return None
    return int(hours) if hours in HOURS else None


__all__ = [
    "CreateJob",
    "RenderJob",
    "ReviseJob",
    "UploadJob",
    "artifacts",
    "build_router",
    "capabilities",
    "job_json",
    "llm_log",
    "stage_detail",
    "youtube_token_path",
]
