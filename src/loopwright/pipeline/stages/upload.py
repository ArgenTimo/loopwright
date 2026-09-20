"""UPLOADING stage (ARCHITECTURE §14.3, §11.1): private scheduled upload to YouTube.

Sequence: reserve quota → resumable ``videos.insert`` of ``render/final.mp4`` → record
``publish/upload.json`` and ``jobs.video_id`` → ``thumbnails.set`` → registry entry
``status="scheduled"`` with the video id → state SCHEDULED.

**Crash / "response lost" policy.** The upload session URI is persisted in
``publish/upload_session.json`` as soon as the session exists. A re-entered stage:

1. ``publish/upload.json`` present → the upload already succeeded; skip straight to the
   thumbnail and the bookkeeping (no quota spent);
2. session file present → ask the server for the session status (free, no quota). The server
   answers ``200/201`` with the video resource if the upload had in fact completed (the lost
   response is recovered), or ``308`` with the last confirmed byte, from which the upload
   continues. The quota was charged when the session was created, so it is not charged again;
3. the session is gone (404/410) → **the stage fails instead of re-uploading**. A blind retry
   could publish a duplicate private video, which nothing downstream could detect. The message
   tells the human to look at the channel and delete the session file to start over.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loopwright.errors import CredentialInvalid, ValidationFailure
from loopwright.log import get_logger
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import read_json, write_json_atomic
from loopwright.pipeline.stages.common import Outcome, StageError, rel
from loopwright.pipeline.states import JobState
from loopwright.publish import youtube
from loopwright.publish.youtube import (
    UploadSessionLost,
    YouTubeClient,
    load_credentials,
    reserve_quota,
)

log = get_logger(__name__)

NAME = JobState.UPLOADING
SESSION_FILE = "publish/upload_session.json"
UPLOAD_FILE = "publish/upload.json"
#: how often the session file is rewritten while chunks go out
SESSION_WRITE_INTERVAL_S = 2.0

NO_TOKEN = (
    "no YouTube OAuth token: run `lw upload {job}` in a terminal to authorize (needs an OAuth "
    "client secret at ~/.config/loopwright/client_secret.json or in $LW_YOUTUBE_CLIENT_SECRET)"
)


# ------------------------------------------------------------------------------- the stage
def run(ctx: RunContext) -> Outcome:
    job = ctx.job()
    job_dir = ctx.job_dir
    final = job_dir / "render" / "final.mp4"
    if not final.is_file():
        raise StageError(f"render/final.mp4 is missing; run `lw render {ctx.job_id}` first")
    if not job.publish_at:
        raise StageError("the job has no publish_at; approve it or pass --publish-at")

    payload = build_request(ctx)
    upload_path = job_dir / UPLOAD_FILE
    session_path = job_dir / SESSION_FILE

    resource = _existing_response(upload_path)
    if resource is None:
        creds = _credentials(ctx)
        client = YouTubeClient(creds)
        state = _load_session(session_path, final)
        if not state.get("quota_charged"):
            reserve_quota(ctx.db, "videos.insert", limit=ctx.cfg.publish.daily_quota_units)
            state["quota_charged"] = True
        ctx.progress(NAME, 0, 100, label="upload")
        try:
            resource = client.videos_insert(
                payload,
                final,
                chunk_bytes=youtube.CHUNK_BYTES,
                progress=_progress(ctx, session_path, state),
                resume_state=state,
                cancel=ctx.cancel,
            )
        except UploadSessionLost as exc:
            write_json_atomic(session_path, state)
            raise StageError(
                f"{exc} — the API response for this upload was lost. Check the channel at "
                f"https://studio.youtube.com for a private video titled "
                f"{payload['snippet']['title']!r}: if it is there, note its id and reject this "
                f"job; if it is not, delete {rel(ctx, session_path)} and run "
                f"`lw upload {ctx.job_id}` again (a fresh upload costs another 1600 quota units)."
            ) from exc
        write_json_atomic(upload_path, resource)
        session_path.unlink(missing_ok=True)
        ctx.artifact(rel(ctx, upload_path))
        ctx.progress(NAME, 100, 100, label="uploaded")

    video_id = str(resource.get("id") or "")
    if not video_id:
        raise StageError("videos.insert returned no video id")
    ctx.db.update_job(ctx.job_id, video_id=video_id)

    _set_thumbnail(ctx, video_id)
    _mark_scheduled(ctx, video_id, job.publish_at)
    status = (resource.get("status") or {}) if isinstance(resource, dict) else {}
    return Outcome(
        JobState.SCHEDULED,
        detail={
            "video_id": video_id,
            "url": f"https://youtu.be/{video_id}",
            "publish_at": job.publish_at,
            "privacy": status.get("privacyStatus"),
        },
        fields={"video_id": video_id},
    )


# ---------------------------------------------------------------------------------- pieces
def build_request(ctx: RunContext) -> dict[str, Any]:
    """The ``videos.insert`` body from ``publish/metadata.json``, with the job's ``publish_at``."""
    meta_path = ctx.job_dir / "publish" / "metadata.json"
    if not meta_path.is_file():
        raise StageError("publish/metadata.json is missing; the PACKAGED stage has not run")
    try:
        doc = read_json(meta_path)
    except (OSError, ValueError) as exc:
        raise StageError(f"publish/metadata.json is unreadable: {exc}") from exc
    snippet = doc.get("snippet") if isinstance(doc, dict) else None
    status = doc.get("status") if isinstance(doc, dict) else None
    if not isinstance(snippet, dict) or not isinstance(status, dict):
        raise StageError(
            "publish/metadata.json has no snippet/status payload; re-run the render so the "
            "PACKAGED step can write it"
        )
    status = dict(status)
    status["publishAt"] = ctx.job().publish_at
    return {"snippet": dict(snippet), "status": status}


def _credentials(ctx: RunContext) -> Any:
    try:
        creds = load_credentials()
    except CredentialInvalid as exc:
        raise StageError(str(exc)) from exc
    if creds is None:
        raise StageError(NO_TOKEN.format(job=ctx.job_id))
    return creds


def _existing_response(upload_path: Path) -> dict[str, Any] | None:
    if not upload_path.is_file():
        return None
    try:
        doc = read_json(upload_path)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("id") else None


def _load_session(session_path: Path, media: Path) -> dict[str, Any]:
    """The persisted resumable session, if it still describes *this* file."""
    if not session_path.is_file():
        return {}
    try:
        state = read_json(session_path)
    except (OSError, ValueError):
        return {}
    if not isinstance(state, dict) or not state.get("session_uri"):
        return {}
    if int(state.get("size") or 0) != media.stat().st_size:
        log.warning("upload session is for a different file size; starting a new upload")
        return {}
    return state


def _progress(ctx: RunContext, session_path: Path, state: dict[str, Any]) -> Any:
    """Report upload progress and keep the session file current (throttled)."""
    t0 = time.monotonic()
    last = [0.0]

    def cb(sent: int, total: int) -> None:
        now = time.monotonic()
        if sent < total and now - last[0] < SESSION_WRITE_INTERVAL_S:
            return
        last[0] = now
        write_json_atomic(session_path, {**state, "updated_at": _iso(datetime.now(UTC))})
        elapsed = now - t0
        eta = (elapsed / sent) * (total - sent) if sent > 0 and total > sent else 0.0
        ctx.progress(NAME, int(sent), int(total), label="upload", eta_s=round(eta, 1))

    return cb


def _set_thumbnail(ctx: RunContext, video_id: str) -> None:
    """Best effort: a failed thumbnail must not cost the recorded upload."""
    thumb = ctx.job_dir / "render" / "thumbnail.jpg"
    if not thumb.is_file() or ctx.job().flags.get("thumbnail_set"):
        return
    try:
        reserve_quota(ctx.db, "thumbnails.set", limit=ctx.cfg.publish.daily_quota_units)
        YouTubeClient(load_credentials()).thumbnails_set(video_id, thumb)  # type: ignore[arg-type]
    except Exception as exc:
        log.warning("thumbnails.set failed for %s: %s", video_id, exc)
        ctx.emit("error", stage=str(NAME), message=f"thumbnails.set failed: {exc}")
        return
    ctx.db.set_flags(ctx.job_id, thumbnail_set=True)


def _mark_scheduled(ctx: RunContext, video_id: str, publish_at: str | None) -> None:
    """Mirror the outcome into the dedup registry (§13, D-033); never fails the pipeline."""
    try:
        from loopwright.registry import mark_job

        mark_job(ctx.db, ctx.job_id, "scheduled")
        ctx.db.registry_set_status(
            status="scheduled",
            job_id=ctx.job_id,
            video_id=video_id,
            published_at=publish_at,
        )
    except Exception as exc:
        log.warning("registry update failed for %s: %s", ctx.job_id, exc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def cleanup(ctx: RunContext) -> None:
    """A cancelled upload keeps its session file (that is what makes a resume free)."""
    for f in (ctx.job_dir / "publish").glob("*.part"):
        f.unlink(missing_ok=True)


# ------------------------------------------------------------------------------ transitions
def _resumes_into(job: Any, stage: JobState) -> bool:
    """True when the runner would re-enter ``stage`` for this CANCELLED/FAILED/WAITING_QUOTA job."""
    from loopwright.pipeline.runner import resume_stage

    return resume_stage(job) is stage


def start_upload(db: Any, job_id: str, publish_at: str | None = None, *, cfg: Any = None) -> Any:
    """Move a PACKAGED job to UPLOADING, setting/confirming ``publish_at`` (§11.3)."""
    from loopwright.config import load_config
    from loopwright.pipeline.review import next_publish_slot
    from loopwright.pipeline.runner import parse_iso

    job = db.get_job(job_id) or db.find_job(job_id)
    if job is None:
        raise ValidationFailure(f"unknown job: {job_id}")
    when = job.publish_at
    if publish_at:
        try:
            dt = parse_iso(publish_at)
        except ValueError as exc:
            raise ValidationFailure(f"--publish-at must be ISO-8601, got {publish_at!r}") from exc
        if dt <= datetime.now(UTC):
            raise ValidationFailure(f"publish_at {publish_at} is in the past")
        when = _iso(dt)
    if not when:
        when = next_publish_slot(db, cfg or load_config())
    if job.state is JobState.UPLOADING or _resumes_into(job, JobState.UPLOADING):
        if when != job.publish_at:  # a resumed upload may be rescheduled
            db.update_job(job.id, publish_at=when)
        return db.get_job(job.id)  # the runner re-enters the stage itself
    if job.state is not JobState.PACKAGED:
        raise ValidationFailure(
            f"job {job.id} is {job.state}; `lw upload` needs a PACKAGED job "
            f"(run `lw render {job.id}` first)"
        )
    if not youtube.have_credentials():
        raise ValidationFailure(NO_TOKEN.format(job=job.id))
    db.update_job(job.id, publish_at=when)
    return db.transition(job.id, JobState.UPLOADING, {"by": "human", "publish_at": when})


__all__ = ["NAME", "build_request", "cleanup", "run", "start_upload"]
