"""Read-only artifact serving for the local UI (ARCHITECTURE §21.3, §21.5).

``GET /files/jobs/{job_id}/{path}`` serves exactly three things and nothing else:

* ``preview/**`` — ``.png`` keyframes / contact sheets, ``preview.mp4``, ``.flac`` excerpts
* ``render/final.mp4``
* ``render/thumbnail.jpg``

No directory listing. The request path is rejected before it touches the filesystem when it is
absolute or contains ``..``; afterwards the **resolved** path must still sit inside the resolved
job directory, so a symlink planted inside the workspace cannot escape either. Unknown job ids,
disallowed paths and missing files are all a plain 404 (the UI never needs to tell them apart).
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, HTTPException, Query
from starlette.responses import FileResponse

from loopwright.paths import Paths
from loopwright.pipeline.db import Database

#: suffix → served content type (mimetypes guesses ``audio/x-flac``, browsers want ``audio/flac``)
CONTENT_TYPES = {
    ".png": "image/png",
    ".mp4": "video/mp4",
    ".flac": "audio/flac",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
PREVIEW_SUFFIXES = frozenset({".png", ".mp4", ".flac"})
EXACT_PATHS = frozenset({"render/final.mp4", "render/thumbnail.jpg"})
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def is_allowed(rel_path: str) -> bool:
    """Allowlist check on the *requested* path (§21.5), before any filesystem access."""
    rel = PurePosixPath(rel_path)
    if rel.is_absolute() or not rel.parts:
        return False
    if any(part in ("", ".", "..") for part in rel.parts):
        return False
    if rel.as_posix() in EXACT_PATHS:
        return True
    return (
        rel.parts[0] == "preview" and len(rel.parts) >= 2 and rel.suffix.lower() in PREVIEW_SUFFIXES
    )


def resolve_job_file(paths: Paths, job_id: str, rel_path: str) -> Path | None:
    """The file to serve, or None when the job id, the path or the target is not acceptable."""
    if not JOB_ID_RE.match(job_id) or not is_allowed(rel_path):
        return None
    job_dir = paths.job_dir(job_id)
    try:
        root = job_dir.resolve(strict=True)
        target = (job_dir / PurePosixPath(rel_path)).resolve(strict=True)
    except (OSError, RuntimeError):  # missing, dangling symlink, symlink loop
        return None
    if root != paths.jobs.resolve() / job_id or not target.is_relative_to(root):
        return None
    return target if target.is_file() else None


def build_router(db: Database, paths: Paths) -> APIRouter:
    router = APIRouter(prefix="/files", tags=["files"])

    @router.get("/jobs/{job_id}/{rel_path:path}")
    def get_job_file(
        job_id: str,
        rel_path: str,
        download: bool = Query(False, description="Serve with Content-Disposition: attachment"),
    ) -> FileResponse:
        if db.get_job(job_id) is None:
            raise HTTPException(404, "no such file")
        target = resolve_job_file(paths, job_id, rel_path)
        if target is None:
            raise HTTPException(404, "no such file")
        media_type = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        # FileResponse serves Range requests and sets Accept-Ranges, which the <video> element
        # needs to seek inside preview.mp4 / final.mp4.
        return FileResponse(
            target,
            media_type=media_type,
            filename=f"{job_id}-{target.name}" if download else None,
            content_disposition_type="attachment" if download else "inline",
        )

    return router


__all__ = ["CONTENT_TYPES", "EXACT_PATHS", "build_router", "is_allowed", "resolve_job_file"]
