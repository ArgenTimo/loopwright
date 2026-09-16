"""Job creation and workspace layout (ARCHITECTURE §11.2)."""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loopwright.paths import Paths, get_paths
from loopwright.pipeline.db import Database, JobRow, utcnow
from loopwright.pipeline.states import JobState

PURPOSES = ("sleep", "focus", "relax")
SUBDIRS = ("scene", "preview", "reports", "render", "publish", "llm")


def slugify(text: str, max_words: int = 4, max_len: int = 32) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    stop = {"a", "an", "the", "for", "in", "of", "on", "at", "with", "and", "to", "from"}
    words = [w for w in words if w not in stop] or words
    slug = "-".join(words[:max_words])[:max_len].strip("-")
    return slug or "scene"


def new_job_id(prompt: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{now:%Y%m%d}-{slugify(prompt)}-{secrets.token_hex(2)}"


def write_atomic(path: Path, data: str | bytes) -> None:
    """Write via temp file + rename so readers never see a partial file (§11.1)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if isinstance(data, bytes) else "w"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, mode) as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, obj: Any) -> None:
    write_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    with path.open() as fh:
        return json.load(fh)


def create_job(
    db: Database,
    prompt: str,
    purpose: str | None = None,
    hours: int | None = None,
    paths: Paths | None = None,
    extra_input: dict[str, Any] | None = None,
) -> JobRow:
    """Create the DB row and workspace; the job starts in CREATED."""
    paths = paths or get_paths()
    if purpose not in (None, "auto", *PURPOSES):
        raise ValueError(f"purpose must be one of {PURPOSES} or auto")
    purpose = None if purpose == "auto" else purpose
    job_id = new_job_id(prompt)
    while (paths.jobs / job_id).exists():
        job_id = new_job_id(prompt)
    job_dir = paths.jobs / job_id
    for sub in SUBDIRS:
        (job_dir / sub).mkdir(parents=True, exist_ok=True)
    inp = {
        "prompt": prompt,
        "purpose": purpose,
        "hours": hours,
        "created_at": utcnow(),
        **(extra_input or {}),
    }
    write_json_atomic(job_dir / "input.json", inp)
    now = utcnow()
    job = JobRow(
        id=job_id,
        slug=slugify(prompt),
        title=None,
        state=JobState.CREATED,
        purpose=purpose,
        prompt=prompt,
        created_at=now,
        updated_at=now,
        flags={"requested_hours": hours} if hours else {},
    )
    db.insert_job(job)
    return job
