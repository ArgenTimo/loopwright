"""Reclaim disk from finished jobs (ARCHITECTURE §15 ``lw gc``).

Rendered files are disposable: a job can always be re-rendered from ``spec.json`` + ``scene/`` +
seed (I8). ``render/`` of jobs that are already uploaded (SCHEDULED) or dead (REJECTED/FAILED) is
therefore safe to delete once they are old enough. Previews are kept for SCHEDULED jobs (the UI
history shows them) and dropped for dead ones.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loopwright.paths import Paths, get_paths
from loopwright.pipeline.db import Database
from loopwright.pipeline.states import JobState

#: Jobs in these states no longer need their rendered output.
COLLECTABLE: dict[JobState, tuple[str, ...]] = {
    JobState.SCHEDULED: ("render",),
    JobState.REJECTED: ("render", "preview"),
    JobState.FAILED: ("render", "preview"),
}
_AGE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*$", re.I)
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def parse_age(text: str) -> timedelta:
    """``"14d"``, ``"36h"``, ``"2w"`` → timedelta. Raises ``ValueError`` on anything else."""
    m = _AGE.match(text)
    if not m:
        raise ValueError(f"bad age {text!r}; use e.g. 14d, 36h, 2w")
    return timedelta(seconds=float(m.group(1)) * _UNITS[m.group(2).lower()])


def dir_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@dataclass
class GcCandidate:
    job_id: str
    state: str
    updated_at: str
    dirs: list[Path]
    bytes: int


@dataclass
class GcResult:
    candidates: list[GcCandidate] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    bytes_freed: int = 0
    dry_run: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "dry_run": self.dry_run,
            "jobs": [
                {
                    "job_id": c.job_id,
                    "state": c.state,
                    "bytes": c.bytes,
                    "dirs": [d.name for d in c.dirs],
                }
                for c in self.candidates
            ],
            "deleted": self.deleted,
            "bytes_freed": self.bytes_freed,
        }


def _parse_ts(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(UTC)


def collect(
    db: Database,
    older_than: timedelta,
    *,
    paths: Paths | None = None,
    now: datetime | None = None,
    dry_run: bool = True,
) -> GcResult:
    """Find (and optionally delete) disposable output of finished jobs older than ``older_than``."""
    paths = paths or get_paths()
    cutoff = (now or datetime.now(UTC)) - older_than
    result = GcResult(dry_run=dry_run)
    for job in db.list_jobs():
        subdirs = COLLECTABLE.get(job.state)
        if subdirs is None or _parse_ts(job.updated_at) > cutoff:
            continue
        job_dir = paths.job_dir(job.id)
        present = [job_dir / s for s in subdirs if (job_dir / s).is_dir()]
        present = [d for d in present if any(d.iterdir())]
        if not present:
            continue
        size = sum(dir_size(d) for d in present)
        result.candidates.append(GcCandidate(job.id, str(job.state), job.updated_at, present, size))
        if not dry_run:
            for d in present:
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(exist_ok=True)  # keep the workspace shape intact for a re-render
            result.deleted.append(job.id)
            result.bytes_freed += size
    return result
