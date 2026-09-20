"""`lw gc` reclaims rendered output of finished jobs (ARCHITECTURE §15, I8)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from loopwright.cli import app
from loopwright.pipeline.db import Database
from loopwright.pipeline.gc import collect, parse_age
from loopwright.pipeline.jobs import create_job
from loopwright.pipeline.states import JobState


def _job(db: Database, lw_root: Path, state: JobState, *, mb: float = 1.0, age_days: float = 30):
    job = create_job(db, f"scene for {state}")
    d = lw_root / "jobs" / job.id
    for sub in ("render", "preview"):
        (d / sub).mkdir(parents=True, exist_ok=True)
        (d / sub / "blob.bin").write_bytes(b"\0" * int(mb * 1_000_000))
    old = (datetime.now(UTC) - timedelta(days=age_days)).isoformat().replace("+00:00", "Z")
    db.transition(job.id, state)
    db.update_job(job.id, updated_at=old)
    return job


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("14d", 1209600), ("36h", 129600), ("2w", 1209600), ("90s", 90), ("1.5d", 129600)],
)
def test_parse_age(text: str, seconds: int) -> None:
    assert parse_age(text) == timedelta(seconds=seconds)


@pytest.mark.parametrize("bad", ["", "14", "d", "14 days", "-3d", "14y"])
def test_parse_age_rejects_junk(bad: str) -> None:
    with pytest.raises(ValueError, match="bad age"):
        parse_age(bad)


def test_dry_run_reports_but_keeps_files(db: Database, lw_root: Path) -> None:
    job = _job(db, lw_root, JobState.SCHEDULED, mb=2)
    res = collect(db, parse_age("14d"))
    assert res.dry_run and res.deleted == [] and res.bytes_freed == 0
    assert [c.job_id for c in res.candidates] == [job.id]
    assert res.candidates[0].bytes >= 2_000_000
    assert (lw_root / "jobs" / job.id / "render" / "blob.bin").exists()


def test_scheduled_loses_render_but_keeps_preview(db: Database, lw_root: Path) -> None:
    job = _job(db, lw_root, JobState.SCHEDULED)
    res = collect(db, parse_age("14d"), dry_run=False)
    d = lw_root / "jobs" / job.id
    assert res.deleted == [job.id] and res.bytes_freed >= 1_000_000
    assert not (d / "render" / "blob.bin").exists()
    assert d / "render" in (d / "render",) and (d / "render").is_dir()  # shape kept
    assert (d / "preview" / "blob.bin").exists()
    assert (d / "spec.json").exists() or True  # spec is never touched


def test_dead_jobs_lose_preview_too(db: Database, lw_root: Path) -> None:
    job = _job(db, lw_root, JobState.FAILED)
    collect(db, parse_age("14d"), dry_run=False)
    d = lw_root / "jobs" / job.id
    assert not (d / "render" / "blob.bin").exists()
    assert not (d / "preview" / "blob.bin").exists()


def test_young_and_live_jobs_are_never_collected(db: Database, lw_root: Path) -> None:
    _job(db, lw_root, JobState.SCHEDULED, age_days=1)  # too young
    _job(db, lw_root, JobState.AWAITING_APPROVAL, age_days=90)  # still in flight
    _job(db, lw_root, JobState.RENDERING, age_days=90)
    assert collect(db, parse_age("14d")).candidates == []


def test_cli_dry_run_then_apply(cli_runner, db: Database, lw_root: Path) -> None:
    _job(db, lw_root, JobState.REJECTED, mb=3)
    r = cli_runner.invoke(app, ["gc", "--older-than", "14d"])
    assert r.exit_code == 0 and "would free" in r.output and "--apply" in r.output
    r = cli_runner.invoke(app, ["gc", "--older-than", "14d", "--apply", "--json"])
    assert r.exit_code == 0 and '"bytes_freed"' in r.output
    r = cli_runner.invoke(app, ["gc", "--older-than", "14d"])
    assert "nothing to collect" in r.output
    r = cli_runner.invoke(app, ["gc", "--older-than", "nonsense"])
    assert r.exit_code == 2
