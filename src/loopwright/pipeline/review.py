"""Human approval gate (ARCHITECTURE §11.3). Plain functions shared by the CLI and the local UI.

None of these run the pipeline or block: ``approve_job`` / ``revise_job`` only move the job into
the state the runner continues from (``run_job(job_id, until=...)`` is the caller's next step).
"""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any

from loopwright.config import Config, load_config
from loopwright.errors import LoopwrightError, ValidationFailure
from loopwright.log import get_logger
from loopwright.paths import Paths, get_paths
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.db import Database, JobRow
from loopwright.pipeline.jobs import read_json
from loopwright.pipeline.runner import parse_iso, runner_alive
from loopwright.pipeline.states import JobState
from loopwright.registry.store import Status as RegistryStatus

REVISABLE = frozenset({JobState.AWAITING_APPROVAL, JobState.PACKAGED, JobState.FAILED})
REJECTABLE = frozenset(
    {
        JobState.AWAITING_APPROVAL,
        JobState.PACKAGED,
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.WAITING_QUOTA,
    }
)
#: jobs in these states do not occupy a publishing slot
_NO_SLOT = frozenset({JobState.REJECTED, JobState.FAILED})


class GateError(ValidationFailure):
    """The requested human action is not valid for the job's current state (exit code 2)."""


def _job(db: Database, job_id: str) -> JobRow:
    job = db.get_job(job_id) or db.find_job(job_id)
    if job is None:
        raise GateError(f"unknown job: {job_id}")
    return job


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


# ------------------------------------------------------------------------------- scheduling
def next_publish_slot(db: Database, cfg: Config, now: datetime | None = None) -> str:
    """First ``cfg.publish.time_utc`` slot after ``now`` that keeps ``cadence_days`` distance to
    every already scheduled job (ISO-8601 UTC, ``Z`` suffix)."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    hh, mm = (int(x) for x in cfg.publish.time_utc.split(":")[:2])
    cadence = timedelta(days=max(1, int(cfg.publish.cadence_days)))
    taken: list[datetime] = []
    for j in db.list_jobs():
        if j.publish_at and j.state not in _NO_SLOT:
            try:
                taken.append(parse_iso(j.publish_at).astimezone(UTC))
            except ValueError:
                continue
    slot = datetime.combine(now.date(), time(hh, mm), tzinfo=UTC)
    if slot <= now:
        slot += timedelta(days=1)
    while any(abs(slot - t) < cadence for t in taken):
        slot += timedelta(days=1)
    return _iso(slot)


def _normalize_publish_at(text: str, now: datetime | None = None) -> str:
    try:
        dt = parse_iso(text)
    except ValueError as exc:
        raise GateError(f"--publish-at must be ISO-8601, got {text!r}") from exc
    if dt <= (now or datetime.now(UTC)):
        raise GateError(f"publish_at {text} is in the past")
    return _iso(dt)


# ------------------------------------------------------------------------------- the actions
def pending_assets(job_dir: Path, paths: Paths | None = None) -> list[dict[str, Any]]:
    """Fetched assets the job's soundscape uses that a human has not approved yet."""
    qc = Path(job_dir) / "reports" / "audio_qc.json"
    if not qc.is_file():
        return []
    try:
        checks = read_json(qc).get("checks", [])
    except (OSError, ValueError, AttributeError):
        return []
    ids: list[str] = []
    for c in checks:
        if c.get("id") == "A10":
            for a in (c.get("details") or {}).get("pending", []) or []:
                ids.append(str(a.get("id") if isinstance(a, dict) else a))
    if not ids:
        return []
    from loopwright.audio.assets import AssetLibrary

    lib = AssetLibrary((paths or get_paths()).assets_audio)
    out = []
    for aid in ids:
        info = lib.get(aid)
        if info is not None and info.status != "pending":
            continue  # approved since the QC ran
        out.append(
            {
                "id": aid,
                "status": info.status if info else "unknown",
                "source_url": info.source_url if info else "",
                "tags": list(info.tags) if info else [],
            }
        )
    return out


def _mark_registry(db: Database, job_id: str, status: RegistryStatus) -> None:
    """Mirror the human decision into the dedup registry (§13); never fails the gate."""
    from loopwright.registry import mark_job

    try:
        mark_job(db, job_id, status)
    except Exception as exc:
        get_logger(__name__).warning("registry mark_job(%s, %s) failed: %s", job_id, status, exc)


def approve_job(
    db: Database,
    job_id: str,
    publish_at: str | None = None,
    *,
    cfg: Config | None = None,
    now: datetime | None = None,
) -> JobRow:
    """AWAITING_APPROVAL → RENDERING with ``publish_at`` (default: next free slot)."""
    job = _job(db, job_id)
    if job.state is not JobState.AWAITING_APPROVAL:
        raise GateError(f"job {job.id} is {job.state}; only AWAITING_APPROVAL can be approved")
    cfg = cfg or load_config()
    when = _normalize_publish_at(publish_at, now) if publish_at else next_publish_slot(db, cfg, now)
    db.set_flags(job.id, approved_at=_iso(now or datetime.now(UTC)))
    out = db.transition(
        job.id, JobState.RENDERING, {"by": "human", "publish_at": when}, publish_at=when
    )
    _mark_registry(db, job.id, "approved")
    return out


def reject_job(db: Database, job_id: str, reason: str) -> JobRow:
    job = _job(db, job_id)
    if not reason.strip():
        raise GateError("a rejection needs a reason")
    if job.state not in REJECTABLE:
        raise GateError(f"job {job.id} is {job.state}; stop it first or let it finish")
    db.set_flags(job.id, rejected_by="human", quota=None)
    out = db.transition(
        job.id,
        JobState.REJECTED,
        {"by": "human", "reason": reason},
        error=f"rejected: {reason}",
        publish_at=None,
    )
    _mark_registry(db, job.id, "rejected")
    return out


def revise_job(ctx: RunContext, note: str) -> JobRow:
    """Queue a human revision: the job re-enters AUTHOR, where ``scene_reviser`` gets ``note``,
    then CHECK → … → AWAITING_APPROVAL again. The critic gets a fresh round budget."""
    job = ctx.job()
    if not note.strip():
        raise GateError("a revision needs a note")
    if job.state not in REVISABLE:
        raise GateError(f"job {job.id} is {job.state}; revise needs one of {sorted(REVISABLE)}")
    if runner_alive(job):
        raise GateError(f"job {job.id} is currently running")
    if not (ctx.job_dir / "scene" / "scene.py").is_file():
        raise GateError(f"job {job.id} has no scene yet; use `lw run` to resume it instead")
    ctx.db.set_flags(
        job.id,
        revise_note=note.strip(),
        revisions=int(job.flags.get("revisions", 0)) + 1,
        critique_cycle_start=int(job.flags.get("critique_round", 0)),
        check_failures=None,
        audio_qc_failures=None,
        critic_unresolved=None,
        failed_in=None,
        approved_at=None,
    )
    return ctx.db.transition(
        job.id, JobState.AUTHOR, {"by": "human", "revise_note": note.strip()[:500]}, error=None
    )


# --------------------------------------------------------------------------------- summary
def _read(path: Path) -> Any:
    try:
        return read_json(path) if path.is_file() else None
    except (OSError, ValueError):
        return None


def review_summary(
    db: Database, job_id: str, *, cfg: Config | None = None, paths: Paths | None = None
) -> dict[str, Any]:
    """Everything the approval screen shows, as plain data (the UI renders the same dict)."""
    job = _job(db, job_id)
    paths = paths or get_paths()
    cfg = cfg or load_config()
    job_dir = paths.job_dir(job.id)
    spec = _read(job_dir / "spec.json") or {}
    rounds = int(job.flags.get("critique_round", 0))
    critique = _read(job_dir / "reports" / f"critique_{rounds}.json") if rounds else None
    audio_qc = _read(job_dir / "reports" / "audio_qc.json")
    check = _read(job_dir / "reports" / "check.json")
    preview = job_dir / "preview" / "preview.mp4"
    contact = job_dir / "preview" / "contact.png"
    issues = (critique or {}).get("issues", [])
    return {
        "job": job.to_dict(),
        "concept": spec.get("concept"),
        "purpose": spec.get("purpose") or job.purpose,
        "viewpoint": spec.get("viewpoint"),
        "setting": spec.get("setting"),
        "duration_hours": job.flags.get("render_hours") or spec.get("duration_hours"),
        "palette": (spec.get("palette") or {}).get("ramps", {}),
        "visual_checks": None
        if check is None
        else {
            "passed": check.get("passed"),
            "summary": check.get("summary"),
            "checks": [
                {
                    k: c.get(k)
                    for k in ("id", "name", "passed", "warning", "value", "threshold", "fix_hint")
                }
                for c in check.get("checks", [])
            ],
        },
        "critique": None
        if critique is None
        else {
            "round": rounds,
            "scores": critique.get("scores", {}),
            "overall": critique.get("overall"),
            "verdict": critique.get("verdict"),
            "computed_pass": critique.get("computed_pass"),
            "unresolved": bool(job.flags.get("critic_unresolved")),
            "issues": issues,
        },
        "audio_qc": None
        if audio_qc is None
        else {
            "passed": audio_qc.get("passed"),
            "summary": audio_qc.get("summary"),
            "checks": [
                {
                    k: c.get(k)
                    for k in ("id", "name", "passed", "warning", "value", "threshold", "fix_hint")
                }
                for c in audio_qc.get("checks", [])
            ],
        },
        "pending_assets": pending_assets(job_dir, paths),
        "metadata": spec.get("publish"),
        "layers_plan": spec.get("layers_plan"),
        "preview": str(preview) if preview.is_file() else None,
        "contact_sheet": str(contact) if contact.is_file() else None,
        "suggested_publish_at": job.publish_at or next_publish_slot(db, cfg),
    }


def format_review(s: dict[str, Any]) -> str:
    """One-screen plain-text rendering of ``review_summary``."""
    job = s["job"]
    lines = [
        f"{job['id']}   [{job['state']}]",
        f"  purpose : {s['purpose'] or '-'}    hours: {s['duration_hours'] or '-'}",
        f"  concept : {s['concept'] or '-'}",
        f"  view    : {s['viewpoint'] or '-'}  |  {s['setting'] or '-'}",
    ]
    if job.get("error"):
        lines.append(f"  error   : {job['error']}")
    lines.append("  palette :")
    for name, colors in (s["palette"] or {}).items():
        lines.append(f"    {name:<14} {' '.join(colors)}")
    vc = s["visual_checks"]
    lines.append(f"  visual checks: {vc['summary'] if vc else 'not run'}")
    cr = s["critique"]
    if cr is None:
        lines.append("  critic  : not run")
    else:
        verdict = "PASS" if cr["computed_pass"] else "NOT PASSED"
        flag = "  ** unresolved after max rounds **" if cr["unresolved"] else ""
        lines.append(f"  critic  : round {cr['round']}  overall {cr['overall']}  {verdict}{flag}")
        lines.append("    " + "  ".join(f"{k}={v}" for k, v in cr["scores"].items()))
        for i in cr["issues"]:
            lines.append(f"    - [{i.get('severity')}] {i.get('id')}: {i.get('description')}")
    aq = s["audio_qc"]
    if aq is None:
        lines.append("  audio QC: not run")
    else:
        lines.append(f"  audio QC: {aq['summary']}")
        for c in aq["checks"]:
            mark = "FAIL" if not c["passed"] else ("warn" if c.get("warning") else "ok  ")
            lines.append(
                f"    {mark} {c['id']:<4}{c['name']:<20} {c['value']!s:<12} ({c['threshold']})"
            )
    if s["pending_assets"]:
        lines.append("  pending assets (approve before the final render: lw assets approve <id>):")
        for a in s["pending_assets"]:
            lines.append(f"    - {a['id']}  {a['source_url']}")
    else:
        lines.append("  pending assets: none")
    meta = s["metadata"]
    if meta:
        lines.append(f"  title   : {meta.get('title')}")
        lines.append(f"  tags    : {', '.join(meta.get('tags', []))}")
        desc = (meta.get("description") or "").strip().splitlines()
        if desc:
            lines.append(f"  descr.  : {desc[0][:100]}{' …' if len(desc) > 1 else ''}")
    else:
        lines.append("  metadata: not written yet")
    lines.append(f"  preview : {s['preview'] or s['contact_sheet'] or 'none'}")
    lines.append(f"  next slot: {s['suggested_publish_at']}")
    lines.append(
        f"  actions : lw approve {job['id']} [--publish-at ISO] | "
        f'lw revise {job["id"]} --note "..." | lw reject {job["id"]} --reason "..."'
    )
    return "\n".join(lines)


def open_preview(path: str) -> bool:
    """Best-effort, non-blocking ``xdg-open``; False when no opener is available."""
    import shutil
    import subprocess

    opener = shutil.which("xdg-open") or shutil.which("open")
    if opener is None:
        return False
    try:
        subprocess.Popen(
            [opener, path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    return True


__all__ = [
    "GateError",
    "LoopwrightError",
    "approve_job",
    "format_review",
    "next_publish_slot",
    "open_preview",
    "pending_assets",
    "reject_job",
    "review_summary",
    "revise_job",
]
