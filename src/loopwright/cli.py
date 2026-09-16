"""``lw`` command-line interface (ARCHITECTURE §15).

Commands that belong to later milestones are stubs that exit 1 with a clear message; they are
replaced milestone by milestone. Exit codes: 0 ok, 2 validation failure, 3 check failure,
4 quota/rate limit, 1 other.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from loopwright import ENGINE_API_VERSION, __version__
from loopwright.errors import LoopwrightError

app = typer.Typer(add_completion=False, rich_markup_mode=None)
effects_app = typer.Typer(no_args_is_help=True, help="Effect registry")
assets_app = typer.Typer(no_args_is_help=True, help="Audio asset library")
registry_app = typer.Typer(no_args_is_help=True, help="Dedup registry")
spec_app = typer.Typer(no_args_is_help=True, help="SceneSpec tools")
app.add_typer(effects_app, name="effects")
app.add_typer(assets_app, name="assets")
app.add_typer(registry_app, name="registry")
app.add_typer(spec_app, name="spec")

JSON_OPT = Annotated[bool, typer.Option("--json", help="Machine-readable output")]


def _emit(obj: Any, as_json: bool, text: str | None = None) -> None:
    if as_json:
        typer.echo(json.dumps(obj, indent=2, ensure_ascii=False))
    elif text is not None:
        typer.echo(text)


def _not_implemented(milestone: str) -> None:
    typer.echo(f"not implemented yet (planned for {milestone})", err=True)
    raise typer.Exit(1)


def _db():
    from loopwright.pipeline.db import Database

    return Database()


def _resolve_job(db: Any, ref: str) -> Any:
    job = db.find_job(ref)
    if job is None:
        typer.echo(f"unknown job: {ref}", err=True)
        raise typer.Exit(2)
    return job


# ----------------------------------------------------------------------------------------- root
@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Print version and exit")] = False,
) -> None:
    if version:
        typer.echo(f"loopwright {__version__} (engine API {ENGINE_API_VERSION})")
        raise typer.Exit(0)
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)


@app.command()
def new(
    prompt: str,
    purpose: Annotated[
        str | None, typer.Option(help="sleep|focus|relax (default: decided by spec_writer)")
    ] = None,
    hours: Annotated[int | None, typer.Option(help="3|8|10")] = None,
    run_until: Annotated[str, typer.Option(help="approval|spec|check|none")] = "approval",
    as_json: JSON_OPT = False,
) -> None:
    """Create a job from a prompt and run the pipeline."""
    from loopwright.pipeline.jobs import create_job

    db = _db()
    job = create_job(db, prompt, purpose=purpose, hours=hours)
    _emit(job.to_dict(), as_json, f"created {job.id} ({job.state})")
    if run_until != "none":
        _run_job(job.id, until=run_until, as_json=as_json)


def _run_job(job_id: str, until: str = "approval", as_json: bool = False) -> None:
    try:
        from loopwright.pipeline.runner import run_job
    except ImportError:
        _not_implemented("M4")
        return
    result = run_job(job_id, until=until)
    _emit(result, as_json, f"{job_id}: {result['state']}")


@app.command()
def ideas(
    n: int = 10, purpose: str | None = None, create: bool = False, as_json: JSON_OPT = False
) -> None:
    """Ask the ideator for concepts (dedup-filtered)."""
    _not_implemented("M5")


@app.command()
def status(job: Annotated[str | None, typer.Argument()] = None, as_json: JSON_OPT = False) -> None:
    """Show all jobs or one job."""
    db = _db()
    if job:
        j = _resolve_job(db, job)
        events = [e.to_dict() for e in db.events(j.id, kinds={"state"})]
        if as_json:
            _emit({"job": j.to_dict(), "events": events}, True)
            return
        typer.echo(
            f"{j.id}\n  state:   {j.state}\n  purpose: {j.purpose or '-'}\n  prompt:  {j.prompt}"
        )
        if j.error:
            typer.echo(f"  error:   {j.error}")
        if j.flags:
            typer.echo(f"  flags:   {json.dumps(j.flags)}")
        for e in events:
            typer.echo(f"  {e['ts']}  {e['from_state'] or '-':>18} -> {e['to_state']}")
        return
    jobs = db.list_jobs()
    if as_json:
        _emit([j.to_dict() for j in jobs], True)
        return
    if not jobs:
        typer.echo('no jobs yet — try: lw new "night shift in an orbital observatory, for focus"')
        return
    for j in jobs:
        typer.echo(f"{j.id:<44} {j.state:<18} {j.purpose or '-':<6} {j.created_at}")


@app.command()
def run(job: str, until: str = "approval", as_json: JSON_OPT = False) -> None:
    """Continue the pipeline from the job's current state."""
    db = _db()
    j = _resolve_job(db, job)
    _run_job(j.id, until=until, as_json=as_json)


@app.command()
def stop(job: str, as_json: JSON_OPT = False) -> None:
    """Cancel the running stage; job -> CANCELLED (workspace kept)."""
    _not_implemented("M8")


@app.command()
def preview(job: str, as_json: JSON_OPT = False) -> None:
    """Render preview artifacts (contact, motion, seam sheets, preview.mp4)."""
    _not_implemented("M1")


@app.command()
def check(job: str, visual: bool = False, audio: bool = False, as_json: JSON_OPT = False) -> None:
    """Run visual (§12) and/or audio (§8.5) checks."""
    _not_implemented("M1")


@app.command()
def review(job: str) -> None:
    """Print the approval-gate summary and open the preview."""
    _not_implemented("M4")


@app.command()
def approve(job: str, publish_at: str | None = None) -> None:
    """Approve a job for final render (and scheduling)."""
    _not_implemented("M4")


@app.command()
def reject(job: str, reason: str = typer.Option(..., "--reason")) -> None:
    """Reject a job."""
    _not_implemented("M4")


@app.command()
def revise(job: str, note: str = typer.Option(..., "--note")) -> None:
    """Send a revision note to the scene_reviser; returns to CHECK."""
    _not_implemented("M4")


@app.command()
def render(job: str, hours: int | None = None, as_json: JSON_OPT = False) -> None:
    """Final loop clip + audio + mux + render_qc."""
    _not_implemented("M6")


@app.command()
def upload(job: str, publish_at: str | None = None, as_json: JSON_OPT = False) -> None:
    """Upload to YouTube as private scheduled."""
    _not_implemented("M6")


@app.command()
def gc(older_than: str = "14d") -> None:
    """Delete render/ of uploaded jobs older than the given age."""
    _not_implemented("M7")


@app.command()
def ui(port: int | None = None, open_browser: bool = False) -> None:
    """Start the local UI and the pipeline worker in one process (§21)."""
    _not_implemented("M8")


# ------------------------------------------------------------------------------------- effects
@effects_app.command("list")
def effects_list(as_json: JSON_OPT = False) -> None:
    """List registered effects (with full param schemas under --json)."""
    _not_implemented("M1")


@effects_app.command("doc")
def effects_doc() -> None:
    """Regenerate docs/EFFECTS.md from the registry."""
    _not_implemented("M1")


@effects_app.command("promote")
def effects_promote(job: str, class_name: str) -> None:
    """Promote a local effect from a job into the library (human action)."""
    _not_implemented("M2")


# -------------------------------------------------------------------------------------- assets
@assets_app.command("search")
def assets_search(text: str, as_json: JSON_OPT = False) -> None:
    """Local asset search."""
    _not_implemented("M3")


@assets_app.command("fetch")
def assets_fetch(query: str, tags: str = "", limit: int = 10, as_json: JSON_OPT = False) -> None:
    """Fetch CC0 sounds from Freesound into the library (pending approval)."""
    _not_implemented("M3")


@assets_app.command("approve")
def assets_approve(asset_id: str) -> None:
    """Approve a pending fetched asset."""
    _not_implemented("M3")


# ------------------------------------------------------------------------------------ registry
@registry_app.command("similar")
def registry_similar(text: str, as_json: JSON_OPT = False) -> None:
    """Top-10 nearest registry concepts."""
    _not_implemented("M5")


@registry_app.command("add-external")
def registry_add_external(dedup_text: str) -> None:
    """Record a concept published outside Loopwright."""
    _not_implemented("M5")


# ---------------------------------------------------------------------------------------- spec
@spec_app.command("validate")
def spec_validate(path: Path, as_json: JSON_OPT = False) -> None:
    """Validate a SceneSpec JSON file; prints all errors at once."""
    _not_implemented("M1")


def main() -> None:
    try:
        app()
    except LoopwrightError as exc:  # pragma: no cover - exercised via subprocess tests later
        typer.echo(f"error: {exc}", err=True)
        sys.exit(exc.exit_code)


if __name__ == "__main__":
    main()
