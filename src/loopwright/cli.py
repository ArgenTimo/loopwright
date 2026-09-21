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


def _job_dir(ref: str) -> Path:
    """Resolve a job reference (id, id prefix, slug, or a directory path) to a workspace dir."""
    from loopwright.paths import get_paths

    p = Path(ref)
    if p.is_dir() and (p / "spec.json").is_file():
        return p.resolve()
    paths = get_paths()
    if (paths.jobs / ref).is_dir():
        return paths.jobs / ref
    job = _db().find_job(ref)
    if job is None:
        typer.echo(f"unknown job: {ref}", err=True)
        raise typer.Exit(2)
    return paths.job_dir(job.id)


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
    from loopwright.pipeline.runner import exit_code, run_job

    result = run_job(job_id, until=until)
    text = f"{job_id}: {result['state']}"
    if result.get("error"):
        text += f" — {result['error']}"
    _emit(result, as_json, text)
    code = exit_code(result)
    if code:
        raise typer.Exit(code)


@app.command()
def ideas(
    n: int = 10, purpose: str | None = None, create: bool = False, as_json: JSON_OPT = False
) -> None:
    """Ask the ideator for concepts (dedup-filtered); --create makes CREATED jobs."""
    from loopwright.config import load_config
    from loopwright.paths import get_paths
    from loopwright.registry.ideas import generate_ideas
    from loopwright.schema.spec import PURPOSES

    if purpose is not None and purpose not in PURPOSES:
        typer.echo(f"--purpose must be one of: {', '.join(PURPOSES)}", err=True)
        raise typer.Exit(2)
    if not 1 <= n <= 50:
        typer.echo("--n must be between 1 and 50", err=True)
        raise typer.Exit(2)
    try:
        report = generate_ideas(
            _db(), load_config(), get_paths(), n=n, purpose=purpose, create=create
        )
    except LoopwrightError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(exc.exit_code) from None
    if as_json:
        _emit(report.to_dict(), True)
        return
    typer.echo(
        f"{len(report.kept)} idea(s) kept, {len(report.dropped)} dropped "
        f"(embedder {report.embedder}, drop at >= {report.review_threshold:.2f})"
    )
    for i, item in enumerate(report.kept, 1):
        near = (
            f"nearest {item.nearest_slug} {item.nearest_score:.2f}"
            if item.nearest_slug and item.nearest_score is not None
            else "registry empty"
        )
        typer.echo(f"{i:>2}. [{item.purpose}] {item.prompt}")
        typer.echo(f"    {item.dedup_text}")
        typer.echo(f"    {near}" + (f" · job {item.job_id}" if item.job_id else ""))
    for item in report.dropped:
        typer.echo(f" x  [{item.purpose}] {item.prompt}\n    dropped: {item.drop_reason}")
    if create and report.kept:
        typer.echo("next: lw run <job>")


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
    """Continue (or resume) the pipeline from the job's current state."""
    from loopwright.pipeline.runner import UNTIL, exit_code, run_job

    if until not in UNTIL:
        typer.echo(f"--until must be one of: {', '.join(UNTIL)}", err=True)
        raise typer.Exit(2)
    db = _db()
    j = _resolve_job(db, job)
    result = run_job(j.id, until=until)
    text = f"{j.id}: {result['state']}"
    if result.get("error"):
        text += f"\n  {result['error']}"
    _emit(result, as_json, text)
    raise typer.Exit(exit_code(result))


@app.command()
def stop(job: str, as_json: JSON_OPT = False) -> None:
    """Cancel the running stage; job -> CANCELLED (workspace kept)."""
    from loopwright.pipeline.runner import stop_job

    db = _db()
    j = _resolve_job(db, job)
    try:
        after = stop_job(db, j.id)
    except LoopwrightError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    _emit(after.to_dict(), as_json, f"{after.id}: {after.state}")
    raise typer.Exit(0 if after.state == "CANCELLED" else 1)


@app.command()
def preview(
    job: str,
    no_video: Annotated[bool, typer.Option("--no-video", help="Skip preview.mp4")] = False,
    as_json: JSON_OPT = False,
) -> None:
    """Render preview artifacts (contact, motion, seam sheets, preview.mp4) into <job>/preview/."""
    from loopwright.config import load_config
    from loopwright.engine.preview import make_previews

    job_dir = _job_dir(job)
    cfg = load_config()
    out = make_previews(job_dir, workers=cfg.render.workers, with_video=not no_video)
    _emit(
        {k: str(v) for k, v in out.items()}, as_json, "\n".join(f"{k}: {v}" for k, v in out.items())
    )


@app.command()
def check(
    job: str,
    visual: bool = False,
    audio: bool = False,
    seconds: Annotated[
        int, typer.Option(help="Audio sample length for --audio (default 600)")
    ] = 600,
    as_json: JSON_OPT = False,
) -> None:
    """Run visual (§12) and/or audio (§8.5) checks; exit 3 on failure."""
    from loopwright.config import load_config

    job_dir = _job_dir(job)
    cfg = load_config()
    if not visual and not audio:
        visual = True
    reports: dict[str, Any] = {}
    ok = True
    if visual:
        from loopwright.checks.visual import run_visual_checks

        rep = run_visual_checks(job_dir, cfg)
        reports["visual"] = rep.model_dump(mode="json")
        ok = ok and rep.passed
    if audio:
        try:
            from loopwright.checks.audio import run_audio_checks
        except ImportError:
            _not_implemented("M3")
            return
        arep = run_audio_checks(job_dir, cfg, seconds=seconds)
        reports["audio"] = arep.model_dump(mode="json")
        ok = ok and arep.passed
    if as_json:
        _emit(reports, True)
    else:
        for kind, rep in reports.items():
            typer.echo(f"[{kind}] {'PASS' if rep['passed'] else 'FAIL'}")
            for c in rep["checks"]:
                mark = "FAIL" if not c["passed"] else ("warn" if c.get("warning") else "ok  ")
                line = f"  {mark} {c['id']:<4} {c['name']:<22} value={c.get('value')!s:<12} threshold={c.get('threshold')!s}"
                typer.echo(line)
                if not c["passed"] and c.get("fix_hint"):
                    typer.echo(f"       hint: {c['fix_hint']}")
    raise typer.Exit(0 if ok else 3)


@app.command()
def review(
    job: str,
    open_preview: Annotated[
        bool | None,
        typer.Option("--open/--no-open", help="Open preview.mp4 (default: only on a terminal)"),
    ] = None,
    as_json: JSON_OPT = False,
) -> None:
    """Print the approval-gate summary and open the preview."""
    from loopwright.pipeline import review as gate

    db = _db()
    j = _resolve_job(db, job)
    summary = gate.review_summary(db, j.id)
    _emit(summary, as_json, gate.format_review(summary))
    wants_open = sys.stdout.isatty() and not as_json if open_preview is None else open_preview
    if wants_open and summary["preview"] and not gate.open_preview(summary["preview"]):
        typer.echo("(no xdg-open available; open the preview path manually)", err=True)


@app.command()
def approve(
    job: str,
    publish_at: Annotated[
        str | None, typer.Option("--publish-at", help="ISO-8601; default: next free slot")
    ] = None,
    as_json: JSON_OPT = False,
) -> None:
    """Approve a job for final render (and scheduling)."""
    from loopwright.pipeline import review as gate

    db = _db()
    j = _resolve_job(db, job)
    try:
        after = gate.approve_job(db, j.id, publish_at)
    except LoopwrightError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(exc.exit_code) from None
    _emit(
        after.to_dict(),
        as_json,
        f"{after.id}: {after.state}, publish_at {after.publish_at} — next: lw render {after.id}",
    )


@app.command()
def reject(
    job: str, reason: str = typer.Option(..., "--reason"), as_json: JSON_OPT = False
) -> None:
    """Reject a job."""
    from loopwright.pipeline import review as gate

    db = _db()
    j = _resolve_job(db, job)
    try:
        after = gate.reject_job(db, j.id, reason)
    except LoopwrightError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(exc.exit_code) from None
    _emit(after.to_dict(), as_json, f"{after.id}: {after.state}")


@app.command()
def revise(
    job: str,
    note: str = typer.Option(..., "--note"),
    no_run: Annotated[
        bool, typer.Option("--no-run", help="Only queue the revision; continue with lw run")
    ] = False,
    as_json: JSON_OPT = False,
) -> None:
    """Send a revision note to the scene_reviser; returns to CHECK and runs until approval."""
    from loopwright.pipeline import review as gate
    from loopwright.pipeline.context import RunContext
    from loopwright.pipeline.runner import exit_code, run_job

    db = _db()
    j = _resolve_job(db, job)
    ctx = RunContext(job_id=j.id, db=db)
    try:
        after = gate.revise_job(ctx, note)
    except LoopwrightError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(exc.exit_code) from None
    if no_run:
        _emit(after.to_dict(), as_json, f"{after.id}: {after.state} (revision queued)")
        return
    result = run_job(j.id, until="approval", ctx=ctx)
    text = f"{j.id}: {result['state']}"
    if result.get("error"):
        text += f"\n  {result['error']}"
    _emit(result, as_json, text)
    raise typer.Exit(exit_code(result))


@app.command()
def render(
    job: str,
    hours: Annotated[
        int | None, typer.Option("--hours", help="1|3|8|10; overrides spec.duration_hours")
    ] = None,
    as_json: JSON_OPT = False,
) -> None:
    """Final loop clip + audio + mux + render_qc (RENDERING → PACKAGED)."""
    from loopwright.pipeline.runner import exit_code, run_job
    from loopwright.pipeline.stages.render import start_render
    from loopwright.pipeline.states import JobState

    db = _db()
    j = _resolve_job(db, job)
    if j.state is JobState.AWAITING_APPROVAL:
        typer.echo(
            f"{j.id} is AWAITING_APPROVAL — approve it first: lw approve {j.id}"
            + (f" (then lw render {j.id} --hours {hours})" if hours else ""),
            err=True,
        )
        raise typer.Exit(2)
    try:
        start_render(db, j.id, hours)
    except LoopwrightError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(exc.exit_code) from None
    result = run_job(j.id, until="render")
    _render_result(j.id, result, as_json)
    raise typer.Exit(exit_code(result))


def _render_result(job_id: str, result: dict[str, Any], as_json: bool) -> None:
    """Print the render outcome with the R1–R7 table (and the same data under --json)."""
    from loopwright.pipeline.jobs import read_json

    job_dir = _job_dir(job_id)
    final = job_dir / "render" / "final.mp4"
    qc_path = job_dir / "reports" / "render_qc.json"
    qc = None
    if qc_path.is_file():
        try:
            qc = read_json(qc_path)
        except (OSError, ValueError):
            qc = None
    payload = {**result, "final": str(final) if final.is_file() else None, "render_qc": qc}
    lines = [f"{job_id}: {result['state']}"]
    if result.get("error"):
        lines.append(f"  {result['error']}")
    if qc:
        lines.append(f"  render QC: {qc['summary']}")
        for c in qc["checks"]:
            mark = "FAIL" if not c["passed"] else "ok  "
            lines.append(f"    {mark} {c['id']:<3} {c['name']:<12} {c['value']}")
    if final.is_file():
        lines.append(f"  {final}  ({final.stat().st_size / 1e6:.0f} MB)")
        lines.append(f"  next: lw upload {job_id}")
    _emit(payload, as_json, "\n".join(lines))


@app.command()
def upload(
    job: str,
    publish_at: Annotated[
        str | None, typer.Option("--publish-at", help="ISO-8601; default: the job's slot")
    ] = None,
    as_json: JSON_OPT = False,
) -> None:
    """Upload to YouTube as a private scheduled video (PACKAGED → SCHEDULED)."""
    from loopwright.errors import CredentialInvalid
    from loopwright.pipeline.runner import exit_code, run_job
    from loopwright.pipeline.stages.upload import start_upload
    from loopwright.pipeline.states import JobState
    from loopwright.publish import youtube

    db = _db()
    j = _resolve_job(db, job)
    if j.state is JobState.SCHEDULED:
        _emit(j.to_dict(), as_json, f"{j.id} is already scheduled: https://youtu.be/{j.video_id}")
        return
    if not youtube.have_credentials():
        if not sys.stdin.isatty():
            typer.echo(
                "no YouTube OAuth token; run `lw upload` from a terminal to authorize", err=True
            )
            raise typer.Exit(2)
        typer.echo("authorizing with YouTube (a browser window will open)…")
        try:
            youtube.authorize()
        except CredentialInvalid as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(2) from None
    try:
        start_upload(db, j.id, publish_at)
    except LoopwrightError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(exc.exit_code) from None
    result = run_job(j.id, until="upload")
    after = db.get_job(j.id)
    text = f"{j.id}: {result['state']}"
    if after is not None and after.video_id:
        text += f"  https://youtu.be/{after.video_id}  (publishes {after.publish_at})"
    if result.get("error"):
        text += f"\n  {result['error']}"
    _emit({**result, "video_id": after.video_id if after else None}, as_json, text)
    raise typer.Exit(exit_code(result))


@app.command()
def gc(
    older_than: Annotated[str, typer.Option(help="Age such as 14d, 36h, 2w")] = "14d",
    apply: Annotated[
        bool, typer.Option("--apply", help="Actually delete (default: dry run)")
    ] = False,
    as_json: JSON_OPT = False,
) -> None:
    """Delete disposable output (render/, and preview/ of dead jobs) of finished old jobs."""
    from loopwright.pipeline.gc import collect, parse_age

    try:
        age = parse_age(older_than)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    result = collect(_db(), age, dry_run=not apply)
    if as_json:
        _emit(result.to_dict(), True)
        return
    if not result.candidates:
        typer.echo(f"nothing to collect older than {older_than}")
        return
    total = sum(c.bytes for c in result.candidates)
    for c in result.candidates:
        dirs = ", ".join(d.name + "/" for d in c.dirs)
        typer.echo(f"{c.job_id:<44} {c.state:<10} {c.bytes / 1e6:8.1f} MB  {dirs}")
    verb = "freed" if apply else "would free"
    typer.echo(f"{verb} {total / 1e6:.1f} MB across {len(result.candidates)} job(s)")
    if not apply:
        typer.echo("re-run with --apply to delete")


def _port_holder(port: int) -> str | None:
    """``None`` when ``port`` is free on 127.0.0.1, else a short description of who holds it."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            pass
        else:
            return None
    name = _port_process(port)
    return f" by {name}" if name else ""


def _port_process(port: int) -> str | None:
    """Best-effort name of the process listening on ``port`` (Linux; None when unknown)."""
    import contextlib
    import subprocess

    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.run(
            ["ss", "-ltnp", f"sport = :{port}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        for line in out.splitlines()[1:]:
            if "users:" in line:
                return line.split('users:(("', 1)[1].split('"', 1)[0]
    return None


@app.command()
def ui(
    port: int | None = None,
    open_browser: Annotated[
        bool, typer.Option("--open", help="Open the UI in the default browser")
    ] = False,
) -> None:
    """Start the local UI and the pipeline worker in one process (§21)."""
    import threading
    import webbrowser

    import uvicorn

    from loopwright.config import load_config
    from loopwright.ui.app import create_app

    cfg = load_config()
    chosen = port or cfg.ui.port
    url = f"http://127.0.0.1:{chosen}"
    # Claim the port before announcing the URL: another program may already own it, and printing
    # its address as ours sends the human to somebody else's page (this happened — a neighbouring
    # project was serving 8765).
    holder = _port_holder(chosen)
    if holder is not None:
        typer.echo(
            f"port {chosen} is already in use{holder}. "
            f"Start Loopwright somewhere else, e.g. `lw ui --port {chosen + 1}`, "
            f"or change [ui] port in loopwright.toml.",
            err=True,
        )
        raise typer.Exit(1)
    typer.echo(f"Loopwright UI on {url}  (Ctrl-C to stop; the pipeline worker runs in-process)")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    # 127.0.0.1 only: single local user, no authentication (§21.5)
    try:
        uvicorn.run(create_app(cfg=cfg), host="127.0.0.1", port=chosen, log_level="warning")
    except OSError as exc:  # lost a race for the port between the check and the bind
        typer.echo(f"could not serve on {url}: {exc}", err=True)
        raise typer.Exit(1) from None


# ------------------------------------------------------------------------------------- effects
@effects_app.command("list")
def effects_list(as_json: JSON_OPT = False) -> None:
    """List registered effects (with full param schemas under --json)."""
    from loopwright.effects.doc import effects_json, effects_table

    if as_json:
        _emit(effects_json(), True)
    else:
        typer.echo(effects_table())


@effects_app.command("doc")
def effects_doc(
    check_only: Annotated[
        bool, typer.Option("--check", help="Exit 1 if docs/EFFECTS.md is stale")
    ] = False,
) -> None:
    """Regenerate docs/EFFECTS.md from the registry."""
    from loopwright.effects.doc import render_effects_md
    from loopwright.paths import get_paths

    path = get_paths().docs / "EFFECTS.md"
    md = render_effects_md()
    if check_only:
        if not path.is_file() or path.read_text() != md:
            typer.echo(f"{path} is stale; run: lw effects doc", err=True)
            raise typer.Exit(1)
        typer.echo("docs/EFFECTS.md up to date")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md)
    typer.echo(f"wrote {path}")


@effects_app.command("promote")
def effects_promote(job: str, class_name: str) -> None:
    """Promote a local effect from a job into the library (human action)."""
    _not_implemented("M2")


# -------------------------------------------------------------------------------------- assets
@assets_app.command("search")
def assets_search(text: str, as_json: JSON_OPT = False) -> None:
    """Local asset search (built-in procedural assets + fetched CC0 recordings)."""
    from loopwright.audio.assets import AssetLibrary

    hits = AssetLibrary().search(text)
    if as_json:
        _emit([h.to_dict() for h in hits], True)
        return
    if not hits:
        typer.echo('no assets match; try other words or: lw assets fetch "<query>" --tags a,b')
        return
    for h in hits:
        typer.echo(f"{h.id:<28} {h.duration_s:6.1f}s  {h.status:<8} {','.join(h.tags)}")


@assets_app.command("fetch")
def assets_fetch(query: str, tags: str = "", limit: int = 10, as_json: JSON_OPT = False) -> None:
    """Fetch CC0 sounds from Freesound into the library (they start as pending)."""
    import os

    from loopwright.audio.assets import AssetLibrary
    from loopwright.audio.freesound import FreesoundClient, fetch_into_library
    from loopwright.config import load_config
    from loopwright.errors import LoopwrightError

    cfg = load_config()
    key = os.environ.get(cfg.freesound.api_key_env)
    if not key:
        typer.echo(f"{cfg.freesound.api_key_env} is not set; cannot fetch from Freesound", err=True)
        raise typer.Exit(2)
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    try:
        added = fetch_into_library(AssetLibrary(), FreesoundClient(key), query, tag_list, limit)
    except LoopwrightError as exc:
        typer.echo(f"fetch failed: {exc}", err=True)
        raise typer.Exit(exc.exit_code) from None
    _emit(
        [a.to_dict() for a in added],
        as_json,
        "\n".join(f"{a.id} (pending) {a.duration_s:.1f}s" for a in added) or "nothing fetched",
    )


@assets_app.command("approve")
def assets_approve(asset_id: str) -> None:
    """Approve a pending fetched asset (human action before final render)."""
    from loopwright.audio.assets import AssetLibrary

    lib = AssetLibrary()
    lib.approve(asset_id)
    typer.echo(f"approved {asset_id}")


# ------------------------------------------------------------------------------------ registry
@registry_app.command("similar")
def registry_similar(text: str, as_json: JSON_OPT = False) -> None:
    """Top-10 nearest registry concepts with cosine scores."""
    from loopwright.config import load_config
    from loopwright.registry.dedup import open_registry
    from loopwright.registry.store import thresholds_for

    if not text.strip():
        typer.echo("text must not be empty", err=True)
        raise typer.Exit(2)
    cfg = load_config()
    reg = open_registry(_db(), cfg)
    reject_t, review_t = thresholds_for(reg.embedder.name, cfg)
    near = reg.similar(text, k=10)
    if as_json:
        _emit(
            {
                "embedder": reg.embedder.name,
                "reject": reject_t,
                "review": review_t,
                "neighbours": [nb.to_dict() for nb in near],
            },
            True,
        )
        return
    typer.echo(f"embedder {reg.embedder.name}: reject >= {reject_t:.2f}, review >= {review_t:.2f}")
    if not near:
        typer.echo("registry has no entries")
    for nb in near:
        flag = "REJECT" if nb.score >= reject_t else ("review" if nb.score >= review_t else "")
        typer.echo(f"{nb.score:6.3f} {flag:<6} {nb.slug} [{nb.status}]\n       {nb.dedup_text}")


@registry_app.command("add-external")
def registry_add_external(dedup_text: str) -> None:
    """Record a concept published outside Loopwright."""
    from loopwright.config import load_config
    from loopwright.registry.dedup import open_registry
    from loopwright.registry.store import InvalidDedupText, slug_from_text, validate_dedup_text

    try:
        text = validate_dedup_text(dedup_text)
    except InvalidDedupText as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None
    reg = open_registry(_db(), load_config())
    slug = reg.add(slug_from_text(text, prefix="ext-"), text, status="external")
    typer.echo(f"added {slug} [external]")


# ---------------------------------------------------------------------------------------- spec
@spec_app.command("validate")
def spec_validate(path: Path, as_json: JSON_OPT = False) -> None:
    """Validate a SceneSpec JSON file; prints all errors at once (exit 2 on failure)."""
    from loopwright.schema.spec import validate_spec_file

    spec, errors = validate_spec_file(path)
    if as_json:
        _emit(
            {"valid": spec is not None, "errors": errors, "slug": spec.slug if spec else None}, True
        )
    elif spec is None:
        typer.echo(f"{path}: {len(errors)} error(s)")
        for e in errors:
            typer.echo(f"  - {e}")
    else:
        typer.echo(
            f"{path}: valid (slug={spec.slug}, N={spec.n}, {spec.render.base_w}x{spec.render.base_h})"
        )
    raise typer.Exit(0 if spec is not None else 2)


def main() -> None:
    try:
        app()
    except LoopwrightError as exc:  # pragma: no cover - exercised via subprocess tests later
        typer.echo(f"error: {exc}", err=True)
        sys.exit(exc.exit_code)


if __name__ == "__main__":
    main()
