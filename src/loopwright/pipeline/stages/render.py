"""RENDERING stage (ARCHITECTURE §7.8, §8.4, §11.1, §14): the final deliverable.

Four steps, each cancellable and each reporting progress (``render_progress`` with
``phase ∈ {frames, audio, mux}``, §21.3):

1. ``render/loop.mp4`` — every frame of the loop, nearest-upscaled to 3840×2160 by ffmpeg;
2. ``render/audio.flac`` — the full duration, rendered once (never looped, I6), mastered and
   verified, then the §8.5 QC on the **whole file** (``final=True``, so a pending CC0 asset now
   fails instead of warning);
3. ``render/final.mp4`` — the loop repeated with the concat demuxer (stream copy) + AAC audio;
4. ``reports/render_qc.json`` — R1…R7 from one ``ffprobe`` plus the container header.

Steps 1 and 2 are expensive and deterministic, so each records a sidecar
(``render/loop.json`` / ``render/audio.json``) with the digest of the inputs it was made from; a
resumed stage skips work whose sidecar still matches. Step 3 always re-runs (it is cheap and the
requested duration may have changed). Everything is written through ``*.part`` temporaries, which
:func:`cleanup` removes together with ``render/final.mp4`` when the stage is cancelled.

The stage ends by packaging (thumbnail + metadata lint, ``stages.package``) and returns PACKAGED.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from loopwright.checks.report import load_report
from loopwright.engine.export import concat_mux, encode_loop_clip, ffprobe_info
from loopwright.engine.source import SceneSource
from loopwright.pipeline.audio_render import render_job_audio
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.jobs import read_json, write_json_atomic
from loopwright.pipeline.stages.common import (
    Outcome,
    StageError,
    load_spec,
    rel,
    scene_code_digest,
)
from loopwright.pipeline.states import JobState
from loopwright.schema.reports import CheckItem, CheckReport
from loopwright.schema.spec import SceneSpec

NAME = JobState.RENDERING

ALLOWED_HOURS = (1, 3, 8, 10)
#: bytes of the container header read for the faststart check (R7)
HEADER_BYTES = 64 * 1024
DURATION_TOLERANCE_S = 1.0
MIN_BYTES_PER_HOUR = 1_000_000
MIN_AUDIO_BITRATE = 192_000

CHECK_NAMES: dict[str, str] = {
    "R1": "resolution",
    "R2": "video codec",
    "R3": "color tags",
    "R4": "duration",
    "R5": "audio stream",
    "R6": "file size",
    "R7": "faststart",
}


# ----------------------------------------------------------------------------- parameters
def render_hours(ctx: RunContext, spec: SceneSpec) -> int:
    """``flags.render_hours`` (1/3/8/10, D-003) or ``spec.duration_hours``."""
    raw = ctx.job().flags.get("render_hours")
    try:
        hours = int(raw) if raw is not None else int(spec.duration_hours)
    except (TypeError, ValueError):
        return int(spec.duration_hours)
    return hours if hours in ALLOWED_HOURS else int(spec.duration_hours)


def render_seconds(ctx: RunContext, spec: SceneSpec) -> float:
    """Duration to render. ``flags.render_seconds`` / ``LW_RENDER_SECONDS`` exist so tests (and a
    human debugging a scene) can render a minute instead of eight hours; the normal path is
    ``hours × 3600``."""
    raw = ctx.job().flags.get("render_seconds") or os.environ.get("LW_RENDER_SECONDS")
    if raw:
        try:
            return max(1.0, float(raw))
        except (TypeError, ValueError):
            pass
    return float(render_hours(ctx, spec)) * 3600.0


def encode_settings(ctx: RunContext) -> tuple[str, int]:
    """x264 preset/CRF for the loop clip (§7.8 defaults; overridable for tests and experiments)."""
    flags = ctx.job().flags
    preset = str(flags.get("render_preset") or os.environ.get("LW_RENDER_PRESET") or "slow")
    raw_crf = flags.get("render_crf") or os.environ.get("LW_RENDER_CRF") or 16
    try:
        crf = int(raw_crf)
    except (TypeError, ValueError):
        crf = 16
    return preset, crf


# --------------------------------------------------------------------------------- progress
class _Phase:
    """Progress reporter for one render phase: a ``progress`` event plus ``render_progress``."""

    def __init__(self, ctx: RunContext, phase: str, min_interval_s: float = 0.5) -> None:
        self.ctx = ctx
        self.phase = phase
        self.min_interval_s = min_interval_s
        self.t0 = time.monotonic()
        self._last = 0.0

    def __call__(self, current: int, total: int) -> None:
        now = time.monotonic()
        if current < total and now - self._last < self.min_interval_s:
            return
        self._last = now
        elapsed = now - self.t0
        eta = (elapsed / current) * (total - current) if current > 0 and total > current else 0.0
        self.ctx.progress(NAME, int(current), int(total), label=self.phase, eta_s=round(eta, 1))
        self.ctx.emit(
            "render_progress",
            phase=self.phase,
            current=int(current),
            total=int(total),
            eta_s=round(eta, 1),
        )


# --------------------------------------------------------------------------------- sidecars
def _sidecar_ok(path: Path, expect: dict[str, Any], product: Path) -> bool:
    if not product.is_file() or product.stat().st_size == 0 or not path.is_file():
        return False
    try:
        got = read_json(path)
    except (OSError, ValueError):
        return False
    return isinstance(got, dict) and all(got.get(k) == v for k, v in expect.items())


def _spec_digest(job_dir: Path) -> str:
    import hashlib

    raw = (job_dir / "spec.json").read_bytes()
    return hashlib.sha1(raw, usedforsecurity=False).hexdigest()


# ------------------------------------------------------------------------------ the stage
def run(ctx: RunContext) -> Outcome:
    # imported here, not at module level: package.py resolves render_hours from this module
    from loopwright.pipeline.stages import package

    spec = load_spec(ctx)
    hours = render_hours(ctx, spec)
    duration_s = render_seconds(ctx, spec)
    job_dir = ctx.job_dir
    render_dir = job_dir / "render"
    render_dir.mkdir(parents=True, exist_ok=True)
    scene_digest = scene_code_digest(job_dir)
    spec_digest = _spec_digest(job_dir)
    t0 = time.perf_counter()

    loop_mp4 = _render_loop(ctx, spec, render_dir, scene_digest, spec_digest)
    ctx.check_cancel()

    audio_flac = _render_audio(ctx, render_dir, duration_s, scene_digest, spec_digest)
    ctx.check_cancel()

    final_mp4 = render_dir / "final.mp4"
    phase = _Phase(ctx, "mux")
    phase(0, 100)
    concat_mux(
        loop_mp4,
        audio_flac,
        duration_s,
        final_mp4,
        cancel=ctx.cancel,
        progress=lambda frac: phase(int(frac * 100), 100),
    )
    phase(100, 100)
    ctx.artifact(rel(ctx, final_mp4))
    ctx.check_cancel()

    report = render_qc(final_mp4, duration_s, job_id=ctx.job_id)
    qc_path = job_dir / "reports" / "render_qc.json"
    write_json_atomic(qc_path, report.model_dump(mode="json"))
    ctx.artifact(rel(ctx, qc_path))
    if not report.passed:
        failed = [c for c in report.checks if not c.passed]
        detail = "; ".join(f"{c.id} {c.name}: {c.value} (want {c.threshold})" for c in failed)
        raise StageError(f"final render failed its QC — {detail}")

    wall_s = time.perf_counter() - t0
    ctx.progress(NAME, 1, 1, label="done")
    outcome = package.run(ctx)
    outcome.detail = {
        "hours": hours,
        "duration_s": duration_s,
        "render_qc": report.summary,
        "size_mb": round(final_mp4.stat().st_size / 1e6, 1),
        "wall_s": round(wall_s, 1),
        **outcome.detail,
    }
    return outcome


def _render_loop(
    ctx: RunContext, spec: SceneSpec, render_dir: Path, scene_digest: str, spec_digest: str
) -> Path:
    out = render_dir / "loop.mp4"
    sidecar = render_dir / "loop.json"
    preset, crf = encode_settings(ctx)
    expect = {
        "scene_digest": scene_digest,
        "spec_digest": spec_digest,
        "preset": preset,
        "crf": crf,
    }
    if _sidecar_ok(sidecar, expect, out):
        ctx.progress(NAME, spec.n, spec.n, label="frames (cached)")
        _Phase(ctx, "frames")(spec.n, spec.n)  # the UI still sees the phase complete
        return out
    phase = _Phase(ctx, "frames")
    phase(0, spec.n)
    t0 = time.perf_counter()
    encode_loop_clip(
        SceneSource.job(ctx.job_dir, ctx.paths.assets_sprites),
        out,
        workers=ctx.cfg.render.workers,
        cancel=ctx.cancel,
        progress=phase,
        preset=preset,
        crf=crf,
    )
    phase(spec.n, spec.n)
    write_json_atomic(sidecar, {**expect, "frames": spec.n, "wall_s": time.perf_counter() - t0})
    ctx.artifact(rel(ctx, out))
    return out


def _render_audio(
    ctx: RunContext, render_dir: Path, duration_s: float, scene_digest: str, spec_digest: str
) -> Path:
    out = render_dir / "audio.flac"
    sidecar = render_dir / "audio.json"
    expect = {
        "scene_digest": scene_digest,
        "spec_digest": spec_digest,
        "duration_s": duration_s,
    }
    if _sidecar_ok(sidecar, expect, out):
        ctx.progress(NAME, 1, 1, label="audio (cached)")
        _Phase(ctx, "audio")(1, 1)  # the UI still sees the phase complete
        _assert_audio_qc(ctx)
        return out
    phase = _Phase(ctx, "audio")
    # render_audio writes to the file as it streams, so render to a temp name and rename: a
    # cancelled render must never leave a truncated audio.flac behind.
    tmp = render_dir / "audio.part.flac"
    tmp.unlink(missing_ok=True)

    def progress(label: str, done: int, total: int) -> None:
        if label == "audio":
            phase(done, total)

    try:
        summary = render_job_audio(
            ctx.job_dir,
            ctx.cfg,
            duration_s,
            tmp,
            progress=progress,
            cancel=ctx.cancel,
            qc=True,
            final=True,
        )
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    ctx.artifact(rel(ctx, ctx.job_dir / "reports" / "audio_qc.json"))
    _assert_audio_qc(ctx)
    summary["path"] = str(out)
    write_json_atomic(sidecar, {**expect, "summary": summary})
    ctx.artifact(rel(ctx, out))
    return out


def _assert_audio_qc(ctx: RunContext) -> None:
    """The §8.5 verdict on the full file. A10 now counts pending assets as failures (D-026)."""
    path = ctx.job_dir / "reports" / "audio_qc.json"
    if not path.is_file():
        raise StageError("the final audio render wrote no reports/audio_qc.json")
    report = load_report(path)
    if report.passed:
        return
    failed = {c.id: c for c in report.checks if not c.passed}
    a10 = failed.get("A10")
    pending = list((a10.details.get("pending") or []) if a10 is not None else [])
    if pending:
        ids = ", ".join(str(p) for p in pending)
        approve = " ".join(f"lw assets approve {p};" for p in pending[:3]).rstrip(";")
        raise StageError(
            f"final render blocked: {len(pending)} CC0 asset(s) still await human approval "
            f"({ids}). Approve them and run `lw render` again: {approve}"
        )
    detail = "; ".join(f"{c.id} {c.name}={c.value} (want {c.threshold})" for c in failed.values())
    raise StageError(f"full-file audio QC failed — {detail}")


# -------------------------------------------------------------------------------- render QC
def _item(
    cid: str,
    passed: bool,
    *,
    value: Any = None,
    threshold: Any = None,
    details: dict[str, Any] | None = None,
    fix_hint: str | None = None,
) -> CheckItem:
    return CheckItem(
        id=cid,
        name=CHECK_NAMES[cid],
        passed=passed,
        value=value,
        threshold=threshold,
        details=details or {},
        fix_hint=None if passed else fix_hint,
    )


def faststart(path: Path, header_bytes: int = HEADER_BYTES) -> tuple[bool, int, int]:
    """``(moov_before_mdat, moov_offset, mdat_offset)`` from the first ``header_bytes``.

    Cheap stand-in for ``ffprobe -v trace``: a faststart MP4 carries ``moov`` in the first atoms,
    long before ``mdat``. ``-1`` means "not found in the header window".
    """
    with Path(path).open("rb") as fh:
        head = fh.read(header_bytes)
    moov = head.find(b"moov")
    mdat = head.find(b"mdat")
    ok = moov >= 0 and (mdat < 0 or moov < mdat)
    return ok, moov, mdat


def render_qc(final_mp4: Path, duration_s: float, *, job_id: str | None = None) -> CheckReport:
    """R1–R7 on the finished file: one ``ffprobe`` call plus the container header."""
    final_mp4 = Path(final_mp4)
    info = ffprobe_info(final_mp4)
    size = final_mp4.stat().st_size
    hours = max(duration_s / 3600.0, 1e-9)
    w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    got_duration = float(info.get("duration") or 0.0)
    delta = got_duration - float(duration_s)
    colors = (info.get("color_space"), info.get("color_primaries"), info.get("color_transfer"))
    bitrate = int(info.get("bit_rate") or 0)
    min_size = int(MIN_BYTES_PER_HOUR * hours)

    items = [
        _item(
            "R1",
            (w, h) == (3840, 2160),
            value=f"{w}x{h}",
            threshold="3840x2160",
            fix_hint="the loop clip must be upscaled to 4K (base × scale = 3840×2160)",
        ),
        _item(
            "R2",
            info.get("codec_name") == "h264" and info.get("pix_fmt") == "yuv420p",
            value=f"{info.get('codec_name')}/{info.get('pix_fmt')}",
            threshold="h264/yuv420p",
            fix_hint="re-encode the loop clip with libx264 and format=yuv420p (§7.8)",
        ),
        _item(
            "R3",
            colors == ("bt709", "bt709", "bt709"),
            value="/".join(str(c) for c in colors),
            threshold="bt709/bt709/bt709",
            fix_hint="tag the clip bt709 (-colorspace/-color_primaries/-color_trc) or YouTube "
            "will shift the colors",
        ),
        _item(
            "R4",
            abs(delta) <= DURATION_TOLERANCE_S,
            value=round(got_duration, 2),
            threshold=f"{duration_s:.0f}±{DURATION_TOLERANCE_S:g} s",
            details={"requested_s": duration_s, "delta_s": round(delta, 2)},
            fix_hint="the concat mux must cut at the requested duration (-t)",
        ),
        _item(
            "R5",
            info.get("audio_codec") == "aac"
            and int(info.get("sample_rate") or 0) == 48000
            and int(info.get("channels") or 0) == 2
            and bitrate >= MIN_AUDIO_BITRATE,
            value=f"{info.get('audio_codec')} {info.get('sample_rate')}Hz "
            f"{info.get('channels')}ch {bitrate // 1000}kbps",
            threshold=f"aac 48000Hz 2ch ≥{MIN_AUDIO_BITRATE // 1000}kbps",
            fix_hint="mux the audio as AAC 48 kHz stereo at 256 kbps (§7.8)",
        ),
        _item(
            "R6",
            size > min_size,
            value=size,
            threshold=f">{min_size} bytes",
            details={"mb": round(size / 1e6, 2), "hours": round(hours, 3)},
            fix_hint="the file is implausibly small — the encode probably produced almost no data",
        ),
    ]
    ok, moov, mdat = faststart(final_mp4)
    items.append(
        _item(
            "R7",
            ok,
            value=f"moov@{moov} mdat@{mdat}",
            threshold="moov before mdat",
            details={"header_bytes": HEADER_BYTES},
            fix_hint="add -movflags +faststart so the index is at the front of the file",
        )
    )
    return CheckReport.build("visual", items, job_id=job_id)


# --------------------------------------------------------------------------------- cleanup
def cleanup(ctx: RunContext) -> None:
    """After a cancel: drop the final mux and every partial file, keep loop.mp4/audio.flac.

    The two expensive products are validated by their sidecars (written only after a complete
    render), so keeping them makes a resume cheap without risking a truncated input.
    """
    render_dir = ctx.job_dir / "render"
    if not render_dir.is_dir():
        return
    (render_dir / "final.mp4").unlink(missing_ok=True)
    for pattern in ("*.part", "*.part.*", "*.concat.txt"):
        for f in render_dir.glob(pattern):
            f.unlink(missing_ok=True)


# ------------------------------------------------------------------------------ transitions
def _resumes_into(job: Any, stage: JobState) -> bool:
    """True when the runner would re-enter ``stage`` for this CANCELLED/FAILED/WAITING_QUOTA job."""
    from loopwright.pipeline.runner import resume_stage

    return resume_stage(job) is stage


def start_render(db: Any, job_id: str, hours: int | None = None) -> Any:
    """Move a PACKAGED job back to RENDERING (a re-render), optionally with new ``hours``.

    Shared by ``lw render`` and the UI so both produce the same events. Jobs that are already in
    RENDERING (or resumable into it) are left to the runner.
    """
    from loopwright.errors import ValidationFailure

    job = db.get_job(job_id) or db.find_job(job_id)
    if job is None:
        raise ValidationFailure(f"unknown job: {job_id}")
    if hours is not None:
        if int(hours) not in ALLOWED_HOURS:
            raise ValidationFailure(f"--hours must be one of {ALLOWED_HOURS}, got {hours}")
        db.set_flags(job.id, render_hours=int(hours))
    if job.state is JobState.RENDERING or _resumes_into(job, JobState.RENDERING):
        return db.get_job(job.id)  # the runner re-enters the stage itself
    if job.state is not JobState.PACKAGED:
        raise ValidationFailure(
            f"job {job.id} is {job.state}; `lw render` needs RENDERING or PACKAGED"
            + (
                " — approve it first: lw approve " + job.id
                if job.state is JobState.AWAITING_APPROVAL
                else ""
            )
        )
    return db.transition(job.id, JobState.RENDERING, {"by": "human", "reason": "re-render"})


__all__ = [
    "ALLOWED_HOURS",
    "CHECK_NAMES",
    "NAME",
    "cleanup",
    "faststart",
    "render_hours",
    "render_qc",
    "render_seconds",
    "run",
    "start_render",
]
