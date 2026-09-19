"""Full-length audio render for a job (ARCHITECTURE §8.4): calibrate on the first 15 minutes,
render the whole duration streaming to FLAC through the master chain, verify the file with ffmpeg
``ebur128`` and re-render once with a correction gain if it is more than 1 LU off target, then run
the §8.5 QC on the full file.
"""

from __future__ import annotations

import resource
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loopwright.audio.master import MasterChain, verify_file_loudness
from loopwright.audio.qc import audio_qc_metrics
from loopwright.audio.render import render_audio
from loopwright.checks.audio import build_job_audio, used_assets_of
from loopwright.checks.report import write_report
from loopwright.config import Config
from loopwright.schema.reports import CheckReport

CALIBRATE_SECONDS = 900.0
Progress = Callable[[str, int, int], None]


def render_job_audio(
    job_dir: Path,
    cfg: Config,
    duration_s: float,
    out_path: Path | None = None,
    *,
    progress: Progress | None = None,
    cancel: threading.Event | None = None,
    qc: bool = True,
    final: bool = True,
) -> dict[str, Any]:
    """Render ``duration_s`` of the job's soundscape to ``render/audio.flac``; returns a summary."""
    job_dir = Path(job_dir)
    out = out_path or (job_dir / "render" / "audio.flac")
    out.parent.mkdir(parents=True, exist_ok=True)
    calib = min(CALIBRATE_SECONDS, float(duration_s))
    t0 = time.perf_counter()
    correction = 0.0
    attempts: list[dict[str, Any]] = []
    info = None
    verify: dict[str, Any] = {}
    built = None
    for attempt in range(2):
        built = build_job_audio(job_dir, cfg, seconds=duration_s, calibrate_seconds=calib)
        master = MasterChain.from_mix(built.mix, built.ac.sr, gain_db=built.gain_db + correction)

        def _progress(i: int, n: int) -> None:
            if progress is not None:
                progress("audio", i, n)

        info = render_audio(
            built.mix,
            built.ac,
            out,
            block_s=cfg.audio.block_s,
            master=master,
            progress=_progress,
            cancel=cancel,
        )
        verify = dict(verify_file_loudness(out))
        off = float(built.mix.target_lufs) - float(verify["integrated_lufs"])
        attempts.append({"gain_db": built.gain_db + correction, "measured": verify, "off_lu": off})
        if abs(off) <= 1.0 or attempt == 1:
            break
        correction += off  # §8.4 step 3: apply correction gain and re-render once
    assert built is not None and info is not None
    summary: dict[str, Any] = {
        "path": str(out),
        "duration_s": float(duration_s),
        "target_lufs": float(built.mix.target_lufs),
        "gain_db": built.gain_db + correction,
        "attempts": attempts,
        "render": info.as_dict(),
        "realtime_factor": info.realtime_factor,
        "verify": verify,
        "wall_s": time.perf_counter() - t0,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    if qc:
        if progress is not None:
            progress("audio_qc", 0, 1)
        items = audio_qc_metrics(
            out,
            built.ac.sr,
            declared_events=built.mix.describe(),
            used_assets=used_assets_of(built.mix, built.ac.assets),
            purpose=built.spec.purpose,
            target_lufs=float(built.mix.target_lufs),
            final=final,
        )
        report = CheckReport.build("audio", items, job_id=job_dir.name)
        write_report(job_dir, report)
        summary["qc"] = {"passed": report.passed, "summary": report.summary}
        if progress is not None:
            progress("audio_qc", 1, 1)
    return summary
