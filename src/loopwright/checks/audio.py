"""Audio checks (ARCHITECTURE §8.5) producing ``reports/audio_qc.json``.

``A0 build`` imports the job's ``scene/audio.py`` (same loader as ``scene.py``, module name
``audio``), calls ``build_audio(spec, ac)``, calibrates a :class:`MasterChain` on a fresh mix and
then streams ``seconds`` of mastered audio through :class:`loopwright.audio.qc.QcAnalyzer` —
nothing is written to disk and the sample is never held in memory as a whole. When A0 fails the
metrics A1–A10 are reported as failed with ``value="skipped"`` and the build error as the hint.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopwright.audio.base import Mix
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.qc import CHECK_NAMES as QC_NAMES
from loopwright.audio.qc import QcAnalyzer, qc_items
from loopwright.checks.report import current_git_sha, job_id_of, write_report
from loopwright.config import Config
from loopwright.engine.scene_loader import import_scene_module
from loopwright.schema.reports import CheckItem, CheckReport
from loopwright.schema.spec import SceneSpec

CHECK_NAMES: dict[str, str] = {"A0": "build", **QC_NAMES}
AUDIO_CHECK_IDS: list[str] = list(CHECK_NAMES)

DEFAULT_SECONDS = 600.0
CALIBRATE_SECONDS = 60.0


@dataclass
class _Built:
    spec: SceneSpec
    ac: AudioCtx
    mix: Mix
    master: Any
    gain_db: float
    build_s: float
    calibrate_s: float


def _load_library() -> Any:
    from loopwright.audio.assets import AssetLibrary

    return AssetLibrary()


def build_job_audio(
    job_dir: Path, cfg: Config, *, seconds: float, calibrate_seconds: float = CALIBRATE_SECONDS
) -> _Built:
    """Import ``scene/audio.py``, build the mix and a calibrated master chain (raises on error)."""
    from loopwright.audio.master import MasterChain, calibrate_gain

    t0 = time.perf_counter()
    spec = SceneSpec.load(job_dir / "spec.json")
    mod = import_scene_module(job_dir / "scene", "audio")
    build: Callable[[SceneSpec, AudioCtx], Mix] | None = getattr(mod, "build_audio", None)
    if build is None:
        raise AttributeError("audio.py must define build_audio(spec, ac)")
    ac = AudioCtx(
        sr=cfg.audio.sr,
        duration_s=float(seconds),
        seed=spec.seed,
        purpose=spec.purpose,
        assets=_load_library(),
    )

    def factory() -> Mix:
        m = build(spec, ac)
        if not isinstance(m, Mix):
            raise TypeError(f"build_audio must return Mix, got {type(m).__name__}")
        return m

    mix = factory()
    build_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    gain = float(
        calibrate_gain(
            factory,
            ac,
            seconds=min(float(calibrate_seconds), float(seconds)),
            block_s=cfg.audio.block_s,
        )
    )
    master = MasterChain.from_mix(mix, cfg.audio.sr, gain_db=gain)
    return _Built(spec, ac, mix, master, gain, build_s, time.perf_counter() - t1)


def used_assets_of(mix: Mix, library: Any) -> list[Any]:
    """Union of ``used_assets()`` over every track pool and the library (duck-typed, by id)."""
    seen: dict[str, Any] = {}
    sources: list[Any] = [getattr(t, "pool", None) for t in mix.tracks]
    sources.append(library)
    for src in sources:
        fn = getattr(src, "used_assets", None)
        if not callable(fn):
            continue
        for a in fn():
            aid = a.get("id") if isinstance(a, dict) else getattr(a, "id", None)
            seen.setdefault(str(aid), a)
    return list(seen.values())


def _skipped(cid: str, hint: str) -> CheckItem:
    return CheckItem(
        id=cid,
        name=CHECK_NAMES[cid],
        passed=False,
        value="skipped",
        details={"prerequisite": "A0"},
        fix_hint=f"prerequisite A0 (build) failed; fix it first: {hint}",
    )


def run_audio_checks(
    job_dir: Path,
    cfg: Config,
    *,
    seconds: float = DEFAULT_SECONDS,
    write: bool = True,
    final: bool = False,
) -> CheckReport:
    """Build, master and analyze ``seconds`` of the job's soundscape → ``CheckReport(kind="audio")``."""
    job_dir = Path(job_dir).resolve()
    items: list[CheckItem] = []
    t0 = time.perf_counter()
    try:
        built = build_job_audio(job_dir, cfg, seconds=seconds)
    except Exception as exc:
        tb = "".join(traceback.format_exception(exc)[-6:])
        hint = f"{type(exc).__name__}: {exc}"
        items.append(
            CheckItem(
                id="A0",
                name=CHECK_NAMES["A0"],
                passed=False,
                value="error",
                threshold=1,
                details={"error": hint, "traceback": tb},
                fix_hint=f"build_audio()/setup() raised {hint}",
                duration_s=round(time.perf_counter() - t0, 4),
            )
        )
        items.extend(_skipped(cid, hint) for cid in QC_NAMES)
        report = CheckReport.build(
            "audio", items, job_id=job_id_of(job_dir), git_sha=current_git_sha()
        )
        if write:
            write_report(job_dir, report)
        return report

    mix, ac = built.mix, built.ac
    t1 = time.perf_counter()
    mix.setup(ac)
    analyzer = QcAnalyzer(ac.sr, 2)
    n_block = max(round(cfg.audio.block_s * ac.sr), 1)
    total = round(float(seconds) * ac.sr)
    done = 0
    while done < total:
        n = min(n_block, total - done)
        analyzer.feed(built.master.process(mix.render(n)))
        done += n
    render_s = time.perf_counter() - t1
    t2 = time.perf_counter()
    stats = analyzer.finish()
    analyze_s = time.perf_counter() - t2
    items.append(
        CheckItem(
            id="A0",
            name=CHECK_NAMES["A0"],
            passed=True,
            value=len(mix.tracks),
            threshold=1,
            details={
                "tracks": mix.describe(),
                "gain_db": round(built.gain_db, 3),
                "seconds": float(seconds),
                "build_s": round(built.build_s, 3),
                "calibrate_s": round(built.calibrate_s, 3),
                "render_s": round(render_s, 3),
                "analyze_s": round(analyze_s, 3),
                "realtime_factor": round(float(seconds) / render_s, 1) if render_s > 0 else None,
            },
            duration_s=round(time.perf_counter() - t0, 4),
        )
    )
    items.extend(
        qc_items(
            stats,
            declared_events=mix.describe(),
            used_assets=used_assets_of(mix, ac.assets),
            purpose=ac.purpose,
            target_lufs=mix.target_lufs,
            final=final,
        )
    )
    report = CheckReport.build("audio", items, job_id=job_id_of(job_dir), git_sha=current_git_sha())
    if write:
        write_report(job_dir, report)
    return report


__all__ = [
    "AUDIO_CHECK_IDS",
    "CHECK_NAMES",
    "build_job_audio",
    "run_audio_checks",
    "used_assets_of",
]
