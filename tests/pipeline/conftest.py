"""Pipeline test fixtures: an isolated root that looks like the repository to the runtime roles,
the fake `claude` CLI, and light stand-ins for the render-heavy steps.

``fast_heavy`` replaces only the expensive numerics (frame rendering, audio synthesis). The
stand-ins keep real state: V1/V2/V14 really run (so a forbidden import really fails CHECK), report
and preview files are really written, and the audio QC verdict is driven by a marker the "scene"
contains — never by call counts.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from tests.fakes.claude_fixture import FakeClaude, install_fake_claude

from loopwright.checks.report import write_report
from loopwright.config import Config
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.db import Database
from loopwright.pipeline.jobs import create_job
from loopwright.schema.reports import CheckItem, CheckReport

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_1PX = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
    "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
)
BAD_AUDIO_MARKER = "# FAKE_BAD_AUDIO"
FORCE_BAD_AUDIO = "reports/.force_bad_audio"  # a soundscape no revision can fix


@pytest.fixture
def pipeline_root(lw_root: Path) -> Path:
    """tmp LW_ROOT with prompts/, docs/, examples/, assets/sprites linked from the checkout."""
    for name in ("prompts", "docs", "examples"):
        (lw_root / name).symlink_to(REPO_ROOT / name, target_is_directory=True)
    (lw_root / "assets").mkdir()
    (lw_root / "assets" / "sprites").symlink_to(
        REPO_ROOT / "assets" / "sprites", target_is_directory=True
    )
    (lw_root / "assets" / "audio").mkdir()
    (lw_root / "jobs").mkdir()
    (lw_root / "jobs" / "CLAUDE.md").write_text((REPO_ROOT / "jobs" / "CLAUDE.md").read_text())
    (lw_root / "src" / "loopwright").mkdir(parents=True)
    (lw_root / "src" / "loopwright" / "keep.py").write_text("# pre-existing engine file\n")
    return lw_root


@pytest.fixture
def fake_claude(pipeline_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeClaude:
    state = install_fake_claude(tmp_path, monkeypatch)
    return FakeClaude(state, monkeypatch)


@dataclass
class Pipe:
    root: Path
    db: Database
    cfg: Config
    claude: FakeClaude

    def new_job(self, prompt: str = "night shift in an orbital observatory", **kw: Any) -> str:
        return create_job(self.db, prompt, **kw).id

    def ctx(self, job_id: str, cancel: threading.Event | None = None) -> RunContext:
        return RunContext(
            job_id=job_id, db=self.db, cfg=self.cfg, cancel=cancel or threading.Event()
        )

    def job_dir(self, job_id: str) -> Path:
        return self.root / "jobs" / job_id

    def states(self, job_id: str) -> list[str]:
        return [e.to_state or "" for e in self.db.events(job_id, kinds={"state"})]

    def roles_called(self) -> list[str]:
        return [c["role"] for c in self.claude.calls()]


@pytest.fixture
def pipe(pipeline_root: Path, db: Database, fake_claude: FakeClaude) -> Pipe:
    cfg = Config()
    cfg.llm.timeout_s = 120
    cfg.render.workers = 2
    return Pipe(pipeline_root, db, cfg, fake_claude)


# ------------------------------------------------------------------------- light heavy-steps
def _fast_visual(job_dir: Path, cfg: Config, *, ids: Any = None, write: bool = True) -> CheckReport:
    from loopwright.checks.visual import run_visual_checks

    return run_visual_checks(job_dir, cfg, ids={"V1", "V2", "V14"}, write=write)


def _fast_previews(
    job_dir: Path,
    *,
    workers: int | None = None,
    with_video: bool = True,
    audio_path: Path | None = None,
    cancel: threading.Event | None = None,
    progress: Any = None,
) -> dict[str, Path]:
    out_dir = Path(job_dir) / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["contact", "motion", "seam", *[f"key_{k}" for k in range(8)]]
    out: dict[str, Path] = {}
    for i, name in enumerate(names, 1):
        out[name] = out_dir / f"{name}.png"
        out[name].write_bytes(PNG_1PX)
        if progress is not None:
            progress("render", i, len(names))
    if with_video:
        assert audio_path is None or Path(audio_path).is_file()
        out["preview"] = out_dir / "preview.mp4"
        out["preview"].write_bytes(b"fake mp4")
    return out


def _fast_audio_checks(
    job_dir: Path, cfg: Config, *, seconds: float = 600.0, write: bool = True, final: bool = False
) -> CheckReport:
    src = (Path(job_dir) / "scene" / "audio.py").read_text()
    ok = BAD_AUDIO_MARKER not in src and not (Path(job_dir) / FORCE_BAD_AUDIO).exists()
    item = CheckItem(
        id="A1",
        name="loudness",
        passed=ok,
        value=-17.0 if ok else -9.0,
        threshold="-17±1 LU",
        details={"seconds": seconds},
        fix_hint=None if ok else "lower the bed gain",
    )
    rep = CheckReport.build("audio", [item], job_id=Path(job_dir).name)
    if write:
        write_report(Path(job_dir), rep)
    return rep


def _fast_render_audio(
    job_dir: Path, cfg: Config, duration_s: float, out_path: Path | None = None, **kw: Any
) -> dict[str, Any]:
    out = out_path or (Path(job_dir) / "render" / "audio.flac")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"fLaC fake")
    return {"path": str(out), "duration_s": duration_s}


def _fast_render_audio_final(
    job_dir: Path, cfg: Config, duration_s: float, out_path: Path | None = None, **kw: Any
) -> dict[str, Any]:
    """Stand-in for the RENDERING stage's audio: also writes the full-file QC report it checks."""
    out = _fast_render_audio(job_dir, cfg, duration_s, out_path, **kw)
    if kw.get("qc", True):
        _fast_audio_checks(job_dir, cfg, seconds=duration_s, final=kw.get("final", True))
    return out


def _fast_loop_clip(src: Any, out_path: Path, **kw: Any) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"fake loop mp4")
    progress = kw.get("progress")
    if progress is not None:
        n = src.spec().n
        progress(n, n)
    return out_path


def _fast_concat_mux(
    loop_mp4: Path, audio_path: Path | None, duration_s: float, out_path: Path, **kw: Any
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"fake final mp4" * 1000)
    progress = kw.get("progress")
    if progress is not None:
        progress(1.0)
    return out_path


def _fast_render_qc(
    final_mp4: Path, duration_s: float, *, job_id: str | None = None
) -> CheckReport:
    """R1–R7 cannot be measured on a stand-in file; report them as passed but flagged."""
    from loopwright.pipeline.stages.render import CHECK_NAMES

    items = [
        CheckItem(id=cid, name=name, passed=True, warning=True, value="stand-in", threshold="-")
        for cid, name in CHECK_NAMES.items()
    ]
    return CheckReport.build("visual", items, job_id=job_id)


def _fast_thumbnail(job_dir: Path, spec: Any = None, out: Path | None = None, **kw: Any) -> Path:
    path = Path(out) if out is not None else Path(job_dir) / "render" / "thumbnail.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xe0 fake jpeg")
    return path


@pytest.fixture
def fast_heavy(monkeypatch: pytest.MonkeyPatch) -> None:
    from loopwright.pipeline.stages import audio, check, package, render

    monkeypatch.setattr(check, "run_visual_checks", _fast_visual)
    monkeypatch.setattr(check, "make_previews", _fast_previews)
    monkeypatch.setattr(audio, "run_audio_checks", _fast_audio_checks)
    monkeypatch.setattr(audio, "render_job_audio", _fast_render_audio)
    monkeypatch.setattr(audio, "make_previews", _fast_previews)
    # M6: without these a fast-tier test that reaches RENDERING would really encode a 4K loop
    # and really render hours of audio. The metadata lint stays real — it is cheap and it is the
    # contract the fake metadata_writer has to satisfy.
    monkeypatch.setattr(render, "encode_loop_clip", _fast_loop_clip)
    monkeypatch.setattr(render, "render_job_audio", _fast_render_audio_final)
    monkeypatch.setattr(render, "concat_mux", _fast_concat_mux)
    monkeypatch.setattr(render, "render_qc", _fast_render_qc)
    monkeypatch.setattr(package, "make_thumbnail", _fast_thumbnail)
