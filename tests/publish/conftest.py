"""Fixtures for the M6 stage tests: a real job workspace in a real SQLite pipeline.

Nothing here fakes the engine — the RENDERING tests run ffmpeg for real. The workspace is built
the way the pipeline builds one (``create_job`` + files under ``jobs/<id>/``), so the stages see
exactly what they see in production.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from tests.helpers import spec_dict

from loopwright.config import Config
from loopwright.pipeline.context import RunContext
from loopwright.pipeline.db import Database
from loopwright.pipeline.jobs import create_job
from loopwright.pipeline.states import JobState

REPO_ROOT = Path(__file__).resolve().parents[2]

SCENE_SRC = """
from loopwright.engine import Stack
from loopwright.effects import get_effect as E


def build(spec, sc):
    return [
        E("sky_gradient")(name="space", stack=Stack.EXTERIOR_FAR, ramp="void", stops=[0.0, 1.0]),
        E("starfield")(name="stars", stack=Stack.EXTERIOR_FAR, density=0.003, twinkle_cycles=3,
                       ramp="star", bright_fraction=0.10),
        E("aperture_frame")(name="viewport", stack=Stack.INTERIOR, thickness=10, ramp="hull",
                            rivets=True),
    ]
"""

AUDIO_SRC = """
import numpy as np
from scipy import signal
from loopwright.audio import Mix, Track


class NoiseTrack(Track):
    \"\"\"Stereo one-pole low-passed noise straight from ac.rng (no library components).\"\"\"

    def __init__(self, name, gain=1.0):
        super().__init__(name)
        self.gain = gain

    def setup(self, ac):
        self.rng = ac.rng(self.name)
        a = 0.995
        self.b, self.a = [1.0 - a], [1.0, -a]
        self.zi = np.zeros((1, 2))

    def render(self, n):
        # a shared mono core plus a quiet decorrelated side: mono-compatible like a real bed
        # (A7 wants a stereo correlation of at least 0.1)
        white = self.rng.standard_normal((n, 1)) + 0.3 * self.rng.standard_normal((n, 2))
        out, self.zi = signal.lfilter(self.b, self.a, white, axis=0, zi=self.zi)
        return (out * self.gain).astype(np.float32)


def build_audio(spec, ac):
    return Mix(target_lufs=spec.audio.target_lufs, tracks=[NoiseTrack("bed")])
"""

TITLE = "Test Observatory — 3 Hours of Deep Focus Ambience"


def publish_plan(cfg: Config, title: str = TITLE) -> dict[str, Any]:
    return {
        "title": title,
        "description": "A quiet test scene.\n\n" + cfg.publish.production_note,
        "tags": ["pixel art", "ambience", "focus"],
        "thumbnail_phase": 0.0,
    }


@dataclass
class JobFixture:
    """A job row + workspace, plus the helpers the stage tests need."""

    id: str
    dir: Path
    db: Database
    cfg: Config
    root: Path

    def ctx(self, cancel: threading.Event | None = None) -> RunContext:
        return RunContext(
            job_id=self.id, db=self.db, cfg=self.cfg, cancel=cancel or threading.Event()
        )

    def job(self) -> Any:
        return self.db.get_job(self.id)

    def states(self) -> list[str]:
        return [e.to_state or "" for e in self.db.events(self.id, kinds={"state"})]

    def events(self, kind: str) -> list[dict[str, Any]]:
        return [e.detail for e in self.db.events(self.id, kinds={kind})]

    def read(self, rel: str) -> Any:
        return json.loads((self.dir / rel).read_text())


@pytest.fixture
def job_root(lw_root: Path) -> Path:
    (lw_root / "jobs").mkdir(exist_ok=True)
    (lw_root / "assets").mkdir(exist_ok=True)
    (lw_root / "assets" / "sprites").symlink_to(
        REPO_ROOT / "assets" / "sprites", target_is_directory=True
    )
    (lw_root / "assets" / "audio").mkdir(exist_ok=True)
    return lw_root


@pytest.fixture
def render_job(job_root: Path, db: Database) -> JobFixture:
    """A job sitting in RENDERING with a tiny but real scene and soundscape.

    320×180 ×12 → 3840×2160, 8 fps, 60 s loop (N = 480 frames): the smallest workspace that still
    produces a genuine 4K H.264 file for ``ffprobe`` to judge.
    """
    cfg = Config()
    cfg.render.workers = 4
    job = create_job(db, "a quiet test observatory", purpose="focus", hours=3)
    job_dir = job_root / "jobs" / job.id
    (job_dir / "scene").mkdir(parents=True, exist_ok=True)
    for sub in ("reports", "render", "preview", "publish"):
        (job_dir / sub).mkdir(exist_ok=True)
    d = spec_dict(
        purpose="focus",
        duration_hours=3,
        render={"base_w": 320, "base_h": 180, "scale": 12, "fps": 8, "loop_seconds": 60},
        aperture={"shape": "rounded_rect", "bbox": [20, 10, 300, 170], "corner_radius": 10},
    )
    d["publish"] = publish_plan(cfg)
    (job_dir / "spec.json").write_text(json.dumps(d, indent=2))
    (job_dir / "scene" / "scene.py").write_text(SCENE_SRC)
    (job_dir / "scene" / "audio.py").write_text(AUDIO_SRC)
    db.transition(job.id, JobState.AWAITING_APPROVAL, {"by": "test"})
    return JobFixture(id=job.id, dir=job_dir, db=db, cfg=cfg, root=job_root)
