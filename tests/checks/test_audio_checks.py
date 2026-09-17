"""``run_audio_checks`` (ARCHITECTURE §8.5) on small self-contained job workspaces.

``scene/audio.py`` files are written to disk because the check imports them by path exactly like
the pipeline does. The build-failure paths need nothing from the audio engine beyond the core
contracts; the rendering paths need the master chain (agent A) and are skipped when it is absent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.helpers import spec_dict

from loopwright.audio.base import Mix, Track
from loopwright.audio.qc import DID_NOT_RUN, QC_IDS
from loopwright.checks.audio import AUDIO_CHECK_IDS, CHECK_NAMES, run_audio_checks, used_assets_of
from loopwright.checks.report import load_report, report_path
from loopwright.config import Config

NOISE_AUDIO = """
import numpy as np
from scipy import signal
from loopwright.audio import Mix, Track


class NoiseTrack(Track):
    \"\"\"Stereo one-pole low-passed noise straight from ac.rng — no engine components.\"\"\"

    def __init__(self, name, gain=1.0):
        super().__init__(name)
        self.gain = gain

    def setup(self, ac):
        self.rng = ac.rng(self.name)
        a = 0.995
        self.b, self.a = [1.0 - a], [1.0, -a]
        self.zi = np.zeros((1, 2))

    def render(self, n):
        white = self.rng.standard_normal((n, 2))
        out, self.zi = signal.lfilter(self.b, self.a, white, axis=0, zi=self.zi)
        return (out * self.gain).astype(np.float32)


def build_audio(spec, ac):
    return Mix(target_lufs=spec.audio.target_lufs, tracks=[NoiseTrack("bed")])
"""

GOLDEN_AUDIO = """
from loopwright.audio import (Bed, EventTrack, GranularTexture, HighPass, LowPass, Mix,
                              SlowLFO, SynthNoise)


def build_audio(spec, ac):
    lib = ac.assets
    return Mix(
        target_lufs=spec.audio.target_lufs,
        tracks=[
            Bed("air", SynthNoise("brown"), filters=[HighPass(30), LowPass(900)],
                gain_db=-6, lfo=SlowLFO(period_s=(40, 90), depth_db=1.5), width=0.8),
            GranularTexture("hull_hum", lib.query(["hum", "machine", "low"], min_duration_s=5),
                            grain_s=(4, 9), overlap=0.5, gain_db=-12, pitch_semitones=(-1, 0)),
            EventTrack("relay_clicks", lib.query(["click", "relay", "mechanical"]),
                       rate_per_min=2.0, min_gap_s=10, gain_db=(-30, -24), pan=(-0.5, 0.5),
                       pitch_semitones=(-1, 1), reverb=0.35),
        ],
    )
"""


def make_job(root: Path, audio_src: str | None, purpose: str = "focus", **spec_overrides) -> Path:
    job = root / "jobs" / "20260917-qc-test-0001"
    (job / "scene").mkdir(parents=True)
    d = spec_dict(purpose=purpose, **spec_overrides)
    d["dedup_text"] = d["dedup_text"].replace("purpose=focus", f"purpose={purpose}")
    (job / "spec.json").write_text(json.dumps(d))
    if audio_src is not None:
        (job / "scene" / "audio.py").write_text(audio_src)
    return job


@pytest.fixture
def cfg() -> Config:
    return Config()


# ------------------------------------------------------------------------------- contract
def test_check_ids_are_a0_plus_metrics() -> None:
    assert ["A0", *QC_IDS] == AUDIO_CHECK_IDS
    assert CHECK_NAMES["A0"] == "build"


def test_used_assets_union_is_duck_typed() -> None:
    class Pool:
        def __init__(self, ids):
            self.ids = ids

        def used_assets(self):
            return [{"id": i, "license": "CC0", "status": "approved"} for i in self.ids]

    class T(Track):
        def __init__(self, name, pool=None):
            super().__init__(name)
            if pool is not None:
                self.pool = pool

        def setup(self, ac):
            pass

        def render(self, n):
            raise NotImplementedError

    mix = Mix(-17.0, [T("a", Pool(["x", "y"])), T("b"), T("c", Pool(["y", "z"]))])
    used = used_assets_of(mix, library=object())
    assert sorted(a["id"] for a in used) == ["x", "y", "z"]


# ------------------------------------------------------------------------------- A0 failures
def test_missing_audio_py_fails_a0_and_skips_metrics(lw_root: Path, cfg: Config) -> None:
    job = make_job(lw_root, None)
    rep = run_audio_checks(job, cfg, seconds=5)
    assert rep.kind == "audio" and not rep.passed
    assert [c.id for c in rep.checks] == AUDIO_CHECK_IDS
    a0 = rep.get("A0")
    assert a0.value == "error" and "FileNotFoundError" in (a0.fix_hint or "")
    for cid in QC_IDS:
        c = rep.get(cid)
        assert not c.passed and c.value == "skipped" and c.details["prerequisite"] == "A0"
        assert c.fix_hint and "A0" in c.fix_hint
    path = report_path(job, "audio")
    assert path.is_file()
    assert load_report(path).summary.startswith("0/11 passed")


def test_build_audio_exception_is_reported(lw_root: Path, cfg: Config) -> None:
    job = make_job(lw_root, "def build_audio(spec, ac):\n    raise RuntimeError('boom')\n")
    rep = run_audio_checks(job, cfg, seconds=5, write=False)
    a0 = rep.get("A0")
    assert not a0.passed and "RuntimeError: boom" in a0.details["error"]
    assert "boom" in (a0.fix_hint or "")
    assert not report_path(job, "audio").exists()


def test_build_audio_must_return_mix(lw_root: Path, cfg: Config) -> None:
    job = make_job(lw_root, "def build_audio(spec, ac):\n    return [1, 2]\n")
    a0 = run_audio_checks(job, cfg, seconds=5, write=False).get("A0")
    assert not a0.passed and "TypeError" in a0.details["error"]


def test_missing_entrypoint_is_reported(lw_root: Path, cfg: Config) -> None:
    job = make_job(lw_root, "x = 1\n")
    a0 = run_audio_checks(job, cfg, seconds=5, write=False).get("A0")
    assert not a0.passed and "build_audio" in a0.details["error"]


# ------------------------------------------------------------------------------- rendering
def test_noise_job_renders_masters_and_reports(lw_root: Path, cfg: Config) -> None:
    pytest.importorskip("loopwright.audio.master", reason="agent A's master chain not in tree")
    job = make_job(lw_root, NOISE_AUDIO, purpose="sleep", audio={"target_lufs": -21.0})
    rep = run_audio_checks(job, cfg, seconds=12)
    a0 = rep.get("A0")
    assert a0.passed and a0.value == 1
    assert a0.details["tracks"][0]["name"] == "bed"
    assert isinstance(a0.details["gain_db"], float)
    a1 = rep.get("A1")
    assert a1.passed, a1  # calibrated master hits the target within ±1 LU
    assert abs(float(a1.value) + 21.0) <= 1.0
    assert rep.get("A2").passed and float(rep.get("A2").value) <= -1.0
    assert rep.get("A3").passed and rep.get("A8").passed
    assert rep.get("A9").value == DID_NOT_RUN  # no event track declared
    assert rep.get("A10").value == DID_NOT_RUN  # fully synthetic
    saved = load_report(report_path(job, "audio"))
    assert saved.job_id == job.name and saved.kind == "audio"


def test_seconds_controls_sample_length(lw_root: Path, cfg: Config) -> None:
    pytest.importorskip("loopwright.audio.master", reason="agent A's master chain not in tree")
    job = make_job(lw_root, NOISE_AUDIO, purpose="focus", audio={"target_lufs": -17.0})
    rep = run_audio_checks(job, cfg, seconds=4, write=False)
    assert rep.get("A0").details["seconds"] == 4.0
    assert rep.get("A6").value == DID_NOT_RUN  # < 20 s: repetition cannot be measured
    assert rep.get("A1").details["seconds"] == 4.0


@pytest.mark.slow
def test_golden_components_job(lw_root: Path, cfg: Config) -> None:
    """Bed + GranularTexture + EventTrack on procedural assets: A0–A10 all computed."""
    pytest.importorskip("loopwright.audio.master", reason="agent A's master chain not in tree")
    pytest.importorskip("loopwright.audio.tracks", reason="agent B's tracks not in tree")
    job = make_job(lw_root, GOLDEN_AUDIO, purpose="focus", audio={"target_lufs": -17.0})
    rep = run_audio_checks(job, cfg, seconds=150)
    a0 = rep.get("A0")
    assert a0.passed, a0
    assert a0.details["realtime_factor"] > 10
    declared = [t for t in a0.details["tracks"] if "rate_per_min" in t]
    assert declared and declared[0]["rate_per_min"] == 2.0
    for cid in QC_IDS:
        c = rep.get(cid)
        assert c.value != "skipped", c
    assert rep.get("A9").value != DID_NOT_RUN  # 150 s ≥ 2 min and events declared
    a10 = rep.get("A10")
    assert a10.passed and a10.details["used"] >= 1  # procedural assets are CC0 + approved
    failed = rep.failed_ids()
    assert failed == [], rep.summary
