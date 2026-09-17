"""Visual checks V1–V14 (ARCHITECTURE §12) on small self-contained job workspaces.

Scene sources are written as files (not imported from ``tests.helpers``) because V5 renders
them in spawned worker processes that import ``scene/scene.py`` by path.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.helpers import spec_dict

from loopwright.checks.report import load_report, report_path
from loopwright.checks.visual import (
    CHECK_NAMES,
    run_visual_checks,
    sample_indices,
    visual_check_ids,
)
from loopwright.config import ChecksCfg, Config
from loopwright.schema.reports import CheckReport

# --------------------------------------------------------------------------- scene sources
COMMON = '''
import numpy as np
from loopwright.engine import FrameCtx, Layer, PostEffect, SceneCtx, Stack
from loopwright.engine import periodic as P


class GradientLayer(Layer):
    """Static vertical gradient from a ramp."""

    def __init__(self, name="bg", stack=Stack.EXTERIOR_FAR, ramp="void"):
        super().__init__(name, stack)
        self.ramp = ramp

    def setup(self, sc: SceneCtx) -> None:
        t = np.linspace(1.0, 0.0, sc.h, dtype=np.float32)
        self.buf = np.ones((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = sc.palette.shade(self.ramp, t)[:, None, :]

    def draw(self, fc: FrameCtx):
        return self.buf


class MovingDotLayer(Layer):
    """A 3x3 dot scrolling horizontally with integer cycles."""

    def __init__(self, name="dot", stack=Stack.EXTERIOR_MID, cycles=2, ramp="star"):
        super().__init__(name, stack)
        self.cycles = cycles
        self.ramp = ramp

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.color = sc.palette.color(self.ramp, -1)
        self.y = sc.h // 3

    def draw(self, fc: FrameCtx):
        self.buf[:] = 0.0
        x = P.scroll(fc.phase, fc.w, self.cycles)
        y = self.y + P.step(P.osc(fc.phase, 1) * 6)
        for dx in (-1, 0, 1):
            xx = (x + dx) % fc.w
            self.buf[y - 1 : y + 2, xx, :3] = self.color
            self.buf[y - 1 : y + 2, xx, 3] = 1.0
        return self.buf


class FrameLayer(Layer):
    """Interior frame: opaque hull gradient outside the aperture, transparent inside."""

    def __init__(self, name="frame", stack=Stack.INTERIOR, ramp="hull"):
        super().__init__(name, stack)
        self.ramp = ramp

    def setup(self, sc: SceneCtx) -> None:
        t = np.linspace(0.0, 1.0, sc.h, dtype=np.float32)
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = sc.palette.shade(self.ramp, t)[:, None, :]
        self.buf[..., 3] = 1.0 - sc.aperture.maskf

    def draw(self, fc: FrameCtx):
        return self.buf
'''

GOOD_BUILD = """

def build(spec, sc):
    return [
        GradientLayer("bg", Stack.EXTERIOR_FAR, "planet_day"),
        MovingDotLayer("dot"),
        FrameLayer("frame"),
    ]
"""

BROKEN_CLOSURE = '''

class BrokenBar(Layer):
    """Violates I2: a 40 px bar whose position uses a non-integer cycle count."""

    def __init__(self, name="broken", stack=Stack.EXTERIOR_MID):
        super().__init__(name, stack)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.color = sc.palette.color("city", -1)

    def draw(self, fc: FrameCtx):
        self.buf[:] = 0.0
        x = int(fc.phase * 1.37 * fc.w)
        cols = (np.arange(40) + x) % fc.w
        self.buf[:, cols, :3] = self.color
        self.buf[:, cols, 3] = 1.0
        return self.buf


def build(spec, sc):
    return [
        GradientLayer("bg", Stack.EXTERIOR_FAR, "planet_day"),
        MovingDotLayer("dot"),
        BrokenBar("broken"),
        FrameLayer("frame"),
    ]
'''

FLASHING = '''

class Strobe(Layer):
    """Whole-aperture flash every other frame (N is even, so it closes)."""

    def __init__(self, name="strobe", stack=Stack.EXTERIOR_NEAR):
        super().__init__(name, stack)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[..., :3] = sc.palette.color("star", -1)

    def draw(self, fc: FrameCtx):
        self.buf[..., 3] = 1.0 if fc.frame % 2 == 0 else 0.0
        return self.buf


def build(spec, sc):
    return [
        GradientLayer("bg", Stack.EXTERIOR_FAR, "void"),
        Strobe("strobe"),
        MovingDotLayer("dot"),
        FrameLayer("frame"),
    ]
'''

OFF_PALETTE = '''

class Magenta(Layer):
    """Draws a color that is not in the palette; the quantizer must map it in."""

    def __init__(self, name="magenta", stack=Stack.EXTERIOR_NEAR):
        super().__init__(name, stack)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[40:120, 60:200, :3] = np.array([1.0, 0.0, 1.0], np.float32)
        self.buf[40:120, 60:200, 3] = 1.0

    def draw(self, fc: FrameCtx):
        return self.buf


def build(spec, sc):
    return [
        GradientLayer("bg", Stack.EXTERIOR_FAR, "planet_day"),
        Magenta("magenta"),
        MovingDotLayer("dot"),
        FrameLayer("frame"),
    ]
'''

LOCAL_EFFECTS = '''
import numpy as np
from loopwright.engine import FrameCtx, Layer, SceneCtx, Stack
from loopwright.engine import periodic as P


class Pulse(Layer):
    """Good local effect: brightness pulses with 3 integer cycles."""

    def __init__(self, name="pulse", stack=Stack.EXTERIOR_NEAR):
        super().__init__(name, stack)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.buf[20:60, 20:100, :3] = sc.palette.color("led", -1)

    def draw(self, fc: FrameCtx):
        self.buf[20:60, 20:100, 3] = 0.5 + 0.5 * P.osc(fc.phase, 3)
        return self.buf


class Drift(Layer):
    """Bad local effect: non-integer cycles (closure) and stateful drawing (purity)."""

    def __init__(self, name="drift", stack=Stack.EXTERIOR_NEAR):
        super().__init__(name, stack)

    def setup(self, sc: SceneCtx) -> None:
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        self.calls = 0

    def draw(self, fc: FrameCtx):
        self.calls += 1
        self.buf[:] = 0.0
        x = (int(fc.phase * 0.5 * fc.w) + self.calls) % fc.w
        self.buf[:, x, :] = 1.0
        return self.buf
'''

LOCAL_BUILD = """
from effects_local import Drift, Pulse


def build(spec, sc):
    return [
        GradientLayer("bg", Stack.EXTERIOR_FAR, "planet_day"),
        MovingDotLayer("dot"),
        Pulse("pulse"),
        Drift("drift"),
        FrameLayer("frame"),
    ]
"""

TWO_LAYERS = """

def build(spec, sc):
    return [GradientLayer("bg", Stack.EXTERIOR_FAR, "planet_day"), MovingDotLayer("dot")]
"""

UNSAFE = COMMON + "\nimport random\n" + GOOD_BUILD


def write_test_job(tmp_path: Path, spec: dict[str, Any], scene_src: str) -> Path:
    """Job workspace with ``spec.json`` + ``scene/scene.py``; returns the job dir."""
    job = tmp_path / "20260101-test-scene-0000"
    (job / "scene").mkdir(parents=True)
    (job / "spec.json").write_text(json.dumps(spec, indent=2))
    (job / "scene" / "scene.py").write_text(scene_src)
    return job


def _by_id(rep: CheckReport) -> dict[str, Any]:
    return {c.id: c for c in rep.checks}


# ------------------------------------------------------------------------------- basics
def test_ids_and_names() -> None:
    ids = visual_check_ids()
    assert ids == [f"V{i}" for i in range(1, 15)]
    assert set(CHECK_NAMES) == set(ids)
    idx = sample_indices(480, 64)
    assert len(idx) == 64 and idx[0] == 0 and idx[-1] == 472 and idx == sorted(set(idx))
    assert set(np.diff(idx)) == {7, 8}  # evenly spaced: 480 / 64 = 7.5
    assert sample_indices(96, 16) == list(range(0, 96, 6))
    assert sample_indices(5, 16) == [0, 1, 2, 3, 4]


def test_unknown_id_rejected(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + GOOD_BUILD)
    with pytest.raises(ValueError, match="V99"):
        run_visual_checks(job, Config(), ids={"V99"}, write=False)


# --------------------------------------------------------------------------- good scene
def test_good_scene_passes_and_writes_report(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + GOOD_BUILD)
    ids = set(visual_check_ids()) - {"V5"}
    t0 = time.perf_counter()
    rep = run_visual_checks(job, Config(), ids=ids)
    elapsed = time.perf_counter() - t0
    c = _by_id(rep)
    assert [x.id for x in rep.checks] == [i for i in visual_check_ids() if i != "V5"]
    for cid in ("V1", "V2", "V3", "V4", "V6", "V7", "V9", "V10", "V11", "V13", "V14"):
        assert c[cid].passed, (cid, c[cid].fix_hint, c[cid].details)
        assert not c[cid].warning, cid
    assert rep.passed is True and rep.failed_ids() == []
    # calibrated defaults (D-023): V8 inside the focus band, V12 above its threshold → no warnings
    assert c["V8"].passed and not c["V8"].warning and c["V8"].details["band"] == [1e-06, 0.00049]
    assert c["V12"].passed and not c["V12"].warning and c["V12"].threshold == 0.2
    assert rep.warning_ids() == []
    # an uncalibrated config (band 0,0 / threshold 0) turns both into "uncalibrated" warnings
    uncal = Config()
    uncal.checks.motion_band["focus"] = (0.0, 0.0)
    uncal.checks.focal_min_contrast = 0.0
    cu = _by_id(run_visual_checks(job, uncal, ids={"V8", "V12"}, write=False))
    assert cu["V8"].passed and cu["V8"].warning and cu["V8"].threshold == "uncalibrated"
    assert cu["V12"].passed and cu["V12"].warning and cu["V12"].threshold == "uncalibrated"
    # values / thresholds / details
    assert c["V3"].value == 3 and c["V3"].threshold == 3
    assert [ly["name"] for ly in c["V3"].details["layers"]] == ["bg", "dot", "frame"]
    assert c["V4"].value == "none"
    assert c["V6"].details["pixels_differ"] == {"bg": 0, "dot": 0, "frame": 0}
    assert isinstance(c["V7"].value, float) and c["V7"].threshold == 1.5
    assert c["V7"].details["pairs"] == 64 and c["V7"].details["seam_diff"] >= 0.0
    assert isinstance(c["V8"].value, float) and c["V8"].value > 0.0
    assert c["V9"].threshold == 0.05 and 0.0 <= c["V9"].value < 0.05
    assert c["V9"].details["max_flashes_per_s"] == 0.0
    assert c["V10"].value <= 32 and c["V10"].details["non_palette_frames"] == []
    assert c["V11"].value == 0 and len(c["V11"].details["frames"]) == 16
    assert 0.0 < c["V12"].value <= 1.0 and c["V12"].details["thumb_size"] == [320, 180]
    assert c["V13"].threshold == 120.0 and 0.0 < c["V13"].value < 120.0
    assert set(c["V13"].details["per_item_median_ms"]) == {"bg", "dot", "frame"}
    assert c["V14"].value == "not_checked"
    assert all(x.duration_s >= 0.0 for x in rep.checks)
    assert elapsed < 10.0, elapsed
    # report on disk, atomically written, reloadable and equal
    path = report_path(job, "visual")
    assert path == job / "reports" / "check.json" and path.is_file()
    assert not list((job / "reports").glob(".check.json.*"))
    back = load_report(path)
    assert back == rep and back.kind == "visual" and back.job_id == job.name
    raw = json.loads(path.read_text())
    assert raw["summary"].startswith("13/13 passed") and raw["engine_api_version"]


def test_write_false_leaves_no_report(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + GOOD_BUILD)
    rep = run_visual_checks(job, Config(), ids={"V1"}, write=False)
    assert rep.passed and not (job / "reports").exists()


def test_determinism_v5_two_processes(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + GOOD_BUILD)
    t0 = time.perf_counter()
    rep = run_visual_checks(job, Config(), ids={"V5"}, write=False)
    elapsed = time.perf_counter() - t0
    c = _by_id(rep)
    assert list(c) == ["V5"]
    assert c["V5"].passed and c["V5"].value == 1 and c["V5"].details["frame"] == 137
    assert elapsed < 6.0, elapsed


# ------------------------------------------------------------------------- failure modes
def test_broken_closure_fails_v6_and_v7(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + BROKEN_CLOSURE)
    rep = run_visual_checks(job, Config(), ids={"V3", "V6", "V7"}, write=False)
    c = _by_id(rep)
    assert c["V3"].passed
    assert not c["V6"].passed and c["V6"].value == 1
    assert "broken" in c["V6"].fix_hint and "dot" not in c["V6"].fix_hint
    assert c["V6"].details["pixels_differ"]["broken"] > 0
    assert c["V6"].details["pixels_differ"]["dot"] == 0
    assert not c["V7"].passed and c["V7"].value > c["V7"].threshold == 1.5
    assert "seam" in c["V7"].fix_hint
    assert rep.failed_ids() == ["V6", "V7"]
    assert rep.summary == "1/3 passed; failed: V6, V7"


def test_unsafe_import_fails_v2_and_skips_dependents(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), UNSAFE)
    rep = run_visual_checks(job, Config())
    c = _by_id(rep)
    assert c["V1"].passed
    assert not c["V2"].passed and c["V2"].value == 1
    viol = c["V2"].details["violations"]
    assert len(viol) == 1 and viol[0]["rule"] == "forbidden_import"
    assert (
        viol[0]["file"] == "scene.py"
        and viol[0]["line"] == UNSAFE.split("\n").index("import random") + 1
    )
    assert "scene.py:" in c["V2"].fix_hint and "random" in c["V2"].fix_hint
    for cid in [f"V{i}" for i in range(3, 14)]:
        assert not c[cid].passed and c[cid].value == "skipped", cid
        assert c[cid].fix_hint.startswith("prerequisite V2"), cid
        assert c[cid].details == {"prerequisite": "V2"}
    assert c["V14"].passed
    assert rep.passed is False
    # unsafe code was never imported: the report exists and V3 has no build details
    assert "layers" not in c["V3"].details
    assert load_report(report_path(job, "visual")).failed_ids() == rep.failed_ids()


def test_missing_spec_fails_v1_and_skips_everything(tmp_path: Path) -> None:
    job = tmp_path / "job"
    (job / "scene").mkdir(parents=True)
    (job / "scene" / "scene.py").write_text(COMMON + GOOD_BUILD)
    rep = run_visual_checks(job, Config(), write=False)
    c = _by_id(rep)
    assert not c["V1"].passed and "spec.json" in c["V1"].fix_hint
    assert all(c[f"V{i}"].value == "skipped" for i in range(2, 14))
    assert c["V2"].fix_hint.startswith("prerequisite V1")


def test_invalid_spec_lists_all_errors(tmp_path: Path) -> None:
    bad = spec_dict(seed=-1, mood=["one"])
    job = write_test_job(tmp_path, bad, COMMON + GOOD_BUILD)
    rep = run_visual_checks(job, Config(), ids={"V1", "V6"}, write=False)
    c = _by_id(rep)
    assert not c["V1"].passed and c["V1"].value == 2
    assert any("seed" in e for e in c["V1"].details["errors"])
    assert any("mood" in e for e in c["V1"].details["errors"])
    assert c["V6"].value == "skipped"


def test_too_few_layers_fails_v3(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + TWO_LAYERS)
    rep = run_visual_checks(job, Config(), ids={"V3", "V6", "V13"}, write=False)
    c = _by_id(rep)
    assert not c["V3"].passed and c["V3"].value == 2 and c["V3"].threshold == 3
    assert c["V6"].value == "skipped" and c["V13"].value == "skipped"


def test_build_exception_is_reported_not_raised(tmp_path: Path) -> None:
    src = COMMON + "\n\ndef build(spec, sc):\n    raise RuntimeError('boom')\n"
    job = write_test_job(tmp_path, spec_dict(), src)
    rep = run_visual_checks(job, Config(), ids={"V3", "V7"}, write=False)
    c = _by_id(rep)
    assert not c["V3"].passed and c["V3"].value == "error"
    assert "RuntimeError: boom" in c["V3"].details["error"] and "boom" in c["V3"].fix_hint
    assert c["V7"].value == "skipped" and "V3" in c["V7"].fix_hint


def test_flashing_scene_fails_v9(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + FLASHING)
    rep = run_visual_checks(job, Config(), ids={"V6", "V9"}, write=False)
    c = _by_id(rep)
    assert c["V6"].passed  # even N: the strobe closes, so V9 is what catches it
    assert not c["V9"].passed
    assert c["V9"].value > 0.5 and c["V9"].threshold == 0.05
    assert c["V9"].details["max_flashes_per_s"] > 3.0
    assert "flashes/s" in c["V9"].fix_hint and "pixels change" in c["V9"].fix_hint


def test_off_palette_layer_still_passes_v10(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + OFF_PALETTE)
    rep = run_visual_checks(job, Config(), ids={"V10", "V11"}, write=False)
    c = _by_id(rep)
    assert c["V10"].passed and c["V10"].details["non_palette_frames"] == []
    assert 1 < c["V10"].value <= 32
    assert c["V11"].passed


def test_local_effects_v4_per_class(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + LOCAL_BUILD)
    (job / "scene" / "effects_local.py").write_text(LOCAL_EFFECTS)
    rep = run_visual_checks(job, Config(), ids={"V2", "V3", "V4"}, write=False)
    c = _by_id(rep)
    assert c["V2"].passed and c["V3"].passed and c["V3"].value == 5
    assert not c["V4"].passed and c["V4"].value == 1
    classes = c["V4"].details["classes"]
    assert set(classes) == {"Pulse", "Drift"}
    assert all(classes["Pulse"][k]["passed"] for k in ("shape", "purity", "closure", "perf"))
    assert classes["Pulse"]["instance"] == "pulse" and classes["Pulse"]["kind"] == "layer"
    assert not classes["Drift"]["purity"]["passed"]
    assert not classes["Drift"]["closure"]["passed"]
    assert classes["Drift"]["closure"]["pixels_differ"] > 0
    assert "Drift" in c["V4"].fix_hint and "purity" in c["V4"].fix_hint
    assert "Pulse" not in c["V4"].fix_hint


def test_motion_band_calibrated(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + GOOD_BUILD)
    inside = Config(checks=ChecksCfg(motion_band={"focus": (0.0, 0.5)}))
    c = _by_id(run_visual_checks(job, inside, ids={"V8"}, write=False))
    assert c["V8"].passed and not c["V8"].warning and c["V8"].threshold == "[0.0, 0.5]"
    above = Config(checks=ChecksCfg(motion_band={"focus": (0.4, 0.5)}))
    c = _by_id(run_visual_checks(job, above, ids={"V8"}, write=False))
    assert not c["V8"].passed and "too static" in c["V8"].fix_hint
    assert c["V8"].details["band"] == [0.4, 0.5]


def test_seam_threshold_from_config(tmp_path: Path) -> None:
    job = write_test_job(tmp_path, spec_dict(), COMMON + BROKEN_CLOSURE)
    lax = Config(checks=ChecksCfg(seam_ratio_max=1e6))
    c = _by_id(run_visual_checks(job, lax, ids={"V7"}, write=False))
    assert c["V7"].threshold == 1e6 and c["V7"].passed
    assert c["V7"].value == c["V7"].details["seam_diff"] / c["V7"].details["median_pair_diff"]
    assert 1.5 < c["V7"].value < 1e6
