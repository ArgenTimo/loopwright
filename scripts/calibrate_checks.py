"""Calibrate V8 motion bands and the V12 focal-readability threshold (ARCHITECTURE §12, §18 M2).

Method (recorded in DECISIONS.md):
  * V8 statistic = mean absolute frame-to-frame luminance difference over 64 evenly spaced
    consecutive pairs (exactly what checks/visual.py computes).
  * Three reference scenes share the golden palette/aperture: the golden scene itself (focus),
    a "sleep" variant (no satellite pass, twinkle 2 cycles, LEDs breathing, no city lights) and a
    "relax" variant (golden + drifting dust particles + faster twinkle).
  * Band = [floor, ceiling] where floor = 1e-6 for every purpose (a fully frozen scene must fail:
    "always keep at least one element moving") and ceiling = 3 × the variant's measured value
    (sleep), 3 × golden (focus), 3 × relax variant (relax). Margins are generous on purpose:
    V8 is a guard against obviously busy scenes, not a taste judge.
  * V12 threshold = 0.5 × the golden scene's measured max 8×8 block luminance std at 320×180
    (warning only).

Usage: uv run python scripts/calibrate_checks.py  → prints TOML for [checks] in loopwright.toml.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from loopwright.checks.visual import run_visual_checks
from loopwright.config import load_config

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "examples" / "orbital_observatory"

SLEEP_SCENE = """
from loopwright.effects import get_effect as E
from loopwright.engine import Stack


def build(spec, sc):
    return [
        E("sky_gradient")(name="space", stack=Stack.EXTERIOR_FAR, ramp="void", stops=[0.0, 1.0]),
        E("starfield")(name="stars", stack=Stack.EXTERIOR_FAR, density=0.0025, twinkle_cycles=2,
                       ramp="star", bright_fraction=0.08),
        E("celestial_body")(name="planet", stack=Stack.EXTERIOR_MID, center=(336, 256), radius=132,
                            illumination=0.45, rotation_cycles=1, terminator_angle_deg=32,
                            ramp_day="planet_day", ramp_night="planet_night", city_lights=False,
                            atmosphere_rim=True),
        E("aperture_frame")(name="viewport", stack=Stack.INTERIOR, thickness=14, ramp="hull", rivets=True),
        E("interior_silhouettes")(name="console", stack=Stack.INTERIOR, preset="console_edge",
                                  region=(60, 226, 420, 270), ramp="hull", color_index=1,
                                  rim_ramp="hull", rim_index=3),
        E("indicator_leds")(name="leds", stack=Stack.INTERIOR, count=5, region=(96, 236, 260, 250),
                            blink_cycles=[2, 3], ramp="led", mode="breathe"),
        E("vignette")(name="vignette", strength=0.3),
    ]
"""

RELAX_SCENE = """
from loopwright.effects import get_effect as E
from loopwright.engine import Stack


def build(spec, sc):
    return [
        E("sky_gradient")(name="space", stack=Stack.EXTERIOR_FAR, ramp="void", stops=[0.0, 1.0]),
        E("starfield")(name="stars", stack=Stack.EXTERIOR_FAR, density=0.003, twinkle_cycles=8,
                       ramp="star", bright_fraction=0.1),
        E("celestial_body")(name="planet", stack=Stack.EXTERIOR_MID, center=(336, 256), radius=132,
                            illumination=0.45, rotation_cycles=2, terminator_angle_deg=32,
                            ramp_day="planet_day", ramp_night="planet_night", city_lights=True,
                            city_ramp="city", atmosphere_rim=True),
        E("particles")(name="dust", stack=Stack.EXTERIOR_NEAR, kind="drift", count=60,
                       speed_cycles=2, ramp="star", region=(52, 18, 452, 214)),
        E("moving_silhouette")(name="satellite", stack=Stack.EXTERIOR_MID, sprite="satellite_small",
                               path="line", start=(40, 70), end=(470, 44), schedule_count=3,
                               duration_frames=240, min_gap_frames=120, ramp="star", color_index=1),
        E("aperture_frame")(name="viewport", stack=Stack.INTERIOR, thickness=14, ramp="hull", rivets=True),
        E("indicator_leds")(name="leds", stack=Stack.INTERIOR, count=12, region=(96, 236, 260, 250),
                            blink_cycles=[3, 4, 6, 8, 12], ramp="led"),
        E("vignette")(name="vignette", strength=0.3),
    ]
"""


def measure(job_dir: Path) -> tuple[float, float]:
    rep = run_visual_checks(job_dir, load_config(), ids={"V8", "V12"}, write=False)
    by = {c.id: c for c in rep.checks}
    return float(by["V8"].value or 0.0), float(by["V12"].value or 0.0)


def variant(tmp: Path, name: str, scene_src: str) -> Path:
    d = tmp / name
    (d / "scene").mkdir(parents=True)
    shutil.copy(GOLDEN / "spec.json", d / "spec.json")
    (d / "scene" / "scene.py").write_text(scene_src)
    return d


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="lw-calib-"))
    try:
        results = {
            "focus_golden": measure(GOLDEN),
            "sleep_variant": measure(variant(tmp, "sleep", SLEEP_SCENE)),
            "relax_variant": measure(variant(tmp, "relax", RELAX_SCENE)),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for k, (v8, v12) in results.items():
        print(f"{k:14} V8={v8:.3e}  V12={v12:.3f}")
    floor = 1e-6
    bands = {
        "sleep": [floor, round(3 * results["sleep_variant"][0], 8)],
        "focus": [floor, round(3 * results["focus_golden"][0], 8)],
        "relax": [floor, round(3 * results["relax_variant"][0], 8)],
    }
    focal = round(0.5 * results["focus_golden"][1], 3)
    print("\n[checks]")
    print(
        "motion_band = "
        + json.dumps(bands)
        .replace('"', "")
        .replace(":", " =")
        .replace("{", "{ ")
        .replace("}", " }")
    )
    print(f"focal_min_contrast = {focal}")


if __name__ == "__main__":
    main()
