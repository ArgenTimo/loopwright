"""M1 definition of done (ARCHITECTURE §18): a hand-written 3-layer scene renders a 120 s 4K loop;
V5–V7 and V10 pass; budgets (§7.8) are met. Numbers are printed so the milestone report can quote
them (`-s`)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from tests.helpers import make_spec_4k

from loopwright.checks.visual import run_visual_checks
from loopwright.config import load_config
from loopwright.engine.export import encode_loop_clip, ffprobe_info
from loopwright.engine.preview import make_previews
from loopwright.engine.source import SceneSource

SCENE_SRC = """
from loopwright.engine import Stack
from loopwright.effects import get_effect as E


def build(spec, sc):
    return [
        E("sky_gradient")(name="space", stack=Stack.EXTERIOR_FAR, ramp="void", stops=[0.0, 1.0]),
        E("starfield")(name="stars", stack=Stack.EXTERIOR_FAR, density=0.0025, twinkle_cycles=5,
                       ramp="star", bright_fraction=0.08),
        E("aperture_frame")(name="viewport", stack=Stack.INTERIOR, thickness=14, ramp="hull",
                            rivets=True),
    ]
"""


@pytest.fixture
def dod_job(tmp_path: Path, lw_root: Path) -> Path:
    job = tmp_path / "jobs" / "20260916-m1-dod-0000"
    (job / "scene").mkdir(parents=True)
    for sub in ("preview", "reports", "render"):
        (job / sub).mkdir()
    (job / "spec.json").write_text(make_spec_4k(slug="m1-dod").dump())
    (job / "scene" / "scene.py").write_text(SCENE_SRC)
    return job


@pytest.mark.slow
def test_m1_dod_checks_and_budgets(dod_job: Path) -> None:
    cfg = load_config()
    t0 = time.perf_counter()
    rep = run_visual_checks(dod_job, cfg)
    t_checks = time.perf_counter() - t0
    by_id = {c.id: c for c in rep.checks}
    for cid in ("V5", "V6", "V7", "V10", "V13"):
        assert by_id[cid].passed, f"{cid}: {by_id[cid].value} {by_id[cid].fix_hint}"
    draw_ms = float(by_id["V13"].value or 0)
    print(f"\nM1 DoD: checks {rep.summary} in {t_checks:.1f}s; draw {draw_ms:.1f} ms/frame")
    assert draw_ms <= cfg.render.draw_budget_ms

    t0 = time.perf_counter()
    out = make_previews(dod_job, workers=cfg.render.workers, with_video=True)
    t_prev = time.perf_counter() - t0
    print(f"M1 DoD: preview in {t_prev:.1f}s -> {sorted(out)}")
    assert (dod_job / "preview" / "contact.png").is_file()
    assert t_prev <= 90.0


@pytest.mark.slow
def test_m1_dod_full_4k_loop(dod_job: Path) -> None:
    cfg = load_config()
    out = dod_job / "render" / "loop.mp4"
    t0 = time.perf_counter()
    encode_loop_clip(SceneSource.job(dod_job), out, workers=cfg.render.workers)
    t_enc = time.perf_counter() - t0
    info = ffprobe_info(out)
    print(
        f"\nM1 DoD: loop.mp4 {info['width']}x{info['height']} {info['codec_name']} "
        f"{info['pix_fmt']} {info['color_space']} dur={info['duration']:.2f}s "
        f"size={out.stat().st_size / 1e6:.1f}MB in {t_enc:.0f}s"
    )
    assert (info["width"], info["height"]) == (3840, 2160)
    assert info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p"
    assert info["color_space"] == "bt709" and info["color_primaries"] == "bt709"
    assert abs(info["duration"] - 120.0) < 0.2
    assert t_enc <= 15 * 60
