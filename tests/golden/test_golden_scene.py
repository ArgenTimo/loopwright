"""Golden-image regression of the golden scene (ARCHITECTURE §17): 8 keyframes at φ=k/8 rendered
at base resolution must match the stored PNGs byte for byte. Update only deliberately:

    uv run pytest -m golden --update-golden   # and describe the visual change in the commit
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from loopwright.engine.source import SceneSource

REPO = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO / "examples" / "orbital_observatory"
STORE = Path(__file__).parent / "orbital_observatory"

pytestmark = [pytest.mark.golden, pytest.mark.slow]


@pytest.fixture(scope="module")
def golden_scene():
    if not (GOLDEN_DIR / "scene" / "scene.py").is_file():
        pytest.skip("golden scene not written yet")
    return SceneSource.job(GOLDEN_DIR).build()


@pytest.mark.parametrize("k", range(8))
def test_keyframe_matches_golden(golden_scene, k: int, update_golden: bool) -> None:
    n = golden_scene.n
    frame = golden_scene.frame(k * n // 8)
    path = STORE / f"key_{k}.png"
    if update_golden or not path.is_file():
        STORE.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame, "RGB").save(path, optimize=True)
        if not update_golden:
            pytest.skip(f"golden {path.name} created; rerun to compare")
        return
    stored = np.asarray(Image.open(path).convert("RGB"))
    assert stored.shape == frame.shape
    diff = int(np.count_nonzero(np.any(stored != frame, axis=-1)))
    assert diff == 0, f"key_{k}: {diff} pixels differ from golden (use --update-golden if intended)"


def test_golden_passes_all_visual_checks(golden_scene) -> None:
    from loopwright.checks.visual import run_visual_checks
    from loopwright.config import load_config

    rep = run_visual_checks(GOLDEN_DIR, load_config(), write=False)
    failed = [c.id for c in rep.checks if not c.passed]
    assert not failed, rep.summary
