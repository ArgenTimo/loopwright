"""Registry test fixtures. The pipeline fixtures (isolated root, fake `claude`, light heavy steps)
are re-exported so the DEDUP stage and `lw ideas` can run end to end here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.pipeline.conftest import (  # noqa: F401  (fixtures re-exported for this package)
    REPO_ROOT,
    Pipe,
    fake_claude,
    fast_heavy,
    pipe,
    pipeline_root,
)

from loopwright.registry.embed import HashingEmbedder
from loopwright.registry.store import Registry

GOLDEN_SPEC = REPO_ROOT / "examples" / "orbital_observatory" / "spec.json"


def dedup(
    purpose: str = "focus",
    viewpoint: str = "orbital station viewport",
    setting: str = "low planetary orbit",
    motion: str = "slow planet rotation",
    weather: str = "none",
    time: str = "station night",
    sound: str = "life support hum and rare relay clicks",
) -> str:
    """Canonical dedup_text; defaults are the golden scene's."""
    return (
        f"purpose={purpose}; viewpoint={viewpoint}; setting={setting}; primary_motion={motion}; "
        f"weather={weather}; time={time}; soundscape={sound}"
    )


GOLDEN_TEXT = dedup()


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def registry(db, embedder) -> Registry:
    return Registry(db, embedder)


def write_spec(job_dir: Path, **overrides: Any) -> dict[str, Any]:
    """Write the golden spec with overrides as ``spec.json`` of a job; returns the raw dict."""
    raw = json.loads(GOLDEN_SPEC.read_text())
    raw["publish"] = None
    raw.update(overrides)
    (job_dir / "spec.json").write_text(json.dumps(raw, indent=2))
    return raw
