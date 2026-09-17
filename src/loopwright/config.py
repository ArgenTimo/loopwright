"""Configuration model and loader for ``loopwright.toml`` (ARCHITECTURE §16)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from loopwright.paths import get_paths

PRODUCTION_NOTE = (
    "Scene procedurally generated with code; soundscape built from procedural synthesis and "
    "CC0 field recordings."
)


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMCfg(_Section):
    model: str = "opus"
    max_concurrency: int = 1
    timeout_s: int = 2400
    command: str = "claude"  # executable name; tests point this at the fake


class RenderCfg(_Section):
    workers: int = 8
    default_fps: int = 12
    default_loop_seconds: int = 120
    draw_budget_ms: float = 120.0


class AudioCfg(_Section):
    sr: int = 48000
    block_s: float = 10.0
    target_lufs: dict[str, float] = Field(
        default_factory=lambda: {"sleep": -21.0, "focus": -17.0, "relax": -17.0}
    )
    true_peak_dbtp: float = -1.5


class ChecksCfg(_Section):
    seam_ratio_max: float = 1.5
    motion_band: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "sleep": (1e-6, 0.00026),
            "focus": (1e-6, 0.00049),
            "relax": (1e-6, 0.00254),
        }
    )
    photosens_pixel_frac: float = 0.05
    focal_min_contrast: float = 0.20  # D-023; V12 warns only
    critic_max_rounds: int = 3


class DedupCfg(_Section):
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reject: float = 0.85
    review: float = 0.75


class FreesoundCfg(_Section):
    api_key_env: str = "FREESOUND_API_KEY"


class PublishCfg(_Section):
    cadence_days: int = 2
    time_utc: str = "14:00"
    category_id: str = "10"
    contains_synthetic_media: bool = False
    daily_quota_units: int = 9000
    production_note: str = PRODUCTION_NOTE


class LintCfg(_Section):
    banned_terms: list[str] = Field(default_factory=list)


class UICfg(_Section):
    port: int = 8765


class Config(_Section):
    llm: LLMCfg = Field(default_factory=LLMCfg)
    render: RenderCfg = Field(default_factory=RenderCfg)
    audio: AudioCfg = Field(default_factory=AudioCfg)
    checks: ChecksCfg = Field(default_factory=ChecksCfg)
    dedup: DedupCfg = Field(default_factory=DedupCfg)
    freesound: FreesoundCfg = Field(default_factory=FreesoundCfg)
    publish: PublishCfg = Field(default_factory=PublishCfg)
    lint: LintCfg = Field(default_factory=LintCfg)
    ui: UICfg = Field(default_factory=UICfg)


def load_config(path: Path | None = None) -> Config:
    """Load ``loopwright.toml``; a missing file yields all defaults."""
    file = path if path is not None else get_paths().config_file
    if not file.is_file():
        return Config()
    with file.open("rb") as fh:
        raw = tomllib.load(fh)
    return Config.model_validate(raw)
