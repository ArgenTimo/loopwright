"""SceneSpec schema (ARCHITECTURE §9)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from loopwright.engine.palette import MAX_COLORS, RAMP_MAX, RAMP_MIN
from loopwright.engine.stacks import Stack

HexColor = Annotated[str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$")]
Purpose = Literal["sleep", "focus", "relax"]
PURPOSES: tuple[str, ...] = ("sleep", "focus", "relax")
DEDUP_RE = re.compile(
    r"^purpose=(sleep|focus|relax); viewpoint=[^;]+; setting=[^;]+; primary_motion=[^;]+; "
    r"weather=[^;]+; time=[^;]+; soundscape=[^;]+$"
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


class RenderCfg(_Model):
    base_w: Literal[480, 320] = 480
    base_h: Literal[270, 180] = 270
    scale: Literal[8, 12] = 8
    fps: Literal[8, 12, 24] = 12
    loop_seconds: int = Field(120, ge=60, le=240)
    dither_strength: float = Field(0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _arith(self) -> RenderCfg:
        if self.base_w * self.scale != 3840 or self.base_h * self.scale != 2160:
            raise ValueError(
                f"base {self.base_w}x{self.base_h} × scale {self.scale} must give 3840x2160"
            )
        if self.loop_seconds % 2 != 0:
            raise ValueError("loop_seconds must be even")
        n = self.fps * self.loop_seconds
        if n % (2 * self.fps) != 0:
            raise ValueError("GOP length 2·fps must divide N = fps·loop_seconds")
        return self

    @property
    def n(self) -> int:
        return self.fps * self.loop_seconds


class Aperture(_Model):
    shape: Literal["none", "rect", "rounded_rect", "circle", "arched", "train_window"]
    bbox: tuple[int, int, int, int] | None = None
    corner_radius: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _bbox_required(self) -> Aperture:
        if self.shape != "none" and self.bbox is None:
            raise ValueError(f"aperture shape {self.shape!r} requires bbox")
        if self.bbox is not None:
            x0, y0, x1, y1 = self.bbox
            if not (x0 < x1 and y0 < y1) or min(self.bbox) < 0:
                raise ValueError("bbox must be x0<x1, y0<y1 and non-negative")
        return self


class PaletteSpec(_Model):
    name: str = Field(min_length=1, max_length=60)
    ramps: dict[str, list[HexColor]]

    @field_validator("ramps")
    @classmethod
    def _ramps(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        if not v:
            raise ValueError("at least one ramp required")
        uniq: set[str] = set()
        for name, cols in v.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name):
                raise ValueError(f"ramp name {name!r}: use lowercase snake_case")
            if not (RAMP_MIN <= len(cols) <= RAMP_MAX):
                raise ValueError(f"ramp {name!r}: {len(cols)} colors, need {RAMP_MIN}..{RAMP_MAX}")
            uniq.update(c.lower() for c in cols)
        if len(uniq) > MAX_COLORS:
            raise ValueError(f"{len(uniq)} unique colors; max {MAX_COLORS}")
        return v


class LayerPlan(_Model):
    name: str = Field(min_length=1, max_length=40)
    stack: Stack
    effect: str = Field(min_length=1)
    role: Literal["primary", "secondary", "micro", "static"]
    note: str = ""

    @field_validator("stack", mode="before")
    @classmethod
    def _stack(cls, v: Any) -> Any:
        if isinstance(v, str) and v in Stack.__members__:
            return Stack[v]
        return v


class AudioLayerPlan(_Model):
    name: str = Field(min_length=1, max_length=40)
    kind: Literal["bed", "texture", "events", "rhythm"]
    description: str = ""


class AudioPlan(_Model):
    target_lufs: float = Field(le=-8.0, ge=-30.0)
    layers: list[AudioLayerPlan] = Field(min_length=3)


class PublishPlan(_Model):
    title: str = Field(max_length=90, min_length=1)
    description: str = Field(max_length=4500)
    tags: list[str] = Field(max_length=15)
    thumbnail_phase: float = Field(0.0, ge=0.0, lt=1.0)


class SceneSpec(_Model):
    spec_version: Literal["1"] = "1"
    slug: str = Field(pattern=r"^[a-z0-9-]{3,40}$")
    purpose: Purpose
    concept: str = Field(max_length=400, min_length=1)
    viewpoint: str = Field(min_length=1)
    setting: str = Field(min_length=1)
    time_of_day: str = Field(min_length=1)
    weather: str | None = None
    mood: list[str] = Field(min_length=2, max_length=5)
    duration_hours: Literal[3, 8, 10] = 8
    seed: int = Field(ge=0, lt=2**31)
    render: RenderCfg = Field(default_factory=RenderCfg)
    aperture: Aperture
    palette: PaletteSpec
    layers_plan: list[LayerPlan] = Field(min_length=1)
    audio: AudioPlan
    dedup_text: str
    publish: PublishPlan | None = None

    @field_validator("dedup_text")
    @classmethod
    def _dedup(cls, v: str) -> str:
        if not DEDUP_RE.match(v):
            raise ValueError(
                "dedup_text must match 'purpose=<sleep|focus|relax>; viewpoint=<...>; "
                "setting=<...>; primary_motion=<...>; weather=<...|none>; time=<...>; "
                "soundscape=<...>'"
            )
        return v

    @model_validator(mode="after")
    def _cross(self) -> SceneSpec:
        if self.aperture.bbox is not None:
            _x0, _y0, x1, y1 = self.aperture.bbox
            if x1 > self.render.base_w or y1 > self.render.base_h:
                raise ValueError("aperture bbox exceeds base resolution")
        names = [lp.name for lp in self.layers_plan]
        if len(set(names)) != len(names):
            raise ValueError("layers_plan names must be unique")
        if not self.dedup_text.startswith(f"purpose={self.purpose};"):
            raise ValueError("dedup_text purpose must equal spec.purpose")
        return self

    @property
    def n(self) -> int:
        return self.render.n

    # -- io -----------------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> SceneSpec:
        return cls.model_validate_json(Path(path).read_text())

    def dump(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"


def format_errors(exc: ValidationError) -> list[str]:
    """All validation errors, one line each: ``<loc>: <msg>``."""
    out: list[str] = []
    for e in exc.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        out.append(f"{loc}: {e['msg']}")
    return out


def validate_spec_file(path: Path) -> tuple[SceneSpec | None, list[str]]:
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        return None, [f"<file>: {e}"]
    try:
        return SceneSpec.model_validate(raw), []
    except ValidationError as e:
        return None, format_errors(e)
