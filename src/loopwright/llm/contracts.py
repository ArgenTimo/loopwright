"""Output contracts of the runtime LLM roles (ARCHITECTURE §10.4, SCENE_AUTHORING §13)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from loopwright.schema.spec import PublishPlan, SceneSpec

SELF_CHECK_KEYS: tuple[str, ...] = (
    "checks_visual_pass",
    "checks_audio_pass",
    "previews_inspected",
    "integer_cycles",
    "no_forbidden_imports",
    "palette_only",
    "focal_clear",
    "motion_matches_purpose",
    "audio_three_tiers",
    "no_forbidden_sounds",
    "no_ip",
)
SCORE_KEYS: tuple[str, ...] = (
    "composition",
    "readability",
    "palette",
    "motion_calm",
    "pixel_integrity",
    "concept_fidelity",
    "atmosphere",
)


class _Contract(BaseModel):
    model_config = ConfigDict(extra="ignore")


class AuthorReport(_Contract):
    status: Literal["ok", "reject_concept", "blocked"]
    files: list[str] = Field(default_factory=list)
    layers: int = 0
    local_effects: list[str] = Field(default_factory=list)
    preview_runs: int = 0
    self_check: dict[str, bool] = Field(default_factory=dict)
    addressed_issue_ids: list[str] = Field(default_factory=list)
    notes: str = Field("", max_length=1500)


class Issue(_Contract):
    id: str
    area: Literal[
        "composition",
        "readability",
        "palette",
        "motion",
        "loop",
        "pixel",
        "concept",
        "safety",
        "atmosphere",
        "motion_calm",
        "pixel_integrity",
        "concept_fidelity",
    ]
    severity: Literal["blocking", "major", "minor"]
    description: str
    fix_hint: str = ""


class Critique(_Contract):
    scores: dict[str, int]
    overall: int = Field(ge=1, le=10)
    issues: list[Issue] = Field(default_factory=list)
    verdict: Literal["pass", "revise", "reject"]

    def computed_pass(self, overall_min: int = 7, score_min: int = 5) -> bool:
        """Pass rule computed by the pipeline, never trusted from the model (§10.4)."""
        scores = [int(v) for v in self.scores.values()]
        if not scores or any(not 1 <= v <= 10 for v in scores):
            return False
        blocking = any(i.severity == "blocking" for i in self.issues)
        return self.overall >= overall_min and min(scores) >= score_min and not blocking


class DedupVerdict(_Contract):
    duplicate: bool
    nearest_slug: str | None = None
    reason: str = ""


class Idea(_Contract):
    prompt: str = Field(min_length=8, max_length=300)
    purpose: Literal["sleep", "focus", "relax"]
    dedup_text: str


class IdeaList(_Contract):
    ideas: list[Idea]


__all__ = [
    "SCORE_KEYS",
    "SELF_CHECK_KEYS",
    "AuthorReport",
    "Critique",
    "DedupVerdict",
    "Idea",
    "IdeaList",
    "Issue",
    "PublishPlan",
    "SceneSpec",
]
