"""Machine-readable check reports (ARCHITECTURE §8.5, §12): ``reports/check.json`` and
``reports/audio_qc.json`` share this shape.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from loopwright import ENGINE_API_VERSION

Scalar = float | int | str | None
ReportKind = Literal["visual", "audio"]


class CheckItem(BaseModel):
    """One check result. ``passed`` is the gate; ``warning`` flags advisory items."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    passed: bool
    warning: bool = False
    value: Scalar = None
    threshold: Scalar = None
    details: dict[str, Any] = Field(default_factory=dict)
    fix_hint: str | None = None
    duration_s: float = 0.0


class CheckReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ReportKind
    passed: bool
    checks: list[CheckItem]
    engine_api_version: str
    git_sha: str | None
    created_at: str
    job_id: str | None
    summary: str

    @classmethod
    def build(
        cls,
        kind: ReportKind,
        checks: Iterable[CheckItem],
        job_id: str | None = None,
        git_sha: str | None = None,
    ) -> CheckReport:
        items = list(checks)
        failed = [c.id for c in items if not c.passed]
        warned = [c.id for c in items if c.passed and c.warning]
        summary = f"{len(items) - len(failed)}/{len(items)} passed"
        if failed:
            summary += f"; failed: {', '.join(failed)}"
        if warned:
            summary += f"; warnings: {', '.join(warned)}"
        return cls(
            kind=kind,
            passed=not failed,
            checks=items,
            engine_api_version=ENGINE_API_VERSION,
            git_sha=git_sha,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            job_id=job_id,
            summary=summary,
        )

    def failed_ids(self) -> list[str]:
        return [c.id for c in self.checks if not c.passed]

    def warning_ids(self) -> list[str]:
        return [c.id for c in self.checks if c.warning]

    def get(self, check_id: str) -> CheckItem:
        for c in self.checks:
            if c.id == check_id:
                return c
        raise KeyError(check_id)
