"""``lw ideas``: ask the ``ideator`` role for concepts and keep only those the registry would not
flag (ARCHITECTURE §10.2, §15). No judge calls here: anything at or above the review threshold is
dropped, as is anything that ties on the exact tuple or is too close to an idea already kept.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from loopwright.errors import ContractError
from loopwright.llm.contracts import Idea, IdeaList
from loopwright.log import get_logger
from loopwright.registry.dedup import open_registry
from loopwright.registry.store import (
    InvalidDedupText,
    Registry,
    thresholds_for,
    tuple_key,
    validate_dedup_text,
)

if TYPE_CHECKING:
    from loopwright.config import Config
    from loopwright.paths import Paths
    from loopwright.pipeline.db import Database

log = get_logger(__name__)

MAX_REGISTRY_TEXTS = 200
"""Cap on the registry summary pasted into the ideator prompt (newest entries win)."""

_SEASONS = {
    12: "winter",
    1: "winter",
    2: "late winter",
    3: "early spring",
    4: "spring",
    5: "late spring",
    6: "early summer",
    7: "summer",
    8: "late summer",
    9: "early autumn",
    10: "autumn",
    11: "late autumn",
}


def season_hint(now: datetime | None = None) -> str:
    """Northern-hemisphere season for the current month, e.g. ``"early autumn (September)"``."""
    now = now or datetime.now(UTC)
    return f"{_SEASONS[now.month]} ({now.strftime('%B')})"


@dataclass
class IdeaResult:
    prompt: str
    purpose: str
    dedup_text: str
    kept: bool
    drop_reason: str | None = None
    nearest_slug: str | None = None
    nearest_score: float | None = None
    job_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IdeasReport:
    embedder: str
    review_threshold: float
    requested: int
    kept: list[IdeaResult] = field(default_factory=list)
    dropped: list[IdeaResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "embedder": self.embedder,
            "review_threshold": self.review_threshold,
            "requested": self.requested,
            "kept": [i.to_dict() for i in self.kept],
            "dropped": [i.to_dict() for i in self.dropped],
        }


def filter_ideas(reg: Registry, ideas: list[Idea], review: float) -> IdeasReport:
    """Apply the format check and the similarity rule to ``ideas`` (order preserved)."""
    report = IdeasReport(embedder=reg.embedder.name, review_threshold=review, requested=len(ideas))
    kept_vecs: list[np.ndarray] = []
    kept_keys: set[str] = set()
    for idea in ideas:
        res = IdeaResult(idea.prompt, idea.purpose, idea.dedup_text.strip(), kept=False)
        try:
            text = validate_dedup_text(idea.dedup_text)
        except InvalidDedupText:
            res.drop_reason = "dedup_text is not in the canonical format"
            report.dropped.append(res)
            continue
        if not text.startswith(f"purpose={idea.purpose};"):
            res.drop_reason = "dedup_text purpose differs from the idea's purpose"
            report.dropped.append(res)
            continue
        near = reg.similar(text, k=1)
        if near:
            res.nearest_slug, res.nearest_score = near[0].slug, near[0].score
        key = tuple_key(text)
        vec = reg.embedder.encode([text])[0]
        sibling = max((float(v @ vec) for v in kept_vecs), default=-1.0)
        if near and near[0].score >= review:
            res.drop_reason = f"too close to '{near[0].slug}' ({near[0].score:.3f} >= {review:.2f})"
        elif (twin := reg.exists_tuple(key)) is not None:
            res.drop_reason = f"same (viewpoint, setting, weather, time) as '{twin}'"
            res.nearest_slug = twin
        elif key in kept_keys or sibling >= review:
            res.drop_reason = "too close to another idea in this batch"
        if res.drop_reason:
            report.dropped.append(res)
            continue
        res.kept = True
        kept_vecs.append(vec)
        kept_keys.add(key)
        report.kept.append(res)
    return report


def generate_ideas(
    db: Database,
    cfg: Config,
    paths: Paths,
    *,
    n: int = 10,
    purpose: str | None = None,
    season: str | None = None,
    create: bool = False,
    cancel: threading.Event | None = None,
) -> IdeasReport:
    """Run the ideator (cwd = repo root, Read only), filter, optionally create CREATED jobs.

    Raises the bridge's errors unchanged (``QuotaExceeded``, ``LLMTimeout``, ``ContractError``…).
    """
    from loopwright.llm import bridge, roles

    reg = open_registry(db, cfg)
    _, review = thresholds_for(reg.embedder.name, cfg)
    texts = reg.texts()[-MAX_REGISTRY_TEXTS:]
    call = roles.build_call(
        "ideator",
        job_dir=None,
        cfg=cfg,
        paths=paths,
        registry_texts=texts,
        purpose_hint=purpose,
        season_hint=season if season is not None else season_hint(),
        n=n,
    )
    result = bridge.run(call, cfg=cfg, cancel=cancel, log_dir=paths.data / "llm" / "ideator")
    parsed = result.parsed
    if not isinstance(parsed, IdeaList):
        raise ContractError("ideator returned no IdeaList")
    ideas = list(parsed.ideas)
    if purpose:
        ideas = [i for i in ideas if i.purpose == purpose] or ideas
    report = filter_ideas(reg, ideas, review)
    report.requested = n
    report.kept = report.kept[:n]
    if create:
        from loopwright.pipeline.jobs import create_job

        for item in report.kept:
            job = create_job(
                db,
                item.prompt,
                purpose=item.purpose,
                paths=paths,
                extra_input={"source": "ideator", "idea_dedup_text": item.dedup_text},
            )
            item.job_id = job.id
    log.info(
        "ideator: %d returned, %d kept, %d dropped",
        len(ideas),
        len(report.kept),
        len(report.dropped),
    )
    return report


__all__ = [
    "MAX_REGISTRY_TEXTS",
    "IdeaResult",
    "IdeasReport",
    "filter_ideas",
    "generate_ideas",
    "season_hint",
]
