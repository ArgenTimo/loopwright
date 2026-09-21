"""DEDUP decision for a candidate spec (ARCHITECTURE §13) and the registry hooks the pipeline
stages call.

Decision order (cheapest first; the job's own registry entry is never a neighbour):

1. cosine ≥ reject to any non-rejected entry → rejected;
2. the tuple ``(viewpoint, setting, weather, time)`` equals an entry's → rejected;
3. review ≤ cosine < reject → ``dedup_judge`` with the top-5 neighbours; ``duplicate`` → rejected;
4. otherwise the candidate is registered (status ``candidate``) so later jobs see it.
"""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from loopwright.log import get_logger
from loopwright.registry.embed import Embedder, get_embedder
from loopwright.registry.judge import JUDGE_TOP_K, judge
from loopwright.registry.store import Registry, Status, thresholds_for, tuple_key

if TYPE_CHECKING:
    from loopwright.config import Config
    from loopwright.pipeline.context import RunContext
    from loopwright.pipeline.db import Database
    from loopwright.schema.spec import SceneSpec

log = get_logger(__name__)

_embedders: dict[str, Embedder] = {}
_embedders_lock = threading.Lock()


class NeighbourInfo(BaseModel):
    slug: str
    dedup_text: str
    score: float
    status: str
    job_id: str | None = None


class DedupDecision(BaseModel):
    rejected: bool
    reason: str = ""
    nearest_slug: str | None = None
    score: float | None = None
    judged: bool = False
    neighbours: list[NeighbourInfo] = Field(default_factory=list)
    rule: str = "pass"  # pass | score | tuple | judge
    embedder: str = ""
    reject_threshold: float | None = None
    review_threshold: float | None = None
    registered_slug: str | None = None


def cached_embedder(cfg: Config) -> Embedder:
    """One embedder per *resolved* model per process (loading a real model takes seconds).

    The key includes ``LW_DEDUP_MODEL``, which overrides the config: keying on the config alone
    handed back whichever embedder happened to be cached first, so a process that had already
    loaded MiniLM kept using it even when asked for the fallback.
    """
    key = os.environ.get("LW_DEDUP_MODEL") or cfg.dedup.model
    with _embedders_lock:
        emb = _embedders.get(key)
        if emb is None:
            emb = _embedders[key] = get_embedder(cfg)
        return emb


def open_registry(db: Database, cfg: Config) -> Registry:
    return Registry(db, cached_embedder(cfg))


def check_candidate(ctx: RunContext, spec: SceneSpec) -> DedupDecision:
    reg = open_registry(ctx.db, ctx.cfg)
    reject_t, review_t = thresholds_for(reg.embedder.name, ctx.cfg)
    text = spec.dedup_text
    near = reg.similar(text, k=10, exclude_job_id=ctx.job_id)
    base: dict[str, Any] = {
        "neighbours": [NeighbourInfo(**nb.to_dict()) for nb in near[:JUDGE_TOP_K]],
        "embedder": reg.embedder.name,
        "reject_threshold": reject_t,
        "review_threshold": review_t,
        "nearest_slug": near[0].slug if near else None,
        "score": near[0].score if near else None,
    }

    if near and near[0].score >= reject_t:
        return DedupDecision(
            rejected=True,
            rule="score",
            reason=f"cosine {near[0].score:.3f} >= {reject_t:.2f} to '{near[0].slug}'",
            **base,
        )

    twin = reg.exists_tuple(tuple_key(text), exclude_job_id=ctx.job_id)
    if twin is not None:
        twin_score = next((nb.score for nb in near if nb.slug == twin), None)
        return DedupDecision(
            rejected=True,
            rule="tuple",
            reason=f"same (viewpoint, setting, weather, time) as '{twin}'",
            **{**base, "nearest_slug": twin, "score": twin_score},
        )

    if near and near[0].score >= review_t:
        ctx.check_cancel()
        verdict = judge(ctx, text, near)
        if verdict.duplicate:
            slug = verdict.nearest_slug or near[0].slug
            return DedupDecision(
                rejected=True,
                judged=True,
                rule="judge",
                reason=f"dedup_judge: duplicate of '{slug}' — {verdict.reason}"[:600],
                **{
                    **base,
                    "nearest_slug": slug,
                    "score": next((nb.score for nb in near if nb.slug == slug), near[0].score),
                },
            )
        registered = reg.add(spec.slug, text, job_id=ctx.job_id, status="candidate")
        return DedupDecision(
            rejected=False,
            judged=True,
            reason=f"dedup_judge: distinct — {verdict.reason}"[:600],
            registered_slug=registered,
            **base,
        )

    registered = reg.add(spec.slug, text, job_id=ctx.job_id, status="candidate")
    return DedupDecision(rejected=False, registered_slug=registered, **base)


def mark_job(ctx_or_db: RunContext | Database, job_id: str, status: Status) -> int:
    """Set the registry status of the job's entry (``rejected`` when the job ends REJECTED,
    ``approved`` / ``scheduled`` / ``published`` as it moves on). Returns rows changed; a job with
    no entry (rejected before or at DEDUP) is a no-op. Needs no embedder."""
    from loopwright.pipeline.db import Database
    from loopwright.registry.store import STATUSES

    db = ctx_or_db if isinstance(ctx_or_db, Database) else ctx_or_db.db

    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    return int(db.registry_set_status(status=status, job_id=job_id))


def nearest_for_prompt(ctx: RunContext, prompt: str) -> list[dict[str, Any]]:
    """Top-5 registry entries for a raw user prompt (SPEC stage → ``spec_writer`` neighbours)."""
    reg = open_registry(ctx.db, ctx.cfg)
    return [
        {"slug": nb.slug, "dedup_text": nb.dedup_text, "score": nb.score}
        for nb in reg.similar(prompt, k=5, exclude_job_id=ctx.job_id)
    ]


__all__ = [
    "DedupDecision",
    "NeighbourInfo",
    "cached_embedder",
    "check_candidate",
    "mark_job",
    "nearest_for_prompt",
    "open_registry",
]
