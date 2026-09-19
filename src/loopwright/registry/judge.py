"""The ``dedup_judge`` LLM call for candidates in the review band (ARCHITECTURE §10.2, §13)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loopwright.errors import ContractError
from loopwright.llm.contracts import DedupVerdict
from loopwright.registry.store import Neighbour

if TYPE_CHECKING:
    from loopwright.pipeline.context import RunContext

JUDGE_TOP_K = 5


def judge(ctx: RunContext, candidate: str, neighbours: list[Neighbour]) -> DedupVerdict:
    """Ask the tool-less ``dedup_judge`` role. With no neighbours the answer is known without a
    call. A ``nearest_slug`` the model invented (not among the neighbours) is replaced by the
    top neighbour so the rejection reason always names a real entry."""
    top = neighbours[:JUDGE_TOP_K]
    if not top:
        return DedupVerdict(duplicate=False, nearest_slug=None, reason="registry has no neighbours")
    from loopwright.pipeline.stages.common import call_role

    result = call_role(
        ctx, "dedup_judge", candidate=candidate, neighbours=[nb.to_dict() for nb in top]
    )
    verdict = result.parsed
    if not isinstance(verdict, DedupVerdict):
        raise ContractError("dedup_judge returned no DedupVerdict")
    if verdict.nearest_slug not in {nb.slug for nb in top}:
        verdict = verdict.model_copy(update={"nearest_slug": top[0].slug})
    return verdict


__all__ = ["JUDGE_TOP_K", "judge"]
