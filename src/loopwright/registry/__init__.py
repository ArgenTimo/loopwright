"""Dedup registry (ARCHITECTURE §13): embeddings, the SQLite-backed store, the DEDUP decision and
the ideator front end. Heavy imports are deferred: importing this package pulls in numpy only."""

from __future__ import annotations

from loopwright.registry.dedup import (
    DedupDecision,
    check_candidate,
    mark_job,
    nearest_for_prompt,
    open_registry,
)
from loopwright.registry.embed import Embedder, HashingEmbedder, get_embedder
from loopwright.registry.store import (
    THRESHOLDS,
    InvalidDedupText,
    Neighbour,
    Registry,
    thresholds_for,
    tuple_key,
)

__all__ = [
    "THRESHOLDS",
    "DedupDecision",
    "Embedder",
    "HashingEmbedder",
    "InvalidDedupText",
    "Neighbour",
    "Registry",
    "check_candidate",
    "get_embedder",
    "mark_job",
    "nearest_for_prompt",
    "open_registry",
    "thresholds_for",
    "tuple_key",
]
