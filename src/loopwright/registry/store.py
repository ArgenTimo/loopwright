"""The dedup registry: concepts with their embeddings in SQLite (ARCHITECTURE §13).

Vectors are stored as float32 blobs together with the name of the embedder that produced them.
An entry whose vector comes from another embedder (or has none) is re-encoded from its
``dedup_text`` the next time it is compared, so two embedding spaces are never mixed.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from loopwright.errors import ValidationFailure
from loopwright.registry.embed import HASHING_NAME, Embedder, parse_fields
from loopwright.schema.spec import DEDUP_RE

if TYPE_CHECKING:
    from loopwright.config import Config
    from loopwright.pipeline.db import Database, RegistryRow

Status = Literal["candidate", "approved", "scheduled", "published", "rejected", "external"]
STATUSES: tuple[str, ...] = get_args(Status)

THRESHOLDS: dict[str, tuple[float, float]] = {
    # (reject, review), calibrated on tests/registry/fixtures/pairs.json: duplicates score
    # 0.720..0.988, distinct pairs -0.005..0.885 (tests/registry/test_calibration.py prints them).
    HASHING_NAME: (0.92, 0.70),
}
"""Per-embedder thresholds. Embedders not listed use ``cfg.dedup.reject`` / ``cfg.dedup.review``,
which §16 tunes for MiniLM."""

TUPLE_FIELDS: tuple[str, ...] = ("viewpoint", "setting", "weather", "time")


class InvalidDedupText(ValidationFailure, ValueError):
    """The text is not in the canonical ``dedup_text`` format."""


def thresholds_for(embedder_name: str, cfg: Config | None = None) -> tuple[float, float]:
    """``(reject, review)`` for the embedder."""
    for prefix, pair in THRESHOLDS.items():
        if embedder_name == prefix or embedder_name.startswith(prefix + "-"):
            return pair
    if cfg is None:
        return (0.85, 0.75)
    return (float(cfg.dedup.reject), float(cfg.dedup.review))


def validate_dedup_text(text: str) -> str:
    text = text.strip()
    if not DEDUP_RE.match(text) or parse_fields(text) is None:
        raise InvalidDedupText(
            "dedup_text must match 'purpose=<sleep|focus|relax>; viewpoint=<...>; setting=<...>; "
            "primary_motion=<...>; weather=<...|none>; time=<...>; soundscape=<...>'"
        )
    return text


def _norm(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def tuple_key(dedup_text: str) -> str:
    """Normalised ``viewpoint|setting|weather|time`` (case, punctuation and spacing ignored)."""
    fields = parse_fields(validate_dedup_text(dedup_text))
    assert fields is not None
    return "|".join(_norm(fields[name]) for name in TUPLE_FIELDS)


def slug_from_text(dedup_text: str, prefix: str = "") -> str:
    """Readable slug from the viewpoint and setting of a canonical text."""
    fields = parse_fields(dedup_text) or {}
    base = _norm(f"{fields.get('viewpoint', '')} {fields.get('setting', '')}") or _norm(dedup_text)
    slug = "-".join(base.split())[:60].strip("-") or "concept"
    return f"{prefix}{slug}"


@dataclass(frozen=True)
class Neighbour:
    slug: str
    dedup_text: str
    score: float
    status: str
    job_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _effective_status(row: RegistryRow) -> str:
    """A candidate whose job ended REJECTED no longer blocks anything, even if nobody updated the
    registry row (the runner calls ``mark_job``, this is the safety net)."""
    if row.status == "candidate" and row.job_state == "REJECTED":
        return "rejected"
    return row.status


class Registry:
    def __init__(self, db: Database, embedder: Embedder) -> None:
        self.db = db
        self.embedder = embedder

    # -- writes -----------------------------------------------------------------------------
    def add(
        self,
        slug: str,
        dedup_text: str,
        job_id: str | None = None,
        status: Status = "candidate",
        *,
        published_at: str | None = None,
        video_id: str | None = None,
    ) -> str:
        """Insert (or, for the same job / same external slug, replace) an entry; returns the slug
        actually used — a slug owned by another job gets a numeric suffix."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        text = validate_dedup_text(dedup_text)
        if job_id is not None:  # one entry per job: a re-run replaces the earlier candidate
            for row in self.db.registry_rows(job_id=job_id):
                if row.slug != slug:
                    self.db.registry_delete(row.slug)
        final = self._free_slug(slug, job_id, text)
        vec = self.embedder.encode([text])[0]
        self.db.registry_upsert(
            final,
            text,
            embedding=_to_blob(vec),
            embedder=self.embedder.name,
            status=status,
            tuple_key=tuple_key(text),
            job_id=job_id,
            published_at=published_at,
            video_id=video_id,
        )
        return final

    def _free_slug(self, slug: str, job_id: str | None, text: str) -> str:
        """``slug`` when free or replaceable (same job; or a job-less entry with the same text,
        so `add-external` is idempotent), else the first free ``slug-<n>``."""
        candidate, n = slug, 1
        while True:
            row = self.db.registry_get(candidate)
            if row is None:
                return candidate
            same_owner = row.job_id == job_id
            if same_owner and (job_id is not None or row.dedup_text == text):
                return candidate
            n += 1
            candidate = f"{slug}-{n}"

    def update_status(
        self,
        slug: str,
        status: Status,
        *,
        published_at: str | None = None,
        video_id: str | None = None,
    ) -> bool:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        changed = self.db.registry_set_status(
            status=status, slug=slug, published_at=published_at, video_id=video_id
        )
        return changed > 0

    def update_job_status(self, job_id: str, status: Status, **extra: Any) -> int:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        return self.db.registry_set_status(status=status, job_id=job_id, **extra)

    # -- reads ------------------------------------------------------------------------------
    def entries(
        self, include_rejected: bool = False, exclude_job_id: str | None = None
    ) -> list[RegistryRow]:
        rows = []
        for row in self.db.registry_rows():
            if exclude_job_id is not None and row.job_id == exclude_job_id:
                continue
            row.status = _effective_status(row)
            if row.status == "rejected" and not include_rejected:
                continue
            rows.append(row)
        return rows

    def texts(self) -> list[str]:
        return [r.dedup_text for r in self.entries()]

    def _vectors(self, rows: list[RegistryRow]) -> np.ndarray:
        """Matrix of the rows' vectors in the current embedder's space (re-encoding stale ones)."""
        out: list[np.ndarray | None] = []
        stale: list[int] = []
        for i, row in enumerate(rows):
            vec = None
            if row.embedder == self.embedder.name and row.embedding:
                vec = np.frombuffer(row.embedding, dtype=np.float32)
                if vec.shape != (self.embedder.dim,):
                    vec = None
            if vec is None:
                stale.append(i)
            out.append(vec)
        if stale:
            fresh = self.embedder.encode([rows[i].dedup_text for i in stale])
            for i, vec in zip(stale, fresh, strict=True):
                out[i] = vec
                self.db.registry_set_embedding(rows[i].slug, _to_blob(vec), self.embedder.name)
        return np.stack([v for v in out if v is not None]).astype(np.float32)

    def similar(
        self,
        text: str,
        k: int = 10,
        include_rejected: bool = False,
        *,
        exclude_job_id: str | None = None,
    ) -> list[Neighbour]:
        """Top-``k`` entries by cosine similarity to ``text`` (canonical or free text)."""
        rows = self.entries(include_rejected=include_rejected, exclude_job_id=exclude_job_id)
        if not rows or k <= 0:
            return []
        text = text.strip()
        flat = getattr(self.embedder, "encode_flat", None)
        if parse_fields(text) is None and callable(flat):
            # Free text against canonical entries: the field-aware hashing space would compare
            # the prompt with every field separately; a flat bag of features ranks better.
            query = flat([text])[0]
            scores = flat([r.dedup_text for r in rows]) @ query
        else:
            query = self.embedder.encode([text])[0]
            scores = self._vectors(rows) @ query
        order = sorted(range(len(rows)), key=lambda i: (-float(scores[i]), rows[i].slug))[:k]
        return [
            Neighbour(
                slug=rows[i].slug,
                dedup_text=rows[i].dedup_text,
                score=round(float(scores[i]), 6),
                status=rows[i].status,
                job_id=rows[i].job_id,
            )
            for i in order
        ]

    def exists_tuple(
        self, key: str, include_rejected: bool = False, *, exclude_job_id: str | None = None
    ) -> str | None:
        """Slug of an entry with exactly this tuple key, else ``None`` (truthy = exists)."""
        for row in self.entries(include_rejected=include_rejected, exclude_job_id=exclude_job_id):
            if (row.tuple_key or _safe_tuple_key(row.dedup_text)) == key:
                return row.slug
        return None


def _safe_tuple_key(text: str) -> str | None:
    try:
        return tuple_key(text)
    except InvalidDedupText:
        return None


def _to_blob(vec: np.ndarray) -> bytes:
    return np.ascontiguousarray(vec, dtype=np.float32).tobytes()


__all__ = [
    "STATUSES",
    "THRESHOLDS",
    "TUPLE_FIELDS",
    "InvalidDedupText",
    "Neighbour",
    "Registry",
    "Status",
    "slug_from_text",
    "thresholds_for",
    "tuple_key",
    "validate_dedup_text",
]
