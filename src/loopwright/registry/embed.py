"""Text embedders for the dedup registry (ARCHITECTURE §13).

Two implementations of one protocol:

* ``SentenceTransformerEmbedder`` — the model named in ``cfg.dedup.model``; used when the optional
  ``dedup`` extra (``sentence-transformers``) is installed and the model loads.
* ``HashingEmbedder`` — deterministic, dependency-free fallback. It understands the canonical
  ``dedup_text`` and encodes every field into its own block, scaled by the field's weight, so the
  cosine of two canonical texts is the weighted mean of their per-field cosines. "Same viewpoint +
  same setting" therefore dominates, and a changed purpose barely matters (§3.4 does not count
  purpose as a distinctness axis).

Every embedder has a ``name``. The registry stores it next to each vector and never compares
vectors that come from different embedders.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import math
import os
import re
from collections import Counter
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from loopwright.log import get_logger

if TYPE_CHECKING:
    from loopwright.config import Config

log = get_logger(__name__)

Vectors = NDArray[np.float32]

FIELDS: tuple[str, ...] = (
    "purpose",
    "viewpoint",
    "setting",
    "primary_motion",
    "weather",
    "time",
    "soundscape",
)
FIELD_WEIGHTS: dict[str, float] = {
    "viewpoint": 3.0,
    "setting": 3.0,
    "primary_motion": 2.0,
    "weather": 1.0,
    "time": 1.0,
    "soundscape": 2.0,
    "purpose": 0.5,
}
HASHING_NAME = "hashing-v1"
"""Bump the suffix whenever tokenisation, weights or hashing change: stored vectors are re-encoded
lazily when the name differs."""

_FIELD_RE = re.compile(
    r"^\s*purpose=(?P<purpose>[^;]+);\s*viewpoint=(?P<viewpoint>[^;]+);\s*setting=(?P<setting>[^;]+);"
    r"\s*primary_motion=(?P<primary_motion>[^;]+);\s*weather=(?P<weather>[^;]+);"
    r"\s*time=(?P<time>[^;]+);\s*soundscape=(?P<soundscape>[^;]+?)\s*$"
)
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "and",
        "or",
        "in",
        "on",
        "at",
        "to",
        "by",
        "for",
        "from",
        "with",
        "into",
        "over",
        "under",
        "through",
        "across",
        "behind",
        "beyond",
        "above",
        "below",
        "near",
        "is",
        "are",
        "its",
        "it",
        "as",
    ]
)
_WORD_RE = re.compile(r"[a-z0-9]+")


def parse_fields(text: str) -> dict[str, str] | None:
    """Fields of a canonical ``dedup_text`` (values stripped), or ``None`` for free text."""
    m = _FIELD_RE.match(text)
    if m is None:
        return None
    return {k: v.strip() for k, v in m.groupdict().items()}


def normalise_text(text: str) -> list[str]:
    """Lower-case word tokens without stopwords (order kept)."""
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]


_KEY_RE = re.compile(r"\b(?:purpose|viewpoint|setting|primary_motion|weather|time|soundscape)=")


def _strip_keys(text: str) -> str:
    """Canonical text without its field keys (they would match every entry alike)."""
    return _KEY_RE.sub(" ", text) if parse_fields(text) is not None else text


@runtime_checkable
class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode(self, texts: list[str]) -> Vectors:
        """``(len(texts), dim)`` float32, every row L2-normalised."""
        ...


# ------------------------------------------------------------------------------------ hashing
class HashingEmbedder:
    """Signed feature hashing of word uni/bigrams and character 3–5-grams, per field.

    ``dim`` is the size of ONE field block; the output has ``7 * dim`` columns (attribute
    ``dim`` holds the output size, ``block_dim`` the block size). Free text (not canonical) is
    encoded once and copied into every block, so it can still be ranked against canonical entries.
    """

    UNIGRAM_W = 1.0
    BIGRAM_W = 0.6
    CHARGRAM_W = 0.25

    def __init__(self, dim: int = 512) -> None:
        if dim < 16:
            raise ValueError("block dim must be >= 16")
        self.block_dim = int(dim)
        self.dim = self.block_dim * len(FIELDS)
        self.name = HASHING_NAME if dim == 512 else f"{HASHING_NAME}-{dim}"
        self._cache: dict[str, tuple[int, float]] = {}

    # -- features ---------------------------------------------------------------------------
    @classmethod
    def _features(cls, text: str) -> dict[str, float]:
        words = normalise_text(text)
        counts: Counter[str] = Counter()
        kind_w: dict[str, float] = {}
        for w in words:
            key = f"w:{w}"
            counts[key] += 1
            kind_w[key] = cls.UNIGRAM_W
        for a, b in itertools.pairwise(words):
            key = f"b:{a} {b}"
            counts[key] += 1
            kind_w[key] = cls.BIGRAM_W
        for w in words:
            padded = f"^{w}$"
            for n in (3, 4, 5):
                for i in range(len(padded) - n + 1):
                    key = f"c:{padded[i : i + n]}"
                    counts[key] += 1
                    kind_w[key] = cls.CHARGRAM_W
        return {k: kind_w[k] * (1.0 + math.log(c)) for k, c in counts.items()}

    def _bucket(self, feature: str) -> tuple[int, float]:
        hit = self._cache.get(feature)
        if hit is None:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            hit = ((value >> 1) % self.block_dim, 1.0 if value & 1 else -1.0)
            if len(self._cache) < 200_000:
                self._cache[feature] = hit
        return hit

    def _block(self, text: str) -> NDArray[np.float64]:
        vec = np.zeros(self.block_dim, dtype=np.float64)
        for feature, weight in self._features(text).items():
            idx, sign = self._bucket(feature)
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    # -- API ----------------------------------------------------------------------------------
    def encode_one(self, text: str) -> Vectors:
        fields = parse_fields(text)
        out = np.zeros(self.dim, dtype=np.float64)
        shared = self._block(text) if fields is None else None
        for i, name in enumerate(FIELDS):
            block = shared if fields is None else self._block(fields[name])
            assert block is not None
            out[i * self.block_dim : (i + 1) * self.block_dim] = block * math.sqrt(
                FIELD_WEIGHTS[name]
            )
        norm = float(np.linalg.norm(out))
        if norm > 0:
            out /= norm
        return out.astype(np.float32)

    def encode(self, texts: list[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode_one(t) for t in texts]).astype(np.float32)

    def encode_flat(self, texts: list[str]) -> Vectors:
        """Field-blind bag-of-features vectors (``(n, block_dim)``), for ranking canonical entries
        against a free-text query such as a user prompt. Never stored."""
        if not texts:
            return np.zeros((0, self.block_dim), dtype=np.float32)
        return np.stack([self._block(_strip_keys(t)) for t in texts]).astype(np.float32)


# ----------------------------------------------------------------------- sentence-transformers
class SentenceTransformerEmbedder:
    """``sentence-transformers`` model, imported and loaded on first use."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.name = f"st:{model_name}"
        self._model: Any = None
        self._dim: int | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        import sentence_transformers  # type: ignore[import-not-found,unused-ignore]

        SentenceTransformer = sentence_transformers.SentenceTransformer

        self._model = SentenceTransformer(self.model_name, device="cpu")
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        self.load()
        assert self._dim is not None
        return self._dim

    def encode(self, texts: list[str]) -> Vectors:
        self.load()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        raw = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        vecs = np.asarray(raw, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return (vecs / np.where(norms > 0, norms, 1.0)).astype(np.float32)


def sentence_transformers_available() -> bool:
    try:
        return importlib.util.find_spec("sentence_transformers") is not None
    except (ImportError, ValueError):
        return False


_HASHING_ALIASES = frozenset({"hashing", "hash", HASHING_NAME})


def get_embedder(cfg: Config | None = None) -> Embedder:
    """The configured sentence-transformers model when it is installed and loads, otherwise the
    hashing fallback.

    ``[dedup] model = "hashing"`` forces the fallback, and ``LW_DEDUP_MODEL`` overrides the config
    (tests pin themselves to the embedder their thresholds were calibrated for, and it lets anyone
    reproduce the fallback's behaviour without editing ``loopwright.toml``).
    """
    env = os.environ.get("LW_DEDUP_MODEL")
    model = env or (
        cfg.dedup.model if cfg is not None else "sentence-transformers/all-MiniLM-L6-v2"
    )
    if model.strip().lower() in _HASHING_ALIASES:
        log.info("dedup embedder: %s (configured)", HASHING_NAME)
        return HashingEmbedder()
    if sentence_transformers_available():
        st = SentenceTransformerEmbedder(model)
        try:
            st.load()
        except Exception as e:  # missing weights, no network, broken torch: fall back, loudly
            log.warning(
                "dedup embedder: cannot load %s (%s: %s); falling back to %s",
                model,
                type(e).__name__,
                e,
                HASHING_NAME,
            )
        else:
            log.info("dedup embedder: %s", st.name)
            return st
    else:
        log.info(
            "dedup embedder: %s (sentence-transformers not installed; `uv sync --extra dedup`)",
            HASHING_NAME,
        )
    return HashingEmbedder()


__all__ = [
    "FIELDS",
    "FIELD_WEIGHTS",
    "HASHING_NAME",
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "Vectors",
    "get_embedder",
    "normalise_text",
    "parse_fields",
    "sentence_transformers_available",
]
