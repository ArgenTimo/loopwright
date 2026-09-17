"""Asset library (ARCHITECTURE §8.3).

``assets/audio/manifest.jsonl`` holds one JSON row per fetched recording; the built-in
procedural assets (:mod:`loopwright.audio.procedural`) are always present and never written to
disk. ``AssetLibrary.query`` returns an :class:`AssetPool` — an ordered list of
:class:`AssetInfo` that can ``load`` mono float32 samples (cached per process) and remembers which
ids it actually served (``used_assets``) for the QC asset-license rule.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from loopwright.audio.procedural import PROCEDURAL, PROCEDURAL_BY_ID, render_procedural
from loopwright.paths import get_paths

Mono = NDArray[np.float32]
AssetStatus = Literal["approved", "pending"]
Loader = Callable[[str, int], Mono]

MANIFEST_NAME = "manifest.jsonl"


class AssetPoolEmpty(LookupError):
    """``query`` matched nothing. ``suggestions`` lists the nearest tags in the library."""

    def __init__(self, tags: list[str], suggestions: list[str]) -> None:
        self.tags = list(tags)
        self.suggestions = list(suggestions)
        hint = f"; nearest tags: {', '.join(suggestions)}" if suggestions else ""
        super().__init__(f"no asset matches tags {self.tags}{hint}")


@dataclass(frozen=True)
class AssetInfo:
    """One manifest row (§8.3) plus ``status``."""

    id: str
    file: str
    tags: tuple[str, ...]
    duration_s: float
    sr: int
    channels: int
    license: str = "CC0"
    source: str = "freesound"
    source_url: str = ""
    author: str = ""
    freesound_id: int | None = None
    loudness_lufs: float | None = None
    added_at: str = ""
    status: AssetStatus = "pending"

    @property
    def is_procedural(self) -> bool:
        return self.source == "procedural"

    def to_row(self) -> dict[str, object]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> AssetInfo:
        try:
            fs_id = row.get("freesound_id")
            lufs = row.get("loudness_lufs")
            return cls(
                id=str(row["id"]),
                file=str(row.get("file", "")),
                tags=_norm_tags(row.get("tags", [])),
                duration_s=float(row["duration_s"]),
                sr=int(row["sr"]),
                channels=int(row["channels"]),
                license=str(row.get("license", "CC0")),
                source=str(row.get("source", "freesound")),
                source_url=str(row.get("source_url", "")),
                author=str(row.get("author", "")),
                freesound_id=int(fs_id) if fs_id is not None else None,
                loudness_lufs=float(lufs) if lufs is not None else None,
                added_at=str(row.get("added_at", "")),
                status="pending" if row.get("status") == "pending" else "approved",
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"malformed manifest row {row!r}: {e}") from e


def _norm_tags(tags: Iterable[object]) -> tuple[str, ...]:
    seen: list[str] = []
    for t in tags:
        s = str(t).strip().lower()
        if s and s not in seen:
            seen.append(s)
    return tuple(seen)


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def procedural_infos() -> list[AssetInfo]:
    return [
        AssetInfo(
            id=p.asset_id,
            file="",
            tags=p.tags,
            duration_s=p.duration_s,
            sr=48_000,
            channels=1,
            license="CC0",
            source="procedural",
            source_url="",
            author="loopwright",
            freesound_id=None,
            loudness_lufs=-23.0,
            added_at="",
            status="approved",
        )
        for p in PROCEDURAL
    ]


class AssetPool:
    """Ordered, non-empty list of assets returned by ``AssetLibrary.query``.

    ``load(asset_id, sr)`` delegates to the library's per-process cache and records the id in
    ``used_assets()`` (first-use order) so QC can check licenses/approval of what actually played.
    """

    def __init__(
        self, infos: Iterable[AssetInfo], loader: Loader, tags: Iterable[str] = ()
    ) -> None:
        self._infos = list(infos)
        if not self._infos:
            raise ValueError("AssetPool cannot be empty")
        self._by_id = {i.id: i for i in self._infos}
        if len(self._by_id) != len(self._infos):
            raise ValueError("duplicate asset ids in pool")
        self._loader = loader
        self.tags = tuple(tags)
        self._used: dict[str, AssetInfo] = {}

    def __len__(self) -> int:
        return len(self._infos)

    def __iter__(self) -> Iterator[AssetInfo]:
        return iter(self._infos)

    def __getitem__(self, i: int) -> AssetInfo:
        return self._infos[i]

    @property
    def infos(self) -> list[AssetInfo]:
        return list(self._infos)

    @property
    def ids(self) -> list[str]:
        return [i.id for i in self._infos]

    def info(self, asset_id: str) -> AssetInfo:
        return self._by_id[asset_id]

    def load(self, asset_id: str, sr: int) -> Mono:
        info = self._by_id[asset_id]  # KeyError for foreign ids: pools only serve their members
        x = self._loader(asset_id, int(sr))
        self._used.setdefault(asset_id, info)
        return x

    def used_assets(self) -> list[AssetInfo]:
        return list(self._used.values())

    def describe(self) -> dict[str, object]:
        return {"tags": list(self.tags), "assets": self.ids}


class AssetLibrary:
    """Manifest + built-in procedural assets. ``root`` is the ``assets/audio`` directory."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else get_paths().assets_audio
        self.manifest_path = self.root / MANIFEST_NAME
        self._cache: dict[tuple[str, int], Mono] = {}
        self._rows: list[AssetInfo] = []
        self.reload()

    # ------------------------------------------------------------------ manifest persistence
    def reload(self) -> None:
        rows: list[AssetInfo] = []
        if self.manifest_path.is_file():
            with self.manifest_path.open(encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(AssetInfo.from_row(json.loads(line)))
                    except (json.JSONDecodeError, ValueError) as e:
                        raise ValueError(f"{self.manifest_path}:{line_no}: {e}") from e
        self._rows = rows
        self._infos: dict[str, AssetInfo] = {i.id: i for i in procedural_infos()}
        for r in rows:
            self._infos[r.id] = r  # a later row overrides an earlier one (append-only updates)

    @property
    def infos(self) -> list[AssetInfo]:
        return list(self._infos.values())

    @property
    def ids(self) -> list[str]:
        return list(self._infos)

    def get(self, asset_id: str) -> AssetInfo | None:
        return self._infos.get(asset_id)

    def __contains__(self, asset_id: str) -> bool:
        return asset_id in self._infos

    def has_freesound_id(self, fs_id: int) -> bool:
        return any(i.freesound_id == fs_id for i in self._infos.values())

    @property
    def tag_set(self) -> set[str]:
        return {t for i in self._infos.values() for t in i.tags}

    def add(self, info: AssetInfo) -> AssetInfo:
        """Append one manifest row (single ``write`` + fsync so a reader never sees half a line)."""
        if info.is_procedural or info.id in PROCEDURAL_BY_ID:
            raise ValueError("procedural assets are built in and never written to the manifest")
        if info.id in self._infos:
            raise ValueError(f"asset {info.id!r} already in the library")
        if not info.added_at:
            info = replace(info, added_at=utc_now_iso())
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps(info.to_row(), ensure_ascii=False) + "\n"
        fd = os.open(self.manifest_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        self._rows.append(info)
        self._infos[info.id] = info
        return info

    def approve(self, asset_id: str) -> AssetInfo:
        """Mark a pending asset approved (rewrites the manifest atomically)."""
        info = self._infos.get(asset_id)
        if info is None:
            raise KeyError(asset_id)
        if info.is_procedural:
            return info
        if info.status == "approved":
            return info
        approved = replace(info, status="approved")
        self._rows = [approved if r.id == asset_id else r for r in self._rows]
        self._infos[asset_id] = approved
        from loopwright.pipeline.jobs import write_atomic

        write_atomic(
            self.manifest_path,
            "".join(json.dumps(r.to_row(), ensure_ascii=False) + "\n" for r in self._rows),
        )
        return approved

    # ----------------------------------------------------------------------------- queries
    def query(
        self,
        tags: Iterable[str],
        min_duration_s: float = 0.0,
        max_duration_s: float | None = None,
        license: str | None = "CC0",
        k: int | None = None,
        include_pending: bool = True,
    ) -> AssetPool:
        """ANY-of tag match ranked by overlap count (desc) then id (asc); empty → AssetPoolEmpty."""
        want = _norm_tags(tags)
        if not want:
            raise ValueError("query needs at least one tag")
        scored: list[tuple[int, str, AssetInfo]] = []
        for info in self._infos.values():
            if license is not None and info.license != license:
                continue
            if not include_pending and info.status == "pending":
                continue
            if info.duration_s < min_duration_s:
                continue
            if max_duration_s is not None and info.duration_s > max_duration_s:
                continue
            overlap = len(set(want) & set(info.tags))
            if overlap:
                scored.append((-overlap, info.id, info))
        scored.sort(key=lambda s: (s[0], s[1]))
        if not scored:
            raise AssetPoolEmpty(list(want), self.suggest_tags(want))
        chosen = [s[2] for s in scored]
        if k is not None:
            chosen = chosen[: max(int(k), 1)]
        return AssetPool(chosen, self.load, want)

    def suggest_tags(self, tags: Iterable[str], n: int = 5) -> list[str]:
        """Nearest library tags by Jaccard over character trigrams (typos, plurals, near-synonyms)."""
        want = _norm_tags(tags)
        cands = sorted(self.tag_set - set(want))
        if not cands:
            return []
        scored = [(max(_jaccard(w, c) for w in want), c) for c in cands]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [c for score, c in scored[:n] if score > 0.0]

    def search(self, text: str) -> list[AssetInfo]:
        """Local free-text search for ``lw assets search``: ranks by matching words in id/tags."""
        words = _norm_tags(text.replace(",", " ").replace(":", " ").split())
        if not words:
            return self.infos
        hits: list[tuple[int, str, AssetInfo]] = []
        for info in self._infos.values():
            hay = {*info.tags, *info.id.lower().replace("proc:", "").split("_"), info.id.lower()}
            score = sum(1 for w in words if w in hay) + sum(
                1 for w in words for h in hay if w != h and (w in h or h in w)
            )
            if score:
                hits.append((-score, info.id, info))
        hits.sort(key=lambda s: (s[0], s[1]))
        return [h[2] for h in hits]

    # ------------------------------------------------------------------------------- samples
    def load(self, asset_id: str, sr: int) -> Mono:
        """Mono float32 at ``sr`` (resampled with ``resample_poly`` when the file rate differs)."""
        key = (asset_id, int(sr))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        info = self._infos.get(asset_id)
        if info is None:
            raise KeyError(asset_id)
        if info.is_procedural:
            x = render_procedural(asset_id, sr)
        else:
            x = _read_mono(self.root / info.file, sr)
        x.setflags(write=False)
        self._cache[key] = x
        return x


def _read_mono(path: Path, sr: int) -> Mono:
    import soundfile as sf
    from scipy import signal

    data, file_sr = sf.read(path, dtype="float32", always_2d=True)
    mono = np.asarray(data, dtype=np.float64).mean(axis=1)
    if int(file_sr) != int(sr):
        g = math.gcd(int(sr), int(file_sr))
        mono = np.asarray(signal.resample_poly(mono, sr // g, int(file_sr) // g), dtype=np.float64)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _trigrams(s: str) -> set[str]:
    s = f"  {s} "
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _jaccard(a: str, b: str) -> float:
    ta, tb = _trigrams(a), _trigrams(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0
