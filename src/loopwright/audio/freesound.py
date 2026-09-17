"""Freesound API v2 client and the ``lw assets fetch`` path (ARCHITECTURE §8.3, external-integrations skill).

Only CC0 sounds are ever fetched: the search carries ``license:"Creative Commons 0"`` AND every
result's ``license`` field is re-checked before download. HTTP goes through the tiny
:class:`HttpLike` protocol so tests inject a fake with recorded-shape fixtures; the real
implementation (:class:`HttpxHttp`) uses ``httpx`` with a timeout on every call.

Errors: ``CredentialInvalid`` (missing key, 401/403 — never retried), ``RateLimited(retry_after)``
(429), ``UpstreamError`` (5xx/timeouts after the retry budget), ``ContractError`` (unexpected
response shape). Search responses are cached under ``cache_dir`` for 24 h to spare quota.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from loopwright.audio.assets import AssetInfo, AssetLibrary, _norm_tags, utc_now_iso
from loopwright.errors import ContractError, CredentialInvalid, RateLimited, UpstreamError

log = logging.getLogger("loopwright.freesound")

API_BASE = "https://freesound.org/apiv2"
SEARCH_URL = f"{API_BASE}/search/text/"
CC0_FILTER = 'license:"Creative Commons 0"'
CC0_LICENSE_URLS = (
    "http://creativecommons.org/publicdomain/zero/1.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
)
FIELDS = "id,name,tags,license,duration,previews,username,url"
API_KEY_ENV = "FREESOUND_API_KEY"
CACHE_TTL_S = 24 * 3600.0
PREVIEW_PREFERENCE = ("preview-hq-ogg", "preview-hq-mp3", "preview-lq-ogg", "preview-lq-mp3")
TARGET_LUFS = -23.0
TARGET_SR = 48_000

Headers = dict[str, str]
HttpResponse = tuple[int, Headers, bytes]


class HttpLike(Protocol):
    def get(
        self, url: str, params: dict[str, str] | None, headers: Headers | None
    ) -> HttpResponse: ...


class HttpxHttp:
    """Default transport: ``httpx`` with a hard timeout per call."""

    def __init__(self, timeout_s: float = 30.0) -> None:
        self.timeout_s = float(timeout_s)

    def get(self, url: str, params: dict[str, str] | None, headers: Headers | None) -> HttpResponse:
        import httpx

        try:
            r = httpx.get(
                url, params=params, headers=headers, timeout=self.timeout_s, follow_redirects=True
            )
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timeout after {self.timeout_s}s: GET {_shape(url)}") from e
        except httpx.HTTPError as e:
            raise UpstreamError(f"transport error: GET {_shape(url)}: {type(e).__name__}") from e
        return r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content


@dataclass(frozen=True)
class FsResult:
    id: int
    name: str
    tags: tuple[str, ...]
    license: str
    duration: float
    previews: dict[str, str] = field(default_factory=dict)
    username: str = ""
    url: str = ""

    @property
    def is_cc0(self) -> bool:
        return is_cc0(self.license)

    def preview_url(self) -> str:
        for key in PREVIEW_PREFERENCE:
            if self.previews.get(key):
                return self.previews[key]
        raise ContractError(f"freesound result {self.id} has no preview url")


def is_cc0(license_value: str) -> bool:
    v = license_value.strip().lower()
    return v in CC0_LICENSE_URLS or v in {"creative commons 0", "cc0", "cc0 1.0"}


def _shape(url: str) -> str:
    """Endpoint shape for logs: never query strings, never credentials."""
    return url.split("?", 1)[0]


def _parse_result(raw: object) -> FsResult:
    if not isinstance(raw, dict):
        raise ContractError(f"freesound result is not an object: {type(raw).__name__}")
    try:
        previews = raw.get("previews") or {}
        if not isinstance(previews, dict):
            raise ContractError("previews is not an object")
        return FsResult(
            id=int(raw["id"]),
            name=str(raw.get("name", "")),
            tags=_norm_tags(raw.get("tags") or []),
            license=str(raw["license"]),
            duration=float(raw["duration"]),
            previews={str(k): str(v) for k, v in previews.items()},
            username=str(raw.get("username", "")),
            url=str(raw.get("url", "")),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ContractError(f"freesound result missing/invalid field: {e}") from e


class FreesoundClient:
    def __init__(
        self,
        api_key: str | None,
        http: HttpLike | None = None,
        cache_dir: Path | None = None,
        *,
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.api_key = api_key or None
        self.http: HttpLike = http if http is not None else HttpxHttp()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.retries = max(1, int(retries))
        self._sleep = sleep
        self._clock = clock

    @classmethod
    def from_env(cls, env_var: str = API_KEY_ENV, **kw: Any) -> FreesoundClient:
        return cls(os.environ.get(env_var), **kw)

    # ------------------------------------------------------------------------------ HTTP core
    def _auth_headers(self) -> Headers:
        if not self.api_key:
            raise CredentialInvalid(f"{API_KEY_ENV} is not set")
        return {"Authorization": f"Token {self.api_key}"}

    def _get(
        self, url: str, params: dict[str, str] | None, headers: Headers | None
    ) -> HttpResponse:
        """GET with the retry budget: 5xx/timeouts retried with backoff; 401/403/429 never."""
        last: str = ""
        for attempt in range(self.retries):
            t0 = self._clock()
            try:
                status, hdrs, body = self.http.get(url, params, headers)
            except UpstreamError as e:
                last = str(e)
                log.warning("GET %s attempt %d failed: %s", _shape(url), attempt + 1, last)
                if attempt + 1 < self.retries:
                    self._sleep(0.5 * 2**attempt)
                continue
            log.info("GET %s -> %d (%.0f ms)", _shape(url), status, (self._clock() - t0) * 1000.0)
            if status in (401, 403):
                raise CredentialInvalid(f"freesound rejected the API key (HTTP {status})")
            if status == 429:
                raise RateLimited("freesound rate limit", retry_after=_retry_after(hdrs))
            if status >= 500:
                last = f"HTTP {status}"
                if attempt + 1 < self.retries:
                    self._sleep(0.5 * 2**attempt)
                continue
            if status >= 400:
                raise UpstreamError(f"freesound HTTP {status} for GET {_shape(url)}")
            return status, hdrs, body
        raise UpstreamError(f"freesound failed after {self.retries} attempts: {last}")

    # --------------------------------------------------------------------------------- search
    def search(self, query: str, tags: Iterable[str] = (), limit: int = 10) -> list[FsResult]:
        """CC0-filtered text search; non-CC0 rows that slip through are dropped (and logged)."""
        norm_tags = _norm_tags(tags)
        limit = max(1, min(int(limit), 150))
        params = {
            "query": query,
            "filter": " ".join([CC0_FILTER, *(f"tag:{t}" for t in norm_tags)]),
            "fields": FIELDS,
            "page_size": str(limit),
        }
        payload = self._cached_search(params)
        results = payload.get("results")
        if not isinstance(results, list):
            raise ContractError("freesound search response has no 'results' list")
        out: list[FsResult] = []
        for raw in results:
            res = _parse_result(raw)
            if not res.is_cc0:
                log.warning("freesound %d skipped: license %r is not CC0", res.id, res.license)
                continue
            out.append(res)
        return out[:limit]

    def _cached_search(self, params: dict[str, str]) -> dict[str, Any]:
        cache_file: Path | None = None
        if self.cache_dir is not None:
            key = hashlib.blake2b(
                json.dumps(params, sort_keys=True).encode("utf-8"), digest_size=12
            ).hexdigest()
            cache_file = self.cache_dir / f"search_{key}.json"
            if cache_file.is_file():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    if self._clock() - float(cached["fetched_at"]) < CACHE_TTL_S:
                        body = cached["body"]
                        if isinstance(body, dict):
                            return body
                except (ValueError, KeyError, TypeError):
                    pass  # unreadable cache entry: refetch below
        _status, _hdrs, raw = self._get(SEARCH_URL, params, self._auth_headers())
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError as e:
            raise ContractError("freesound search response is not JSON") from e
        if not isinstance(payload, dict):
            raise ContractError("freesound search response is not a JSON object")
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"fetched_at": self._clock(), "body": payload}), encoding="utf-8"
            )
            tmp.replace(cache_file)
        return payload

    # ------------------------------------------------------------------------------- download
    def download_preview(self, result: FsResult, dest: Path) -> Path:
        """Download the best available preview to ``dest`` (atomic; no auth header leaves the API host)."""
        url = result.preview_url()
        headers = self._auth_headers() if url.startswith(API_BASE) else None
        _status, _hdrs, body = self._get(url, None, headers)
        if not body:
            raise ContractError(f"empty preview download for freesound {result.id}")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(body)
        tmp.replace(dest)
        return dest


def _retry_after(headers: Headers) -> float | None:
    v = headers.get("retry-after")
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


# ------------------------------------------------------------------------------ conversion
Converter = Callable[[Path, Path], None]


def convert_to_flac(src: Path, dst: Path, sr: int = TARGET_SR) -> None:
    """ffmpeg: any input → mono 48 kHz 24-bit FLAC (written to ``.part`` then renamed)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise UpstreamError("ffmpeg not found on PATH")
    tmp = dst.with_name(dst.name + ".part.flac")
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-sample_fmt", "s32",
        "-c:a", "flac", str(tmp),
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    except subprocess.TimeoutExpired as e:
        tmp.unlink(missing_ok=True)
        raise UpstreamError(f"ffmpeg timed out converting {src.name}") from e
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise UpstreamError(f"ffmpeg failed on {src.name}: {proc.stderr.strip()[-400:]}")
    tmp.replace(dst)


def normalize_flac(path: Path, target_lufs: float = TARGET_LUFS) -> float:
    """Rewrite ``path`` at ``target_lufs`` integrated loudness (pyloudnorm); returns the loudness
    actually achieved (lower than the target only if the peak ceiling forced it)."""
    import pyloudnorm as pyln
    import soundfile as sf

    data, sr = sf.read(path, dtype="float64", always_2d=True)
    n = data.shape[0]
    if n < int(0.4 * sr) + 1:
        raise ContractError(f"{path.name}: too short to measure loudness ({n / sr:.2f} s)")
    meter = pyln.Meter(int(sr))
    measured = float(meter.integrated_loudness(data))
    if not np.isfinite(measured):
        raise ContractError(f"{path.name}: silent or invalid audio (loudness {measured})")
    gain = 10 ** ((target_lufs - measured) / 20.0)
    peak = float(np.max(np.abs(data))) * gain
    if peak > 0.98:
        gain *= 0.98 / peak
    out = data * gain
    tmp = path.with_name(path.name + ".part.flac")
    sf.write(tmp, out, int(sr), format="FLAC", subtype="PCM_24")
    tmp.replace(path)
    return float(meter.integrated_loudness(out))


def fetch_into_library(
    lib: AssetLibrary,
    query: str,
    tags: Iterable[str] = (),
    limit: int = 10,
    *,
    client: FreesoundClient | None = None,
    convert: Converter = convert_to_flac,
    target_lufs: float = TARGET_LUFS,
) -> list[AssetInfo]:
    """Search, download previews, convert to 48 kHz FLAC, normalise, append ``pending`` rows.

    Sounds already in the library (same ``freesound_id``) are skipped. Returns the rows added.
    """
    client = client or FreesoundClient.from_env(cache_dir=lib.root / ".cache")
    extra_tags = _norm_tags(tags)
    added: list[AssetInfo] = []
    results = client.search(query, extra_tags, limit)
    lib.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lw-fs-", dir=lib.root) as tmpdir:
        for res in results:
            if not res.is_cc0:  # belt and braces: search already filtered
                continue
            if lib.has_freesound_id(res.id):
                log.info("freesound %d already in library; skipped", res.id)
                continue
            asset_id = f"fs:{res.id}"
            suffix = Path(res.preview_url().split("?", 1)[0]).suffix or ".bin"
            raw = client.download_preview(res, Path(tmpdir) / f"{res.id}{suffix}")
            file_name = f"fs_{res.id}.flac"
            dst = lib.root / file_name
            convert(raw, dst)
            lufs = normalize_flac(dst, target_lufs)
            import soundfile as sf

            info_sf = sf.info(str(dst))
            info = AssetInfo(
                id=asset_id,
                file=file_name,
                tags=_norm_tags((*res.tags, *extra_tags)),
                duration_s=round(float(info_sf.frames) / float(info_sf.samplerate), 3),
                sr=int(info_sf.samplerate),
                channels=int(info_sf.channels),
                license="CC0",
                source="freesound",
                source_url=res.url,
                author=res.username,
                freesound_id=res.id,
                loudness_lufs=round(lufs, 2),
                added_at=utc_now_iso(),
                status="pending",
            )
            added.append(lib.add(info))
    return added
