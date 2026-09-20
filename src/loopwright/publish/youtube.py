"""YouTube Data API v3 upload (ARCHITECTURE §14.3, ``external-integrations`` skill).

Design notes:

* **No google libraries at import time.** The resumable upload and the token refresh are plain
  HTTP through the injectable :class:`HttpLike` transport, so tests run against
  ``tests/fakes/fake_youtube.py`` and the package imports fine without the ``youtube`` extra.
  Only the interactive consent flow (:func:`authorize`) needs ``google-auth-oauthlib``; it is
  imported lazily and a missing library raises :class:`~loopwright.errors.CredentialInvalid` with
  an install hint.
* **Token** at ``~/.config/loopwright/youtube_token.json`` (0600, ``LW_YOUTUBE_TOKEN`` overrides),
  client secret from ``LW_YOUTUBE_CLIENT_SECRET`` or ``~/.config/loopwright/client_secret.json``.
  Credentials never appear in argv, logs, reports or fixtures.
* **Retries**: transport errors and 5xx are retried with exponential backoff; a chunk failure
  re-queries the session offset and continues from the last byte the server confirmed. 4xx is
  never retried except 429, which is slept out when the server's ``Retry-After`` is short and
  raised as :class:`~loopwright.errors.RateLimited` (→ ``WAITING_QUOTA``) when it is not.
* **Quota** is reserved in SQLite *before* the call (:func:`reserve_quota`): a failed insert still
  costs its 1600 units.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Protocol

from loopwright.errors import (
    ContractError,
    CredentialInvalid,
    JobCancelled,
    LoopwrightError,
    QuotaExceeded,
    RateLimited,
    UpstreamError,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from loopwright.pipeline.db import Database

log = logging.getLogger("loopwright.youtube")

API_BASE = "https://www.googleapis.com/youtube/v3"
UPLOAD_VIDEOS_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
UPLOAD_THUMBNAILS_URL = "https://www.googleapis.com/upload/youtube/v3/thumbnails/set"
TOKEN_URI = "https://oauth2.googleapis.com/token"

#: Minimum scope (§14.3 / external-integrations). ``thumbnails.set`` accepts it too (D-036).
SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/youtube.upload",)

TOKEN_ENV = "LW_YOUTUBE_TOKEN"
CLIENT_SECRET_ENV = "LW_YOUTUBE_CLIENT_SECRET"
CONFIG_DIR = Path.home() / ".config" / "loopwright"
DEFAULT_TOKEN_PATH = CONFIG_DIR / "youtube_token.json"
DEFAULT_CLIENT_SECRET_PATH = CONFIG_DIR / "client_secret.json"

CHUNK_BYTES = 64 * 1024 * 1024
#: Quota cost per API method (§14.3).
QUOTA_COST: dict[str, int] = {"videos.insert": 1600, "thumbnails.set": 50, "videos.list": 1}
#: A 429 with a longer ``Retry-After`` than this becomes ``WAITING_QUOTA`` instead of a sleep.
MAX_INLINE_SLEEP_S = 30.0
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 60.0
DEFAULT_TIMEOUT_S = 300.0
#: 403 reasons that mean "come back later", not "your credentials are wrong".
QUOTA_REASONS = frozenset(
    {
        "quotaExceeded",
        "dailyLimitExceeded",
        "rateLimitExceeded",
        "userRateLimitExceeded",
        "uploadLimitExceeded",
    }
)

Headers = dict[str, str]
Response = tuple[int, Headers, bytes]
Progress = Callable[[int, int], None]

INSTALL_HINT = (
    "the interactive YouTube consent flow needs the optional extra: "
    "`uv sync --extra youtube` (google-auth-oauthlib)"
)


class UploadSessionLost(LoopwrightError):
    """A resumable upload session expired before the final response was seen.

    The video may or may not exist on the channel, so Loopwright never re-uploads on its own
    (that would risk a duplicate private video); the human resolves it — see the stage message.
    """


class _Retriable(Exception):
    """Internal: transport failure or 5xx — retry with backoff."""


# --------------------------------------------------------------------------------- transport
class HttpLike(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str] | None = None,
        headers: Headers | None = None,
        content: bytes | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> Response: ...


class HttpxHttp:
    """Default transport: ``httpx`` with a hard timeout and no automatic redirects for PUTs."""

    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.timeout_s = float(timeout_s)

    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str] | None = None,
        headers: Headers | None = None,
        content: bytes | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> Response:
        import httpx

        try:
            r = httpx.request(
                method,
                url,
                params=params,
                headers=headers,
                content=content,
                timeout=timeout_s or self.timeout_s,
                follow_redirects=False,
            )
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timeout: {method} {_shape(url)}") from e
        except httpx.HTTPError as e:
            raise UpstreamError(
                f"transport error: {method} {_shape(url)}: {type(e).__name__}"
            ) from e
        return r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content


def default_http() -> HttpLike:
    """The transport a client uses when none is injected (one seam for tests and the UI)."""
    return HttpxHttp()


def _make_http() -> HttpLike:
    """Indirection so that patching ``default_http`` is honoured by dataclass defaults."""
    return default_http()


def _shape(url: str) -> str:
    """Endpoint shape for logs: no query string, never a session token."""
    return url.split("?", 1)[0]


# ------------------------------------------------------------------------------- credentials
@dataclass
class Credentials:
    """An OAuth installed-app token. ``access_token`` is refreshed from ``refresh_token``."""

    client_id: str
    client_secret: str
    refresh_token: str
    access_token: str | None = None
    expiry: float = 0.0  # epoch seconds
    token_uri: str = TOKEN_URI
    scopes: tuple[str, ...] = SCOPES

    def expired(self, now: float | None = None, skew_s: float = 60.0) -> bool:
        if not self.access_token:
            return True
        return (now if now is not None else time.time()) >= self.expiry - skew_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": self.refresh_token,
            "access_token": self.access_token,
            "expiry": self.expiry,
            "token_uri": self.token_uri,
            "scopes": list(self.scopes),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Credentials:
        try:
            return cls(
                client_id=str(raw["client_id"]),
                client_secret=str(raw["client_secret"]),
                refresh_token=str(raw["refresh_token"]),
                access_token=raw.get("access_token") or None,
                expiry=float(raw.get("expiry") or 0.0),
                token_uri=str(raw.get("token_uri") or TOKEN_URI),
                scopes=tuple(raw.get("scopes") or SCOPES),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise CredentialInvalid(f"youtube token file is missing/invalid field: {e}") from e

    def save(self, path: Path | None = None) -> Path:
        out = Path(path) if path is not None else token_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):  # pragma: no cover - a shared config dir is not fatal
            out.parent.chmod(0o700)
        tmp = out.with_name(out.name + ".part")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        tmp.replace(out)
        out.chmod(0o600)
        return out


def token_path() -> Path:
    env = os.environ.get(TOKEN_ENV)
    return Path(env) if env else DEFAULT_TOKEN_PATH


def client_secret_path() -> Path | None:
    env = os.environ.get(CLIENT_SECRET_ENV)
    path = Path(env) if env else DEFAULT_CLIENT_SECRET_PATH
    return path if path.is_file() else None


def load_credentials(path: Path | None = None) -> Credentials | None:
    """The stored token, or ``None`` when the human has not authorized yet (absent ≠ error)."""
    file = Path(path) if path is not None else token_path()
    if not file.is_file():
        return None
    try:
        raw = json.loads(file.read_text())
    except (OSError, ValueError) as e:
        raise CredentialInvalid(f"cannot read {file}: {e}") from e
    if not isinstance(raw, dict):
        raise CredentialInvalid(f"{file} does not contain a token object")
    return Credentials.from_dict(raw)


def have_credentials(path: Path | None = None) -> bool:
    """Drives ``GET /api/capabilities`` and the Upload button (§21.3); never raises."""
    try:
        return load_credentials(path) is not None
    except CredentialInvalid:
        return False


def authorize(
    *, client_secret: Path | None = None, path: Path | None = None, port: int = 0
) -> Credentials:
    """Run the OAuth installed-app consent flow and store the token 0600.

    Interactive: opens a browser / prints a URL. Called only from a terminal (``lw upload``),
    never from a pipeline stage.
    """
    secret = Path(client_secret) if client_secret is not None else client_secret_path()
    if secret is None:
        raise CredentialInvalid(
            f"no OAuth client secret: set {CLIENT_SECRET_ENV} or put the downloaded "
            f"client_secret.json at {DEFAULT_CLIENT_SECRET_PATH}"
        )
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore[import-not-found]
    except ImportError as e:
        raise CredentialInvalid(INSTALL_HINT) from e
    flow = InstalledAppFlow.from_client_secrets_file(str(secret), scopes=list(SCOPES))
    creds = flow.run_local_server(port=port)
    if not getattr(creds, "refresh_token", None):
        raise CredentialInvalid(
            "the consent flow returned no refresh token; revoke the app at "
            "https://myaccount.google.com/permissions and authorize again"
        )
    expiry = getattr(creds, "expiry", None)
    out = Credentials(
        client_id=str(creds.client_id),
        client_secret=str(creds.client_secret),
        refresh_token=str(creds.refresh_token),
        access_token=str(creds.token) if creds.token else None,
        expiry=expiry.replace(tzinfo=UTC).timestamp() if expiry is not None else 0.0,
        token_uri=str(getattr(creds, "token_uri", TOKEN_URI)),
        scopes=SCOPES,
    )
    out.save(path)
    return out


# ------------------------------------------------------------------------------------- quota
def quota_day(now: datetime | None = None) -> str:
    """The YouTube quota day (resets at midnight Pacific), as ``YYYY-MM-DD``."""
    moment = now or datetime.now(UTC)
    try:
        from zoneinfo import ZoneInfo

        return moment.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat()
    except Exception:  # pragma: no cover - tzdata missing: UTC is close enough for a counter
        return moment.astimezone(UTC).date().isoformat()


def seconds_to_quota_reset(now: datetime | None = None) -> float:
    """Seconds until the next quota day starts (the retry hint for ``WAITING_QUOTA``)."""
    moment = now or datetime.now(UTC)
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("America/Los_Angeles")
    except Exception:  # pragma: no cover
        tz = UTC  # type: ignore[assignment]
    local = moment.astimezone(tz)
    nxt = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(60.0, (nxt - local).total_seconds())


def reserve_quota(
    db: Database, method: str, *, limit: int, day: str | None = None, units: int | None = None
) -> int:
    """Charge ``method``'s units to today's counter before the call; raise when over ``limit``.

    The counter is incremented first and refunded only if the reservation itself is refused, so
    two runners can never both slip under the limit.
    """
    cost = int(units if units is not None else QUOTA_COST[method])
    key = day or quota_day()
    total = db.quota_add(key, cost)
    if total > limit:
        db.quota_add(key, -cost)
        raise QuotaExceeded(
            f"YouTube quota: {method} needs {cost} units but only {max(0, limit - total + cost)} "
            f"of {limit} are left for {key}",
            retry_after_s=seconds_to_quota_reset(),
        )
    log.info("quota %s +%d units (%d/%d on %s)", method, cost, total, limit, key)
    return total


# ------------------------------------------------------------------------------------ client
def _error_reason(body: bytes) -> tuple[str, str]:
    """``(reason, message)`` from a Google API error body; empty strings when unparsable."""
    try:
        doc = json.loads(body.decode("utf-8", "replace"))
        err = doc.get("error") or {}
        if isinstance(err, str):
            return "", err
        errors = err.get("errors") or []
        reason = str(errors[0].get("reason", "")) if errors else str(err.get("status", ""))
        return reason, str(err.get("message", ""))
    except (ValueError, AttributeError, IndexError, TypeError):
        return "", ""


def _retry_after(headers: Headers, default: float = 1.0) -> float:
    raw = headers.get("retry-after")
    if raw is None:
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


def _range_end(headers: Headers) -> int | None:
    """Last confirmed byte from a 308 ``Range: bytes=0-262143`` header."""
    raw = headers.get("range")
    if not raw or "-" not in raw:
        return None
    try:
        return int(raw.rsplit("-", 1)[1])
    except ValueError:
        return None


def _json(body: bytes, what: str) -> dict[str, Any]:
    try:
        doc = json.loads(body.decode("utf-8", "replace") or "{}")
    except ValueError as e:
        raise ContractError(f"{what}: response is not JSON") from e
    if not isinstance(doc, dict):
        raise ContractError(f"{what}: response is not an object")
    return doc


@dataclass
class YouTubeClient:
    """Thin YouTube Data API client: resumable ``videos.insert`` and ``thumbnails.set``."""

    credentials: Credentials
    #: ``_make_http`` keeps the lookup late, so tests (and the UI) can swap the transport
    http: HttpLike = field(default_factory=_make_http)
    retries: int = 5
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.time
    token_file: Path | None = None

    def __post_init__(self) -> None:
        self.retries = max(1, int(self.retries))
        self._refreshed = False

    # -- auth ---------------------------------------------------------------------------
    def _refresh(self) -> None:
        creds = self.credentials
        status, _hdrs, body = self.http.request(
            "POST",
            creds.token_uri,
            headers={"content-type": "application/x-www-form-urlencoded"},
            content=(
                f"client_id={creds.client_id}&client_secret={creds.client_secret}"
                f"&refresh_token={creds.refresh_token}&grant_type=refresh_token"
            ).encode(),
            timeout_s=60.0,
        )
        if status in (400, 401, 403):
            raise CredentialInvalid(
                f"the YouTube refresh token was rejected (HTTP {status}); re-authorize with "
                "`lw upload <job>` in a terminal"
            )
        if status >= 400:
            raise UpstreamError(f"token refresh failed (HTTP {status})")
        doc = _json(body, "token refresh")
        token = doc.get("access_token")
        if not token:
            raise ContractError("token refresh returned no access_token")
        creds.access_token = str(token)
        creds.expiry = self.clock() + float(doc.get("expires_in") or 3600)
        self._refreshed = True
        try:
            creds.save(self.token_file)
        except OSError as e:  # pragma: no cover - a read-only config dir must not kill an upload
            log.warning("could not persist the refreshed token: %s", e)

    def _auth_header(self) -> Headers:
        if self.credentials.expired(self.clock()):
            self._refresh()
        return {"Authorization": f"Bearer {self.credentials.access_token}"}

    # -- HTTP ---------------------------------------------------------------------------
    def _attempt(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str] | None = None,
        headers: Headers | None = None,
        content: bytes | None = None,
        what: str = "",
        auth: bool = True,
    ) -> Response:
        """One attempt. Classifies 4xx; transport errors, 401 (after a refresh) and 5xx become
        :class:`_Retriable`."""
        hdrs: Headers = dict(headers or {})
        if auth:
            hdrs.update(self._auth_header())
        t0 = self.clock()
        try:
            status, resp_headers, body = self.http.request(
                method, url, params=params, headers=hdrs, content=content
            )
        except UpstreamError as e:
            log.warning("%s %s failed: %s", method, _shape(url), e)
            raise _Retriable(str(e)) from e
        log.info("%s %s -> %d (%.0f ms)", method, _shape(url), status, (self.clock() - t0) * 1000.0)
        if status == 401:
            if self._refreshed:
                raise CredentialInvalid(f"{what or _shape(url)}: unauthorized (HTTP 401)")
            self._refresh()
            raise _Retriable("401, token refreshed")
        if status == 403:
            reason, message = _error_reason(body)
            if reason in QUOTA_REASONS:
                raise RateLimited(
                    f"{what or _shape(url)}: {reason or 'quota exceeded'} {message}".strip(),
                    retry_after=seconds_to_quota_reset(),
                )
            raise CredentialInvalid(
                f"{what or _shape(url)}: forbidden (HTTP 403 {reason}) {message}".strip()
            )
        if status == 429:
            raise RateLimited(
                f"{what or _shape(url)}: rate limited (HTTP 429)",
                retry_after=_retry_after(resp_headers),
            )
        if status >= 500:
            raise _Retriable(f"HTTP {status}")
        return status, resp_headers, body

    def _call(self, method: str, url: str, **kw: Any) -> Response:
        """``_attempt`` with the retry budget (backoff on transport errors / 5xx / short 429s)."""
        last = ""
        for attempt in range(self.retries):
            try:
                return self._attempt(method, url, **kw)
            except _Retriable as e:
                last = str(e)
            except RateLimited as e:
                wait = e.retry_after or 1.0
                if attempt + 1 >= self.retries or wait > MAX_INLINE_SLEEP_S:
                    raise
                last = f"429 (retry-after {wait:g}s)"
                self.sleep(wait)
                continue
            if attempt + 1 < self.retries:
                self.sleep(min(BACKOFF_BASE_S * 2**attempt, BACKOFF_CAP_S))
        raise UpstreamError(f"{method} {_shape(url)} failed after {self.retries} attempts: {last}")

    # -- videos.insert -------------------------------------------------------------------
    def _initiate(self, payload: dict[str, Any], size: int, mime: str) -> str:
        status, headers, body = self._call(
            "POST",
            UPLOAD_VIDEOS_URL,
            params={"uploadType": "resumable", "part": "snippet,status"},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(size),
                "X-Upload-Content-Type": mime,
            },
            content=json.dumps(payload).encode("utf-8"),
            what="videos.insert (initiate)",
        )
        if status >= 400:
            reason, message = _error_reason(body)
            raise UpstreamError(
                f"videos.insert rejected (HTTP {status} {reason}) {message}".strip()
            )
        location = headers.get("location") or headers.get("x-guploader-uploadid-location")
        if not location:
            raise ContractError("videos.insert returned no resumable session URI")
        return location

    def session_status(self, session_uri: str, size: int) -> tuple[bool, int, dict[str, Any]]:
        """Ask the server how much it has: ``(complete, confirmed_bytes, resource)``.

        Free (no quota) and the only safe way to learn whether an upload whose response was lost
        actually finished.
        """
        status, headers, body = self._call(
            "PUT",
            session_uri,
            headers={"Content-Range": f"bytes */{size}", "Content-Length": "0"},
            content=b"",
            what="videos.insert (status)",
        )
        if status in (200, 201):
            return True, size, _json(body, "videos.insert")
        if status == 308:
            end = _range_end(headers)
            return False, (end + 1 if end is not None else 0), {}
        if status in (404, 410):
            raise UploadSessionLost(f"the upload session is gone (HTTP {status})")
        raise UpstreamError(f"unexpected status {status} while querying the upload session")

    def videos_insert(
        self,
        payload: dict[str, Any],
        media_path: Path,
        *,
        chunk_bytes: int = CHUNK_BYTES,
        progress: Progress | None = None,
        resume_state: dict[str, Any] | None = None,
        cancel: Event | None = None,
        mime: str = "video/mp4",
    ) -> dict[str, Any]:
        """Resumable upload of ``media_path``; returns the video resource.

        ``resume_state`` is updated in place (``session_uri``, ``uploaded``, ``size``) so the
        caller can persist it and resume a torn upload from the last confirmed byte.
        """
        media_path = Path(media_path)
        size = media_path.stat().st_size
        if size <= 0:
            raise ValueError(f"{media_path} is empty")
        chunk_bytes = max(1, int(chunk_bytes))
        if size > chunk_bytes and chunk_bytes % (256 * 1024):
            log.warning(
                "chunk size %d is not a multiple of 256 KiB; the API may reject intermediate chunks",
                chunk_bytes,
            )
        state = resume_state if resume_state is not None else {}
        uploaded = 0

        session = str(state.get("session_uri") or "")
        if session:
            complete, uploaded, resource = self.session_status(session, size)
            if complete:
                state["uploaded"] = size
                log.info("upload session already complete; response recovered without re-upload")
                return resource
        else:
            session = self._initiate(payload, size, mime)
            state.update(session_uri=session, size=size, uploaded=0)
            # Tell the caller about the session before the first byte goes out, so a crash
            # mid-chunk can still resume instead of paying 1600 units again.
            if progress is not None:
                progress(0, size)
        state["uploaded"] = uploaded

        with media_path.open("rb") as fh:
            while uploaded < size:
                if cancel is not None and cancel.is_set():
                    raise JobCancelled("upload cancelled")
                fh.seek(uploaded)
                chunk = fh.read(min(chunk_bytes, size - uploaded))
                end = uploaded + len(chunk) - 1
                done, finished = self._put_chunk(session, chunk, uploaded, end, size, cancel)
                if finished is not None:
                    state["uploaded"] = size
                    if progress is not None:
                        progress(size, size)
                    return finished
                uploaded = done
                state["uploaded"] = uploaded
                if progress is not None:
                    progress(uploaded, size)

        complete, _pos, resource = self.session_status(session, size)
        if complete:
            return resource
        raise ContractError("the upload finished but the API returned no video resource")

    def _put_chunk(
        self,
        session: str,
        chunk: bytes,
        start: int,
        end: int,
        size: int,
        cancel: Event | None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Upload one chunk; returns ``(confirmed_bytes, resource_or_None)``."""
        last = ""
        for attempt in range(self.retries):
            if cancel is not None and cancel.is_set():
                raise JobCancelled("upload cancelled")
            try:
                status, headers, body = self._attempt(
                    "PUT",
                    session,
                    headers={
                        "Content-Range": f"bytes {start}-{end}/{size}",
                        "Content-Length": str(len(chunk)),
                    },
                    content=chunk,
                    what="videos.insert (chunk)",
                )
            except _Retriable as e:
                last = str(e)
            except RateLimited as e:
                wait = e.retry_after or 1.0
                if attempt + 1 >= self.retries or wait > MAX_INLINE_SLEEP_S:
                    raise
                self.sleep(wait)
                continue
            else:
                if status in (200, 201):
                    return size, _json(body, "videos.insert")
                if status == 308:
                    confirmed = _range_end(headers)
                    return (confirmed + 1 if confirmed is not None else end + 1), None
                if status in (404, 410):
                    raise UploadSessionLost(f"the upload session is gone (HTTP {status})")
                reason, message = _error_reason(body)
                raise UpstreamError(
                    f"videos.insert chunk rejected (HTTP {status} {reason}) {message}".strip()
                )
            if attempt + 1 < self.retries:
                self.sleep(min(BACKOFF_BASE_S * 2**attempt, BACKOFF_CAP_S))
                # After a failure the server is the authority on what it has.
                complete, confirmed, resource = self.session_status(session, size)
                if complete:
                    return size, resource
                if confirmed != start:
                    return confirmed, None
        raise UpstreamError(f"upload chunk failed after {self.retries} attempts: {last}")

    # -- other methods --------------------------------------------------------------------
    def thumbnails_set(self, video_id: str, path: Path) -> dict[str, Any]:
        data = Path(path).read_bytes()
        status, _headers, body = self._call(
            "POST",
            UPLOAD_THUMBNAILS_URL,
            params={"uploadType": "media", "videoId": video_id},
            headers={"Content-Type": "image/jpeg", "Content-Length": str(len(data))},
            content=data,
            what="thumbnails.set",
        )
        if status >= 400:
            reason, message = _error_reason(body)
            raise UpstreamError(f"thumbnails.set failed (HTTP {status} {reason}) {message}".strip())
        return _json(body, "thumbnails.set")

    def videos_list(self, video_id: str, part: str = "id,status,snippet") -> dict[str, Any] | None:
        """The video resource, or ``None`` when the id does not exist (or is not visible)."""
        status, _headers, body = self._call(
            "GET",
            f"{API_BASE}/videos",
            params={"part": part, "id": video_id},
            what="videos.list",
        )
        if status >= 400:
            reason, message = _error_reason(body)
            raise UpstreamError(f"videos.list failed (HTTP {status} {reason}) {message}".strip())
        items = _json(body, "videos.list").get("items") or []
        return items[0] if items else None


__all__ = [
    "CHUNK_BYTES",
    "CLIENT_SECRET_ENV",
    "QUOTA_COST",
    "SCOPES",
    "TOKEN_ENV",
    "Credentials",
    "HttpLike",
    "HttpxHttp",
    "UploadSessionLost",
    "YouTubeClient",
    "authorize",
    "client_secret_path",
    "default_http",
    "have_credentials",
    "load_credentials",
    "quota_day",
    "reserve_quota",
    "seconds_to_quota_reset",
    "token_path",
]
