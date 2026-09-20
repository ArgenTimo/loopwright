"""Fake YouTube Data API transport with real state (``external-integrations`` skill).

It is not a mock: it keeps uploaded bytes per resumable session, mints video ids, stores
thumbnails, counts quota units server-side and enforces the resumable-upload protocol
(``Content-Range``, 308 + ``Range``, status queries with ``bytes */size``). Response bodies are
built from the scrubbed fixtures in ``tests/fixtures/youtube/`` — no real ids, tokens or channels.

Faults are injected as a queue: each entry matches the next request whose URL contains ``route``
and then applies its effect (a status code, a transport error, or "the server commits the bytes
but the client never sees the response").
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loopwright.errors import UpstreamError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "youtube"

TOKEN_URI = "https://oauth2.googleapis.com/token"
UPLOAD_VIDEOS_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
UPLOAD_THUMBNAILS_URL = "https://www.googleapis.com/upload/youtube/v3/thumbnails/set"
API_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
SESSION_PREFIX = "https://www.googleapis.com/upload/youtube/v3/videos?upload_id="

Headers = dict[str, str]
Response = tuple[int, Headers, bytes]

QUOTA_COST = {"videos.insert": 1600, "thumbnails.set": 50, "videos.list": 1}


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def error_body(kind: str) -> bytes:
    return json.dumps(fixture("errors")[kind]).encode()


@dataclass
class Fault:
    """One scripted failure. ``kind``: status | transport | lost_response."""

    kind: str
    route: str = ""
    status: int = 500
    headers: Headers = field(default_factory=dict)
    body: bytes = b""
    #: let this many matching requests through before the fault fires
    skip: int = 0


@dataclass
class Session:
    upload_id: str
    size: int
    payload: dict[str, Any]
    data: bytearray = field(default_factory=bytearray)
    alive: bool = True
    video_id: str | None = None


@dataclass
class FakeYouTube:
    """A fake ``HttpLike`` transport for :class:`loopwright.publish.youtube.YouTubeClient`."""

    access_tokens: set[str] = field(default_factory=lambda: {"access-token-1"})
    refresh_token: str = "refresh-token-1"
    refresh_ok: bool = True
    sessions: dict[str, Session] = field(default_factory=dict)
    videos: dict[str, dict[str, Any]] = field(default_factory=dict)
    thumbnails: dict[str, bytes] = field(default_factory=dict)
    faults: deque[Fault] = field(default_factory=deque)
    calls: list[tuple[str, str]] = field(default_factory=list)
    units: int = 0
    refreshes: int = 0
    offline: bool = False
    _next_id: int = 1
    _next_session: int = 1

    # -- scripting -----------------------------------------------------------------------
    def fail_next(
        self,
        route: str,
        status: int,
        *,
        headers: Headers | None = None,
        body: bytes = b"",
        skip: int = 0,
    ) -> None:
        self.faults.append(
            Fault("status", route=route, status=status, headers=headers or {}, body=body, skip=skip)
        )

    def drop_next(self, route: str, *, skip: int = 0) -> None:
        """A matching request fails at the transport (the client sees nothing come back)."""
        self.faults.append(Fault("transport", route=route, skip=skip))

    def lose_response(self, route: str = "upload_id=", *, skip: int = 0) -> None:
        """The server commits the request and then the response is lost on the way back."""
        self.faults.append(Fault("lost_response", route=route, skip=skip))

    def go_offline(self, route: str = "", *, skip: int = 0) -> None:
        """From the matching request on, every request fails until :meth:`go_online`.

        This is what outlasts a client's retry budget: a network that stays down.
        """
        self.faults.append(Fault("offline", route=route, skip=skip))

    def go_online(self) -> None:
        self.offline = False

    def _fault_for(self, url: str) -> Fault | None:
        if not self.faults:
            return None
        head = self.faults[0]
        if head.route and head.route not in url:
            return None
        if head.skip > 0:
            head.skip -= 1
            return None
        return self.faults.popleft()

    # -- transport -----------------------------------------------------------------------
    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str] | None = None,
        headers: Headers | None = None,
        content: bytes | None = None,
        timeout_s: float = 300.0,
    ) -> Response:
        self.calls.append((method, url.split("?", 1)[0]))
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        if self.offline:
            raise UpstreamError(f"fake: network is down ({method} {url.split('?', 1)[0]})")
        fault = self._fault_for(url)
        if fault is not None and fault.kind == "offline":
            self.offline = True
            raise UpstreamError(f"fake: network went down ({method} {url.split('?', 1)[0]})")
        if fault is not None and fault.kind == "transport":
            raise UpstreamError(f"fake transport error: {method} {url.split('?', 1)[0]}")
        if fault is not None and fault.kind == "status":
            return fault.status, fault.headers, fault.body or error_body("backend_error")
        lost = fault is not None and fault.kind == "lost_response"

        if url.startswith(TOKEN_URI):
            return self._token(content or b"")
        if not self._authorized(headers):
            return 401, {}, error_body("unauthorized")
        if url.startswith(SESSION_PREFIX):
            status, hdrs, body = self._session_put(url, headers, content or b"")
        elif url.startswith(UPLOAD_VIDEOS_URL) and method == "POST":
            status, hdrs, body = self._initiate(params or {}, headers, content or b"")
        elif url.startswith(UPLOAD_THUMBNAILS_URL):
            status, hdrs, body = self._thumbnail(params or {}, content or b"")
        elif url.startswith(API_VIDEOS_URL) and method == "GET":
            status, hdrs, body = self._videos_list(params or {})
        else:
            raise AssertionError(f"unexpected request to {method} {url}")
        if lost:
            raise UpstreamError("fake: response lost after the server committed")
        return status, hdrs, body

    # -- endpoints -----------------------------------------------------------------------
    def _authorized(self, headers: Headers) -> bool:
        auth = headers.get("authorization", "")
        return auth.startswith("Bearer ") and auth[7:] in self.access_tokens

    def _token(self, content: bytes) -> Response:
        self.refreshes += 1
        form = dict(part.split("=", 1) for part in content.decode().split("&") if "=" in part)
        if not self.refresh_ok or form.get("refresh_token") != self.refresh_token:
            return 400, {}, b'{"error": "invalid_grant"}'
        token = f"access-token-{self.refreshes + 1}"
        self.access_tokens.add(token)
        body = {"access_token": token, "expires_in": 3600, "token_type": "Bearer"}
        return 200, {"content-type": "application/json"}, json.dumps(body).encode()

    def _initiate(self, params: dict[str, str], headers: Headers, content: bytes) -> Response:
        payload = json.loads(content.decode() or "{}")
        assert params.get("uploadType") == "resumable", params
        assert params.get("part") == "snippet,status", params
        size = int(headers.get("x-upload-content-length") or 0)
        upload_id = f"fake-session-{self._next_session}"
        self._next_session += 1
        self.units += QUOTA_COST["videos.insert"]
        self.sessions[upload_id] = Session(upload_id=upload_id, size=size, payload=payload)
        return (
            200,
            {"location": f"{SESSION_PREFIX}{upload_id}", "content-type": "application/json"},
            b"",
        )

    def _session_put(self, url: str, headers: Headers, content: bytes) -> Response:
        upload_id = url.split("upload_id=", 1)[1]
        session = self.sessions.get(upload_id)
        if session is None or not session.alive:
            return 404, {}, error_body("session_gone")
        rng = headers.get("content-range", "")
        if not rng.startswith("bytes "):
            return 400, {}, b'{"error": "missing Content-Range"}'
        spec, _, total = rng[6:].partition("/")
        session.size = int(total)
        if spec == "*":  # status query
            return self._session_state(session)
        start = int(spec.split("-", 1)[0])
        if start != len(session.data):  # the client must resume where the server is
            return self._session_state(session)
        session.data.extend(content)
        return self._session_state(session)

    def _session_state(self, session: Session) -> Response:
        if len(session.data) < session.size:
            return (
                308,
                {"range": f"bytes=0-{len(session.data) - 1}"} if session.data else {},
                b"",
            )
        if session.video_id is None:
            session.video_id = self._mint(session)
        return (
            200,
            {"content-type": "application/json"},
            json.dumps(self.videos[session.video_id]).encode(),
        )

    def _mint(self, session: Session) -> str:
        video_id = f"fakeVid{self._next_id:04d}"
        self._next_id += 1
        resource = fixture("video_resource")
        snippet = session.payload.get("snippet", {})
        status = session.payload.get("status", {})
        resource["id"] = video_id
        resource["snippet"].update(
            {
                "title": snippet.get("title", ""),
                "description": snippet.get("description", ""),
                "tags": list(snippet.get("tags", [])),
                "categoryId": snippet.get("categoryId", "10"),
                "defaultLanguage": snippet.get("defaultLanguage", "en"),
            }
        )
        resource["status"].update(
            {
                "privacyStatus": status.get("privacyStatus", "private"),
                "publishAt": status.get("publishAt"),
                "selfDeclaredMadeForKids": status.get("selfDeclaredMadeForKids", False),
                "containsSyntheticMedia": status.get("containsSyntheticMedia", False),
            }
        )
        resource["uploaded_bytes"] = len(session.data)
        self.videos[video_id] = resource
        return video_id

    def _thumbnail(self, params: dict[str, str], content: bytes) -> Response:
        video_id = params.get("videoId", "")
        if video_id not in self.videos:
            return 404, {}, error_body("session_gone")
        self.units += QUOTA_COST["thumbnails.set"]
        self.thumbnails[video_id] = content
        body = fixture("thumbnail_set")
        body["items"][0] = {
            k: {**v, "url": v["url"].replace("SCRUBBED_VIDEO_ID", video_id)}
            for k, v in body["items"][0].items()
        }
        return 200, {"content-type": "application/json"}, json.dumps(body).encode()

    def _videos_list(self, params: dict[str, str]) -> Response:
        self.units += QUOTA_COST["videos.list"]
        ids = [i for i in params.get("id", "").split(",") if i in self.videos]
        body = {
            "kind": "youtube#videoListResponse",
            "etag": "SCRUBBED_ETAG",
            "items": [self.videos[i] for i in ids],
            "pageInfo": {"totalResults": len(ids), "resultsPerPage": len(ids)},
        }
        return 200, {"content-type": "application/json"}, json.dumps(body).encode()

    # -- helpers -------------------------------------------------------------------------
    def kill_sessions(self) -> None:
        """Expire every resumable session (the server forgot them)."""
        for s in self.sessions.values():
            s.alive = False

    def only_video(self) -> dict[str, Any]:
        assert len(self.videos) == 1, f"expected exactly one video, got {list(self.videos)}"
        return next(iter(self.videos.values()))


def credentials(**kw: Any) -> Any:
    """Credentials matching :class:`FakeYouTube`'s defaults (never a real token)."""
    from loopwright.publish.youtube import Credentials

    base: dict[str, Any] = {
        "client_id": "fake-client-id.apps.googleusercontent.com",
        "client_secret": "fake-client-secret",
        "refresh_token": "refresh-token-1",
        "access_token": "access-token-1",
        "expiry": 4102444800.0,  # 2100-01-01: never expires during a test
    }
    base.update(kw)
    return Credentials(**base)
