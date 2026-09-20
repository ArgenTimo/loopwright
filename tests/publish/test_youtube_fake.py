"""``YouTubeClient`` against the stateful fake (ARCHITECTURE §14.3).

Outcomes are asserted, never call sequences: which bytes the server ended up with, which video
resource came back, how many quota units were spent, which error class the caller sees.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fakes.fake_youtube import FakeYouTube, credentials, error_body

from loopwright.errors import (
    ContractError,
    CredentialInvalid,
    JobCancelled,
    QuotaExceeded,
    RateLimited,
    UpstreamError,
)
from loopwright.publish import youtube
from loopwright.publish.youtube import (
    Credentials,
    UploadSessionLost,
    YouTubeClient,
    load_credentials,
    reserve_quota,
)

PAYLOAD = {
    "snippet": {
        "title": "Orbital Observatory — 8 Hours of Focus Ambience",
        "description": "A quiet night shift.",
        "tags": ["pixel art", "ambience"],
        "categoryId": "10",
        "defaultLanguage": "en",
    },
    "status": {
        "privacyStatus": "private",
        "publishAt": "2026-10-01T14:00:00Z",
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": False,
    },
}


@pytest.fixture
def media(tmp_path: Path) -> Path:
    path = tmp_path / "final.mp4"
    # 640 KiB: two full 256 KiB chunks plus a partial one, so chunk boundaries really occur.
    path.write_bytes(bytes(range(256)) * 2560)
    return path


CHUNK = 256 * 1024


def make_client(fake: FakeYouTube, **kw: object) -> YouTubeClient:
    slept: list[float] = []
    client = YouTubeClient(credentials(), http=fake, sleep=slept.append, clock=lambda: 1000.0, **kw)
    client.slept = slept  # type: ignore[attr-defined]
    return client


# --------------------------------------------------------------------------------- happy path
def test_upload_transfers_every_byte_and_returns_the_resource(media: Path) -> None:
    fake = FakeYouTube()
    client = make_client(fake)
    seen: list[tuple[int, int]] = []

    resource = client.videos_insert(
        PAYLOAD, media, chunk_bytes=CHUNK, progress=lambda a, b: seen.append((a, b))
    )

    session = next(iter(fake.sessions.values()))
    assert bytes(session.data) == media.read_bytes()
    assert resource["id"] in fake.videos
    assert resource["status"]["privacyStatus"] == "private"
    assert resource["status"]["publishAt"] == "2026-10-01T14:00:00Z"
    assert resource["snippet"]["title"] == PAYLOAD["snippet"]["title"]
    assert seen[-1] == (media.stat().st_size, media.stat().st_size)
    assert fake.units == 1600


@pytest.mark.parametrize("chunk", [256 * 1024, 512 * 1024, 2 * 1024 * 1024, 100_000])
def test_chunk_boundaries_do_not_change_the_uploaded_bytes(media: Path, chunk: int) -> None:
    fake = FakeYouTube()
    resource = make_client(fake).videos_insert(PAYLOAD, media, chunk_bytes=chunk)
    assert bytes(next(iter(fake.sessions.values())).data) == media.read_bytes()
    assert resource["uploaded_bytes"] == media.stat().st_size


def test_resume_state_lets_a_second_client_finish_the_same_session(media: Path) -> None:
    fake = FakeYouTube()
    state: dict[str, object] = {}
    first = make_client(fake, retries=1)
    fake.drop_next("upload_id=", skip=1)  # the second chunk never reaches the server
    with pytest.raises(UpstreamError):
        first.videos_insert(PAYLOAD, media, chunk_bytes=CHUNK, resume_state=state)
    assert state["session_uri"]
    partial = len(next(iter(fake.sessions.values())).data)
    assert 0 < partial < media.stat().st_size

    resource = make_client(fake).videos_insert(
        PAYLOAD, media, chunk_bytes=CHUNK, resume_state=state
    )
    assert bytes(next(iter(fake.sessions.values())).data) == media.read_bytes()
    assert resource["uploaded_bytes"] == media.stat().st_size
    assert fake.units == 1600, "resuming must not create a second upload session"


# ----------------------------------------------------------------------------------- failures
def test_5xx_is_retried_and_resumes_from_the_confirmed_byte(media: Path) -> None:
    fake = FakeYouTube()
    client = make_client(fake)
    fake.fail_next("upload_id=", 503, body=error_body("backend_error"))

    resource = client.videos_insert(PAYLOAD, media, chunk_bytes=CHUNK)

    session = next(iter(fake.sessions.values()))
    assert bytes(session.data) == media.read_bytes(), "a retried chunk must not duplicate bytes"
    assert resource["uploaded_bytes"] == media.stat().st_size
    assert client.slept, "a 5xx must back off before retrying"  # type: ignore[attr-defined]


def test_429_with_retry_after_is_slept_out_then_succeeds(media: Path) -> None:
    fake = FakeYouTube()
    client = make_client(fake)
    fake.fail_next("upload_id=", 429, headers={"retry-after": "7"}, body=error_body("rate_limited"))

    client.videos_insert(PAYLOAD, media, chunk_bytes=CHUNK)

    assert 7.0 in client.slept  # type: ignore[attr-defined]


def test_429_with_a_long_retry_after_becomes_rate_limited(media: Path) -> None:
    fake = FakeYouTube()
    client = make_client(fake)
    fake.fail_next("upload_id=", 429, headers={"retry-after": "3600"})

    with pytest.raises(RateLimited) as exc:
        client.videos_insert(PAYLOAD, media, chunk_bytes=CHUNK)
    assert exc.value.retry_after == 3600.0
    assert isinstance(exc.value, QuotaExceeded), "the runner maps this to WAITING_QUOTA"


def test_403_quota_exceeded_is_rate_limited_not_a_credential_error(media: Path) -> None:
    fake = FakeYouTube()
    fake.fail_next("upload/youtube/v3/videos", 403, body=error_body("quota_exceeded"))
    with pytest.raises(RateLimited):
        make_client(fake).videos_insert(PAYLOAD, media)


def test_403_forbidden_is_a_credential_error(media: Path) -> None:
    fake = FakeYouTube()
    fake.fail_next("upload/youtube/v3/videos", 403, body=error_body("forbidden"))
    with pytest.raises(CredentialInvalid):
        make_client(fake).videos_insert(PAYLOAD, media)


def test_401_refreshes_the_token_once_and_continues(media: Path, tmp_path: Path) -> None:
    fake = FakeYouTube()
    creds = credentials(access_token="stale-token", expiry=4102444800.0)
    token_file = tmp_path / "youtube_token.json"
    client = YouTubeClient(creds, http=fake, sleep=lambda _s: None, token_file=token_file)

    resource = client.videos_insert(PAYLOAD, media, chunk_bytes=CHUNK)

    assert resource["id"] in fake.videos
    assert fake.refreshes == 1
    stored = json.loads(token_file.read_text())
    assert stored["access_token"] == creds.access_token != "stale-token"
    assert token_file.stat().st_mode & 0o777 == 0o600


def test_401_after_a_refresh_is_credential_invalid(media: Path) -> None:
    fake = FakeYouTube(refresh_ok=False)
    client = YouTubeClient(
        credentials(access_token="stale-token"), http=fake, sleep=lambda _s: None
    )
    with pytest.raises(CredentialInvalid):
        client.videos_insert(PAYLOAD, media)


def test_transport_errors_exhaust_the_budget_and_raise_upstream(media: Path) -> None:
    fake = FakeYouTube()
    for _ in range(4):
        fake.drop_next("")
    with pytest.raises(UpstreamError):
        make_client(fake, retries=3).videos_insert(PAYLOAD, media)


def test_cancel_stops_the_upload_between_chunks(media: Path) -> None:
    import threading

    fake = FakeYouTube()
    cancel = threading.Event()

    def on_progress(sent: int, _total: int) -> None:
        if sent > 0:
            cancel.set()

    with pytest.raises(JobCancelled):
        make_client(fake).videos_insert(
            PAYLOAD, media, chunk_bytes=CHUNK, progress=on_progress, cancel=cancel
        )
    session = next(iter(fake.sessions.values()))
    assert len(session.data) < media.stat().st_size


# ------------------------------------------------------------------- lost response / dead session
def test_lost_response_is_recovered_without_re_uploading(media: Path) -> None:
    """The server committed the last chunk but the answer never arrived (the classic duplicate
    risk). A resume must recover the video resource and spend no second insert."""
    fake = FakeYouTube()
    state: dict[str, object] = {}
    fake.lose_response("upload_id=")
    with pytest.raises(UpstreamError):
        make_client(fake, retries=1).videos_insert(
            PAYLOAD, media, chunk_bytes=media.stat().st_size, resume_state=state
        )
    assert len(fake.videos) == 1, "the server did create the video"

    resource = make_client(fake).videos_insert(
        PAYLOAD, media, chunk_bytes=media.stat().st_size, resume_state=state
    )
    assert resource["id"] == fake.only_video()["id"]
    assert fake.units == 1600, "recovery must not cost another videos.insert"
    assert len(fake.sessions) == 1


def test_a_dead_session_raises_upload_session_lost(media: Path) -> None:
    fake = FakeYouTube()
    state: dict[str, object] = {}
    fake.drop_next("upload_id=", skip=1)
    with pytest.raises(UpstreamError):
        make_client(fake, retries=1).videos_insert(
            PAYLOAD, media, chunk_bytes=CHUNK, resume_state=state
        )
    fake.kill_sessions()
    with pytest.raises(UploadSessionLost):
        make_client(fake).videos_insert(PAYLOAD, media, chunk_bytes=CHUNK, resume_state=state)


def test_videos_list_finds_a_video_and_returns_none_for_an_unknown_id(media: Path) -> None:
    fake = FakeYouTube()
    client = make_client(fake)
    resource = client.videos_insert(PAYLOAD, media)
    assert client.videos_list(resource["id"])["id"] == resource["id"]
    assert client.videos_list("does-not-exist") is None


def test_contract_error_when_the_session_uri_is_missing(media: Path) -> None:
    fake = FakeYouTube()
    fake.fail_next("upload/youtube/v3/videos", 200, headers={}, body=b"{}")
    with pytest.raises(ContractError):
        make_client(fake).videos_insert(PAYLOAD, media)


# ---------------------------------------------------------------------------------- thumbnails
def test_thumbnails_set_stores_the_image(media: Path, tmp_path: Path) -> None:
    fake = FakeYouTube()
    client = make_client(fake)
    resource = client.videos_insert(PAYLOAD, media)
    jpg = tmp_path / "thumbnail.jpg"
    jpg.write_bytes(b"\xff\xd8\xff\xe0 fake jpeg")

    body = client.thumbnails_set(resource["id"], jpg)

    assert fake.thumbnails[resource["id"]] == jpg.read_bytes()
    assert resource["id"] in body["items"][0]["default"]["url"]
    assert fake.units == 1650


# --------------------------------------------------------------------------------------- quota
def test_reserve_quota_charges_before_the_call_and_refuses_over_the_limit(db) -> None:
    day = "2026-09-19"
    assert reserve_quota(db, "videos.insert", limit=3400, day=day) == 1600
    assert reserve_quota(db, "videos.insert", limit=3400, day=day) == 3200
    with pytest.raises(QuotaExceeded) as exc:
        reserve_quota(db, "videos.insert", limit=3400, day=day)
    assert db.quota_used(day) == 3200, "a refused reservation must be refunded"
    assert exc.value.retry_after_s and exc.value.retry_after_s > 0
    assert reserve_quota(db, "thumbnails.set", limit=3400, day=day) == 3250


# --------------------------------------------------------------------------------- credentials
def test_credentials_round_trip_is_0600(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cfg" / "youtube_token.json"
    monkeypatch.setenv("LW_YOUTUBE_TOKEN", str(path))
    assert load_credentials() is None and not youtube.have_credentials()

    credentials().save()
    assert path.stat().st_mode & 0o777 == 0o600
    loaded = load_credentials()
    assert isinstance(loaded, Credentials)
    assert loaded.refresh_token == "refresh-token-1"
    assert youtube.have_credentials()


def test_a_broken_token_file_is_an_error_not_an_absent_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "youtube_token.json"
    path.write_text('{"client_id": "x"}')
    monkeypatch.setenv("LW_YOUTUBE_TOKEN", str(path))
    with pytest.raises(CredentialInvalid):
        load_credentials()
    assert youtube.have_credentials() is False


def test_expiry_drives_the_refresh(media: Path) -> None:
    fake = FakeYouTube()
    creds = credentials(expiry=500.0)  # already expired against clock() == 1000
    client = YouTubeClient(creds, http=fake, sleep=lambda _s: None, clock=lambda: 1000.0)
    client.videos_insert(PAYLOAD, media)
    assert fake.refreshes == 1 and creds.expiry == 1000.0 + 3600


@pytest.mark.external
def test_real_youtube_requires_credentials() -> None:  # pragma: no cover - needs OAuth
    pytest.importorskip("google_auth_oauthlib")
    if not youtube.have_credentials():
        pytest.skip("no YouTube OAuth token on this machine")
    client = YouTubeClient(youtube.load_credentials())  # type: ignore[arg-type]
    assert client.videos_list("dQw4w9WgXcQ") is not None
