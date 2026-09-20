"""UPLOADING stage on the state machine (ARCHITECTURE §11.1, §14.3).

The pipeline, the database and the job workspace are real; only the network is the fake from
``tests/fakes/fake_youtube.py``. No test here renders anything: the packaged workspace is built
directly, which is exactly what the RENDERING stage leaves behind (and what its own slow tests
verify).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fakes.fake_youtube import FakeYouTube, credentials
from tests.publish.conftest import JobFixture

from loopwright.errors import ValidationFailure
from loopwright.pipeline import runner
from loopwright.pipeline.stages import package, render, upload
from loopwright.pipeline.states import JobState
from loopwright.publish import youtube
from loopwright.schema.spec import SceneSpec

PUBLISH_AT = "2099-01-01T14:00:00Z"
FINAL_BYTES = bytes(range(256)) * 2560  # 640 KiB, three 256 KiB chunks


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeYouTube:
    fake = FakeYouTube()
    monkeypatch.setattr(youtube, "default_http", lambda: fake)
    monkeypatch.setattr(upload, "load_credentials", lambda *a, **k: credentials())
    monkeypatch.setattr(youtube, "have_credentials", lambda *a, **k: True)

    def no_network(*_a: object, **_kw: object) -> None:  # pragma: no cover - a guard, not a path
        raise AssertionError("a test tried to open a real connection to the YouTube API")

    monkeypatch.setattr(youtube, "HttpxHttp", no_network)
    return fake


@pytest.fixture
def packaged(render_job: JobFixture) -> JobFixture:
    """The workspace a finished RENDERING stage leaves: final.mp4, thumbnail, metadata payload."""
    job = render_job
    job.db.update_job(job.id, publish_at=PUBLISH_AT)
    (job.dir / "render" / "final.mp4").write_bytes(FINAL_BYTES)
    (job.dir / "render" / "thumbnail.jpg").write_bytes(b"\xff\xd8\xff\xe0 fake jpeg")
    package.write_payload(job.ctx())
    spec = SceneSpec.load(job.dir / "spec.json")
    from loopwright.registry.dedup import open_registry

    open_registry(job.db, job.cfg).add(spec.slug, spec.dedup_text, job_id=job.id)
    job.db.transition(job.id, JobState.PACKAGED, {"by": "test"})
    return job


def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """256 KiB chunks and no backoff waits, so a torn upload is quick and deterministic."""
    monkeypatch.setattr(upload, "SESSION_WRITE_INTERVAL_S", 0.0)
    monkeypatch.setattr(youtube, "CHUNK_BYTES", 256 * 1024)
    monkeypatch.setattr(youtube, "BACKOFF_BASE_S", 0.0)


def upload_now(job: JobFixture, publish_at: str | None = None) -> dict[str, object]:
    upload.start_upload(job.db, job.id, publish_at, cfg=job.cfg)
    return runner.run_job(job.id, until="upload", ctx=job.ctx())


# --------------------------------------------------------------------------------- happy path
def test_packaged_to_scheduled(packaged: JobFixture, fake_api: FakeYouTube) -> None:
    result = upload_now(packaged)

    assert result["state"] == JobState.SCHEDULED
    assert runner.exit_code(result) == 0
    assert packaged.states()[-2:] == [JobState.UPLOADING, JobState.SCHEDULED]

    video = fake_api.only_video()
    assert bytes(next(iter(fake_api.sessions.values())).data) == FINAL_BYTES
    assert video["status"]["privacyStatus"] == "private"
    assert video["status"]["publishAt"] == PUBLISH_AT
    assert video["status"]["selfDeclaredMadeForKids"] is False
    assert video["status"]["containsSyntheticMedia"] is False
    assert video["snippet"]["categoryId"] == "10"
    assert video["snippet"]["defaultLanguage"] == "en"

    assert packaged.read("publish/upload.json")["id"] == video["id"]
    assert packaged.job().video_id == video["id"]
    assert not (packaged.dir / "publish" / "upload_session.json").exists()
    assert (
        fake_api.thumbnails[video["id"]] == (packaged.dir / "render" / "thumbnail.jpg").read_bytes()
    )

    rows = packaged.db.registry_rows(job_id=packaged.id)
    assert [r.status for r in rows] == ["scheduled"]
    assert rows[0].video_id == video["id"] and rows[0].published_at == PUBLISH_AT
    assert packaged.db.quota_used(youtube.quota_day()) == 1650


def test_synthetic_media_disclosure_follows_the_config(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    packaged.cfg.publish.contains_synthetic_media = True
    package.write_payload(packaged.ctx())  # the PACKAGED step is what bakes the policy in

    upload_now(packaged)

    assert fake_api.only_video()["status"]["containsSyntheticMedia"] is True


def test_publish_at_can_be_changed_at_upload_time(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    upload_now(packaged, "2099-06-05T09:30:00Z")

    assert packaged.job().publish_at == "2099-06-05T09:30:00Z"
    assert fake_api.only_video()["status"]["publishAt"] == "2099-06-05T09:30:00Z"


def test_a_second_run_does_not_upload_twice(packaged: JobFixture, fake_api: FakeYouTube) -> None:
    upload_now(packaged)
    video_id = packaged.job().video_id
    packaged.db.transition(packaged.id, JobState.UPLOADING, {"by": "test", "why": "crash-resume"})

    result = runner.run_job(packaged.id, until="upload", ctx=packaged.ctx())

    assert result["state"] == JobState.SCHEDULED
    assert packaged.job().video_id == video_id
    assert len(fake_api.videos) == 1
    assert packaged.db.quota_used(youtube.quota_day()) == 1650, "no second insert, no second set"


# ------------------------------------------------------------------------------------- quota
def test_quota_refusal_parks_the_job_in_waiting_quota(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    packaged.cfg.publish.daily_quota_units = 1000  # less than one videos.insert

    result = upload_now(packaged)

    assert result["state"] == JobState.WAITING_QUOTA
    assert runner.exit_code(result) == 4
    assert result["flags"]["quota"]["stage"] == JobState.UPLOADING
    assert not fake_api.videos and not fake_api.sessions
    assert packaged.db.quota_used(youtube.quota_day()) == 0, "a refused reservation is refunded"
    assert not (packaged.dir / "publish" / "upload.json").exists()


def test_quota_left_over_from_earlier_uploads_counts(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    packaged.cfg.publish.daily_quota_units = 3400
    packaged.db.quota_add(youtube.quota_day(), 1600)  # one upload already today

    assert upload_now(packaged)["state"] == JobState.SCHEDULED
    assert packaged.db.quota_used(youtube.quota_day()) == 3250


# ------------------------------------------------------------- crash / lost response / recovery
def test_a_torn_upload_resumes_from_the_session_file(
    packaged: JobFixture, fake_api: FakeYouTube, monkeypatch: pytest.MonkeyPatch
) -> None:
    small_chunks(monkeypatch)
    fake_api.go_offline("upload_id=", skip=1)  # the network dies after the first chunk

    first = upload_now(packaged)

    assert first["state"] == JobState.FAILED
    session = packaged.read("publish/upload_session.json")
    assert session["session_uri"] and 0 < int(session["uploaded"]) < len(FINAL_BYTES)

    fake_api.go_online()
    second = runner.run_job(packaged.id, until="upload", ctx=packaged.ctx())

    assert second["state"] == JobState.SCHEDULED
    assert bytes(next(iter(fake_api.sessions.values())).data) == FINAL_BYTES
    assert packaged.db.quota_used(youtube.quota_day()) == 1650, "the resume reuses the session"


def test_a_lost_response_is_recovered_without_a_second_upload(
    packaged: JobFixture, fake_api: FakeYouTube, monkeypatch: pytest.MonkeyPatch
) -> None:
    small_chunks(monkeypatch)
    fake_api.lose_response("upload_id=", skip=2)  # the final chunk commits, the answer is lost
    fake_api.go_offline("upload_id=")  # ... and the connection stays down through the retries

    first = upload_now(packaged)

    assert first["state"] == JobState.FAILED
    assert len(fake_api.videos) == 1, "the video does exist on the channel"
    assert (packaged.dir / "publish" / "upload_session.json").is_file()
    assert not (packaged.dir / "publish" / "upload.json").exists()

    fake_api.go_online()
    second = runner.run_job(packaged.id, until="upload", ctx=packaged.ctx())

    assert second["state"] == JobState.SCHEDULED
    assert len(fake_api.videos) == 1, "recovery must never create a duplicate video"
    assert packaged.job().video_id == fake_api.only_video()["id"]
    assert packaged.db.quota_used(youtube.quota_day()) == 1650


def test_a_dead_session_fails_loudly_instead_of_re_uploading(
    packaged: JobFixture, fake_api: FakeYouTube, monkeypatch: pytest.MonkeyPatch
) -> None:
    small_chunks(monkeypatch)
    fake_api.go_offline("upload_id=", skip=1)
    upload_now(packaged)
    fake_api.go_online()
    fake_api.kill_sessions()
    videos_before = len(fake_api.videos)

    result = runner.run_job(packaged.id, until="upload", ctx=packaged.ctx())

    assert result["state"] == JobState.FAILED
    assert "studio.youtube.com" in str(result["error"])
    assert "upload_session.json" in str(result["error"])
    assert len(fake_api.videos) == videos_before, "no blind re-upload"
    assert (packaged.dir / "publish" / "upload_session.json").is_file()


# ------------------------------------------------------------------------------ preconditions
def test_upload_without_a_final_render_fails_with_a_hint(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    (packaged.dir / "render" / "final.mp4").unlink()

    result = upload_now(packaged)

    assert result["state"] == JobState.FAILED
    assert "lw render" in str(result["error"])


def test_upload_without_a_metadata_payload_fails(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    (packaged.dir / "publish" / "metadata.json").write_text('{"plan": {}}')

    result = upload_now(packaged)

    assert result["state"] == JobState.FAILED
    assert "snippet" in str(result["error"])


def test_a_failing_thumbnail_does_not_lose_the_upload(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    fake_api.fail_next("thumbnails/set", 400)

    result = upload_now(packaged)

    assert result["state"] == JobState.SCHEDULED
    assert packaged.job().video_id
    assert packaged.read("publish/upload.json")["id"] == packaged.job().video_id
    errors = [e["message"] for e in packaged.events("error")]
    assert any("thumbnails.set" in m for m in errors)


def test_the_stage_refuses_without_a_token(
    packaged: JobFixture, fake_api: FakeYouTube, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upload, "load_credentials", lambda *a, **k: None)
    packaged.db.transition(packaged.id, JobState.UPLOADING, {"by": "test"})

    result = runner.run_job(packaged.id, until="upload", ctx=packaged.ctx())

    assert result["state"] == JobState.FAILED
    assert "OAuth token" in str(result["error"])


# ------------------------------------------------------------------------------- transitions
def test_start_upload_needs_a_packaged_job(packaged: JobFixture, fake_api: FakeYouTube) -> None:
    packaged.db.transition(packaged.id, JobState.AWAITING_APPROVAL, {"by": "test"})
    with pytest.raises(ValidationFailure, match="lw render"):
        upload.start_upload(packaged.db, packaged.id, cfg=packaged.cfg)


def test_start_upload_refuses_without_credentials(
    packaged: JobFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(youtube, "have_credentials", lambda *a, **k: False)
    with pytest.raises(ValidationFailure, match="OAuth token"):
        upload.start_upload(packaged.db, packaged.id, cfg=packaged.cfg)


def test_start_upload_rejects_a_past_publish_at(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    with pytest.raises(ValidationFailure, match="past"):
        upload.start_upload(packaged.db, packaged.id, "2020-01-01T00:00:00Z", cfg=packaged.cfg)


def test_start_upload_falls_back_to_the_next_free_slot(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    packaged.db.update_job(packaged.id, publish_at=None)

    job = upload.start_upload(packaged.db, packaged.id, cfg=packaged.cfg)

    assert job.state is JobState.UPLOADING
    assert job.publish_at and job.publish_at.endswith("Z")


def test_start_render_re_enters_rendering_from_packaged(packaged: JobFixture) -> None:
    job = render.start_render(packaged.db, packaged.id, hours=10)

    assert job.state is JobState.RENDERING
    assert packaged.job().flags["render_hours"] == 10


def test_start_render_rejects_an_unsupported_duration(packaged: JobFixture) -> None:
    with pytest.raises(ValidationFailure, match="--hours"):
        render.start_render(packaged.db, packaged.id, hours=5)


def test_start_render_points_at_approve_from_awaiting_approval(packaged: JobFixture) -> None:
    packaged.db.transition(packaged.id, JobState.AWAITING_APPROVAL, {"by": "test"})
    with pytest.raises(ValidationFailure, match="lw approve"):
        render.start_render(packaged.db, packaged.id)


# ------------------------------------------------------------------------------ the payload
def test_write_payload_keeps_the_metadata_stage_document(packaged: JobFixture) -> None:
    meta = packaged.dir / "publish" / "metadata.json"
    doc = json.loads(meta.read_text())
    doc["plan"]["title"] = "written by the METADATA stage"
    meta.write_text(json.dumps(doc))

    package.write_payload(packaged.ctx())

    after = json.loads(meta.read_text())
    assert after["plan"]["title"] == "written by the METADATA stage"
    assert set(after) >= {"plan", "snippet", "status", "category_id", "production_note"}


def test_build_request_uses_the_current_publish_at(packaged: JobFixture) -> None:
    packaged.db.update_job(packaged.id, publish_at="2099-02-02T08:00:00Z")

    body = upload.build_request(packaged.ctx())

    assert body["status"]["publishAt"] == "2099-02-02T08:00:00Z"
    assert set(body) == {"snippet", "status"}, "only what videos.insert accepts"


def test_payload_files_never_contain_credentials(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    upload_now(packaged)
    for name in ("publish/metadata.json", "publish/upload.json"):
        text = (packaged.dir / name).read_text().lower()
        assert "refresh-token" not in text and "access-token" not in text
        assert "bearer" not in text and "client_secret" not in text


def test_the_workspace_path_of_the_session_file_is_fixed() -> None:
    assert upload.SESSION_FILE == "publish/upload_session.json"
    assert upload.UPLOAD_FILE == "publish/upload.json"
    assert Path(upload.UPLOAD_FILE).parent.name == "publish"


def test_start_upload_lets_the_runner_resume_a_failed_upload(
    packaged: JobFixture, fake_api: FakeYouTube
) -> None:
    packaged.db.set_flags(packaged.id, failed_in=str(JobState.UPLOADING))
    packaged.db.transition(packaged.id, JobState.FAILED, {"by": "test"}, error="boom")

    job = upload.start_upload(packaged.db, packaged.id, cfg=packaged.cfg)

    assert job.state is JobState.FAILED, "the runner re-enters UPLOADING itself"
    assert runner.run_job(packaged.id, until="upload", ctx=packaged.ctx())["state"] == (
        JobState.SCHEDULED
    )


def test_start_render_lets_the_runner_resume_a_cancelled_render(packaged: JobFixture) -> None:
    packaged.db.set_flags(packaged.id, cancelled_in=str(JobState.RENDERING))
    packaged.db.transition(packaged.id, JobState.CANCELLED, {"by": "test"})

    job = render.start_render(packaged.db, packaged.id, hours=8)

    assert job.state is JobState.CANCELLED
    assert packaged.job().flags["render_hours"] == 8
