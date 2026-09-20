"""Read-only artifact serving and its allowlist (ARCHITECTURE §21.3, §21.5).

The security property under test: nothing outside ``jobs/<id>/`` can be read through the UI, and
inside it only the preview artifacts, ``render/final.mp4`` and ``render/thumbnail.jpg``.
"""

from __future__ import annotations

import pytest

from loopwright.ui.files import is_allowed, resolve_job_file

TRAVERSAL = [
    "../../loopwright.toml",
    "../../../etc/passwd",
    "preview/../../../loopwright.toml",
    "preview/../../secret.txt",
    "/etc/passwd",
    "//etc/passwd",
    "preview/./../../loopwright.toml",
]
NOT_ALLOWLISTED = [
    "spec.json",
    "reports/check.json",
    "scene/scene.py",
    "llm/01_spec_writer.json",
    "render/loop.mp4",
    "render/audio.flac",
    "publish/upload.json",
    "preview",  # a directory, and no suffix
    "preview/notes.txt",
]


@pytest.fixture
def served(ui):
    """A job with one file of every servable kind."""
    job_id = ui.pipe.new_job()
    jd = ui.pipe.job_dir(job_id)
    (jd / "preview" / "contact.png").write_bytes(b"\x89PNG\r\n\x1a\n contact")
    (jd / "preview" / "preview.mp4").write_bytes(b"fake mp4 bytes" * 100)
    (jd / "preview" / "audio_excerpt.flac").write_bytes(b"fLaC fake")
    (jd / "render" / "final.mp4").write_bytes(b"fake final mp4" * 100)
    (jd / "render" / "thumbnail.jpg").write_bytes(b"\xff\xd8\xff jpeg")
    (jd / "reports" / "check.json").write_text('{"passed": true}')
    (jd / "scene" / "scene.py").write_text("# secret code\n")
    (ui.pipe.root / "secret.txt").write_text("not part of any job")
    return job_id


@pytest.mark.parametrize(
    ("rel", "content_type"),
    [
        ("preview/contact.png", "image/png"),
        ("preview/preview.mp4", "video/mp4"),
        ("preview/audio_excerpt.flac", "audio/flac"),
        ("render/final.mp4", "video/mp4"),
        ("render/thumbnail.jpg", "image/jpeg"),
    ],
)
def test_serves_the_allowlisted_artifacts_with_their_content_type(ui, served, rel, content_type):
    r = ui.client.get(f"/files/jobs/{served}/{rel}")
    assert r.status_code == 200
    assert r.headers["content-type"] == content_type
    assert r.content == (ui.pipe.job_dir(served) / rel).read_bytes()
    assert "attachment" not in r.headers.get("content-disposition", "")


def test_mp4_is_range_seekable(ui, served):
    r = ui.client.get(f"/files/jobs/{served}/preview/preview.mp4", headers={"Range": "bytes=0-9"})
    assert r.status_code == 206
    assert r.headers["accept-ranges"] == "bytes"
    assert r.content == b"fake mp4 b"


def test_download_flag_sets_content_disposition(ui, served):
    r = ui.client.get(f"/files/jobs/{served}/render/final.mp4?download=1")
    assert r.status_code == 200
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("attachment") and f"{served}-final.mp4" in disposition


@pytest.mark.parametrize("rel", TRAVERSAL)
def test_path_traversal_is_rejected(ui, served, rel):
    assert ui.client.get(f"/files/jobs/{served}/{rel}").status_code == 404
    assert resolve_job_file(ui.paths, served, rel) is None
    assert (ui.pipe.root / "secret.txt").is_file()  # still there, and never served


@pytest.mark.parametrize("rel", NOT_ALLOWLISTED)
def test_files_outside_the_allowlist_are_rejected(ui, served, rel):
    assert ui.client.get(f"/files/jobs/{served}/{rel}").status_code == 404
    assert is_allowed(rel) is False


def test_a_symlink_out_of_the_job_directory_is_rejected(ui, served):
    escape = ui.pipe.job_dir(served) / "preview" / "escape.png"
    escape.symlink_to(ui.pipe.root / "secret.txt")
    assert escape.is_file()  # the link itself resolves...
    assert resolve_job_file(ui.paths, served, "preview/escape.png") is None  # ...but is refused
    assert ui.client.get(f"/files/jobs/{served}/preview/escape.png").status_code == 404


def test_a_symlinked_job_directory_is_rejected(ui, served, tmp_path):
    """A job workspace that is itself a link out of jobs/ is not served (§21.5)."""
    outside = tmp_path / "elsewhere"
    (outside / "preview").mkdir(parents=True)
    (outside / "preview" / "contact.png").write_bytes(b"png")
    link_id = "20990101-linked-0000"
    (ui.paths.jobs / link_id).symlink_to(outside, target_is_directory=True)
    ui.pipe.db.insert_job(
        ui.pipe.db.get_job(served).__class__(**{**ui.row(served).__dict__, "id": link_id})
    )
    assert resolve_job_file(ui.paths, link_id, "preview/contact.png") is None
    assert ui.client.get(f"/files/jobs/{link_id}/preview/contact.png").status_code == 404


def test_unknown_job_and_missing_file_are_404(ui, served):
    assert ui.client.get("/files/jobs/nope/preview/contact.png").status_code == 404
    assert ui.client.get(f"/files/jobs/{served}/preview/missing.png").status_code == 404


def test_there_is_no_directory_listing(ui, served):
    assert ui.client.get(f"/files/jobs/{served}/preview/").status_code == 404
    assert ui.client.get(f"/files/jobs/{served}/").status_code == 404
