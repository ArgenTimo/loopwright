"""HTTP API of the local UI (ARCHITECTURE §21.3).

Shape tests build jobs directly (no worker round trip) and assert the documented JSON; the
journey test at the bottom is M8 DoD (a): create → events → preview → revise → stop → resume →
render → download, over the fake `claude` CLI.
"""

from __future__ import annotations

import json

import pytest

from loopwright.config import Config
from loopwright.pipeline.db import JobRow
from loopwright.pipeline.states import JobState
from loopwright.ui.api import stage_detail

JOB_KEYS = {
    "id",
    "slug",
    "title",
    "purpose",
    "state",
    "stage_detail",
    "created_at",
    "updated_at",
    "flags",
    "has_preview",
    "has_final",
    "error",
    "queued",
}


def _row(**kw) -> JobRow:
    base = {
        "id": "20260919-test-0001",
        "slug": "test",
        "title": None,
        "state": JobState.CREATED,
        "purpose": "focus",
        "prompt": "a quiet greenhouse\nsecond line",
        "created_at": "2026-09-19T10:00:00Z",
        "updated_at": "2026-09-19T10:00:00Z",
    }
    return JobRow(**{**base, **kw})


# ----------------------------------------------------------------------------------- shapes
def test_job_json_has_exactly_the_documented_keys(ui):
    job_id = ui.pipe.new_job("a quiet greenhouse at dusk")
    body = ui.client.get("/api/jobs").json()[0]
    assert set(body) == JOB_KEYS
    assert body["id"] == job_id
    assert body["state"] == "CREATED" and body["queued"] is False
    assert body["has_preview"] is False and body["has_final"] is False
    assert body["title"] == "a quiet greenhouse at dusk"  # until METADATA writes the real one


def test_job_list_is_newest_first(ui):
    first = ui.pipe.new_job("first prompt")
    second = ui.pipe.new_job("second prompt")
    assert [j["id"] for j in ui.jobs()][:2] == [second, first]


@pytest.mark.parametrize(
    ("state", "flags", "expected"),
    [
        (JobState.AUTHOR, {}, "AUTHOR"),
        (JobState.AUTHOR, {"revise_note": "brighter"}, "AUTHOR (revision)"),
        (JobState.CRITIQUE, {"critique_round": 1}, "CRITIQUE r2/3"),
        (JobState.CRITIQUE, {"critique_round": 3, "critique_cycle_start": 2}, "CRITIQUE r2/3"),
        (
            JobState.WAITING_QUOTA,
            {"quota": {"retry_at": "2026-09-19T21:50:00Z"}},
            "WAITING_QUOTA until 21:50Z",
        ),
        (JobState.CANCELLED, {"cancelled_in": "AUTHOR"}, "CANCELLED in AUTHOR"),
        (JobState.FAILED, {"failed_in": "CHECK"}, "FAILED in CHECK"),
        (JobState.CHECK, {"check_failures": 2}, "CHECK retry 2"),
        (JobState.RENDERING, {"render_hours": 1}, "RENDERING 1 h"),
        (JobState.AWAITING_APPROVAL, {}, "AWAITING_APPROVAL"),
    ],
)
def test_stage_detail_is_a_short_human_string(state, flags, expected):
    assert stage_detail(_row(state=state, flags=flags), Config()) == expected


def test_job_json_reports_artifacts_that_exist(ui):
    job_id = ui.pipe.new_job()
    (ui.pipe.job_dir(job_id) / "preview" / "preview.mp4").write_bytes(b"mp4")
    (ui.pipe.job_dir(job_id) / "render" / "final.mp4").write_bytes(b"mp4")
    job = ui.client.get(f"/api/jobs/{job_id}").json()
    assert (job["has_preview"], job["has_final"]) == (True, True)


def test_job_detail_carries_review_llm_artifacts_and_events_seq(ui):
    job_id = ui.pipe.new_job()
    jd = ui.pipe.job_dir(job_id)
    (jd / "preview" / "contact.png").write_bytes(b"png")
    (jd / "preview" / "preview.mp4").write_bytes(b"mp4")
    (jd / "reports" / "check.json").write_text("{}")  # not servable, must not be listed
    (jd / "llm" / "01_spec_writer.json").write_text(
        json.dumps(
            {
                "seq": 1,
                "role": "spec_writer",
                "status": "ok",
                "num_turns": 3,
                "duration_s": 1.5,
                "started_at": "2026-09-19T10:00:01+00:00",
            }
        )
    )
    seq = ui.pipe.db.add_event(job_id, "progress", {"stage": "SPEC", "current": 1, "total": 2})

    detail = ui.job(job_id)
    assert set(detail) >= JOB_KEYS
    assert detail["artifacts"] == ["preview/contact.png", "preview/preview.mp4"]
    assert detail["llm"] == [
        {
            "seq": 1,
            "role": "spec_writer",
            "status": "ok",
            "turns": 3,
            "duration_s": 1.5,
            "ts": "2026-09-19T10:00:01+00:00",
            "retry": False,
            "error": None,
        }
    ]
    assert detail["events_seq"] == seq
    assert detail["review"]["job"]["id"] == job_id
    assert detail["review"]["suggested_publish_at"].endswith("Z")


def test_unknown_job_is_404_everywhere(ui):
    assert ui.client.get("/api/jobs/nope").status_code == 404
    for path in ("stop", "resume", "revise", "render", "upload"):
        r = ui.client.post(f"/api/jobs/nope/{path}", json={"note": "x", "hours": 1})
        assert r.status_code == 404, path


def test_create_validates_its_body(ui):
    assert ui.client.post("/api/jobs", json={}).status_code == 422
    assert ui.client.post("/api/jobs", json={"prompt": ""}).status_code == 422
    assert ui.client.post("/api/jobs", json={"prompt": "   "}).status_code == 422
    assert ui.client.post("/api/jobs", json={"prompt": "x", "purpose": "party"}).status_code == 422
    assert ui.client.post("/api/jobs", json={"prompt": "x", "hours": 7}).status_code == 422


def test_serves_the_frontend_at_the_root(ui):
    r = ui.client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")


# ------------------------------------------------------------------------------ capabilities
def test_capabilities_reflect_the_token_file_and_the_env_var(ui, monkeypatch, tmp_path):
    assert ui.client.get("/api/capabilities").json() == {"youtube": False, "freesound": False}
    monkeypatch.setenv(ui.pipe.cfg.freesound.api_key_env, "key-123")
    assert ui.client.get("/api/capabilities").json()["freesound"] is True

    token = tmp_path / "home" / ".config" / "loopwright" / "youtube_token.json"
    token.parent.mkdir(parents=True)
    token.write_text("{}")
    assert ui.client.get("/api/capabilities").json() == {"youtube": True, "freesound": True}


def test_upload_is_409_without_a_youtube_token(ui):
    job_id = ui.pipe.new_job()
    r = ui.client.post(f"/api/jobs/{job_id}/upload", json={"publish_at": "2099-01-01T14:00:00Z"})
    assert r.status_code == 409 and "YouTube" in r.json()["detail"]


def test_upload_with_a_token_still_refuses_a_job_that_is_not_packaged(ui, tmp_path):
    token = tmp_path / "home" / ".config" / "loopwright" / "youtube_token.json"
    token.parent.mkdir(parents=True)
    token.write_text("{}")
    job_id = ui.pipe.new_job()
    r = ui.client.post(f"/api/jobs/{job_id}/upload", json={})
    assert r.status_code == 409 and "PACKAGED" in r.json()["detail"]


# ----------------------------------------------------------------------------------- assets
def test_asset_approve_marks_the_asset_and_404s_for_unknown_ids(ui, monkeypatch):
    from loopwright.audio.assets import AssetLibrary

    approved: list[str] = []

    class FakeInfo:
        status = "approved"

    def approve(self, asset_id):
        if asset_id == "nope":
            raise KeyError(asset_id)
        approved.append(asset_id)
        return FakeInfo()

    monkeypatch.setattr(AssetLibrary, "approve", approve)
    r = ui.client.post("/api/assets/fs-12345/approve")
    assert r.status_code == 200 and r.json() == {"asset_id": "fs-12345", "status": "approved"}
    assert approved == ["fs-12345"]
    assert ui.client.post("/api/assets/nope/approve").status_code == 404


# ------------------------------------------------------------------------- gate interactions
def test_revise_needs_a_scene_and_the_right_state(ui):
    job_id = ui.pipe.new_job()
    r = ui.client.post(f"/api/jobs/{job_id}/revise", json={"note": "brighter"})
    assert r.status_code == 409 and "CREATED" in r.json()["detail"]
    assert ui.client.post(f"/api/jobs/{job_id}/revise", json={"note": ""}).status_code == 422


def test_resume_refuses_a_job_that_is_not_resumable(ui):
    job_id = ui.pipe.new_job()
    ui.pipe.db.transition(job_id, JobState.REJECTED, {"by": "test"})
    r = ui.client.post(f"/api/jobs/{job_id}/resume")
    assert r.status_code == 409 and "REJECTED" in r.json()["detail"]


def test_stop_refuses_a_job_that_is_already_terminal(ui):
    job_id = ui.pipe.new_job()
    ui.pipe.db.transition(job_id, JobState.FAILED, {"by": "test"})
    r = ui.client.post(f"/api/jobs/{job_id}/stop")
    assert r.status_code == 409


def test_render_refuses_a_job_that_has_not_been_through_the_gate(ui):
    job_id = ui.pipe.new_job()
    r = ui.client.post(f"/api/jobs/{job_id}/render", json={"hours": 1})
    assert r.status_code == 409 and "cannot be rendered" in r.json()["detail"]


def test_render_approves_the_job_and_queues_it(ui, fast_heavy, render_stage):
    render_stage(steps=1)
    job_id = ui.pipe.new_job()
    ui.pipe.db.transition(job_id, JobState.AWAITING_APPROVAL, {"by": "test"})
    r = ui.client.post(f"/api/jobs/{job_id}/render", json={"hours": 1})
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["not_implemented"] is False  # the M6 stage is registered
    assert body["flags"]["render_hours"] == 1
    ui.wait_state(job_id, "PACKAGED")
    assert ui.row(job_id).publish_at  # approval picked a slot
    assert ui.row(job_id).error is None


def test_render_of_a_stage_that_does_not_exist_yet_is_accepted_and_says_so(
    ui, fast_heavy, render_stage, monkeypatch
):
    """A milestone that is not written yet must not fail the job: the API answers 202 with
    ``not_implemented`` (the runner's own refusal reaches the UI as an event, see test_worker)."""
    from loopwright.ui import api as api_module

    render_stage(steps=1)
    monkeypatch.setattr(api_module, "stage_implemented", lambda state: False)
    job_id = ui.pipe.new_job()
    ui.pipe.db.transition(job_id, JobState.AWAITING_APPROVAL, {"by": "test"})
    r = ui.client.post(f"/api/jobs/{job_id}/render", json={"hours": 1})
    assert r.status_code == 202 and r.json()["not_implemented"] is True


def test_render_hours_default_to_the_spec(ui, fast_heavy, render_stage):
    render_stage(steps=1)
    job_id = ui.pipe.new_job()
    (ui.pipe.job_dir(job_id) / "spec.json").write_text(json.dumps({"duration_hours": 10}))
    ui.pipe.db.transition(job_id, JobState.AWAITING_APPROVAL, {"by": "test"})
    r = ui.client.post(f"/api/jobs/{job_id}/render", json={})
    assert r.status_code == 202 and r.json()["flags"]["render_hours"] == 10


# --------------------------------------------------------------------------- worker handover
def test_a_job_created_in_the_ui_is_visible_to_lw_status(ui, fast_heavy, cli_runner):
    from loopwright.cli import app as cli_app

    job_id = ui.create("a quiet greenhouse at dusk", purpose="relax", hours=3)
    result = cli_runner.invoke(cli_app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    listed = {j["id"]: j for j in json.loads(result.stdout)}
    assert job_id in listed
    assert listed[job_id]["purpose"] == "relax"
    assert listed[job_id]["flags"]["requested_hours"] == 3
    assert ui.client.post(f"/api/jobs/{job_id}/stop").status_code == 200


def test_a_job_created_by_the_cli_is_listed_by_the_ui(ui, cli_runner):
    from loopwright.cli import app as cli_app

    result = cli_runner.invoke(cli_app, ["new", "rain on a hut", "--run-until", "none"])
    assert result.exit_code == 0, result.output
    job_id = result.stdout.split()[1]
    assert job_id in [j["id"] for j in ui.jobs()]


# ------------------------------------------------------------------------------- DoD (a)
@pytest.mark.slow
def test_journey_create_events_preview_revise_stop_resume_render_download(
    ui, fast_heavy, render_stage
):
    render_stage(steps=2)
    job_id = ui.create("night shift in an orbital observatory, for focus", purpose="focus")

    # --- the stream tells the whole story, no polling
    events = ui.stream(
        job_id, lambda e, _: e["event"] == "state" and e["data"]["to"] == "AWAITING_APPROVAL"
    )
    states = [e["data"]["to"] for e in events if e["event"] == "state"]
    assert states == [
        "CREATED",
        "SPEC",
        "DEDUP",
        "AUTHOR",
        "CHECK",
        "CRITIQUE",
        "AUDIO",
        "AUDIO_QC",
        "METADATA",
        "AWAITING_APPROVAL",
    ]
    assert [e["id"] for e in events] == sorted(e["id"] for e in events)
    artifacts = [e["data"]["path"] for e in events if e["event"] == "artifact"]
    assert "preview/preview.mp4" in artifacts and "preview/contact.png" in artifacts
    assert {e["event"] for e in events} >= {"state", "progress", "artifact", "llm"}

    detail = ui.job(job_id)
    assert detail["has_preview"] is True
    assert "preview/preview.mp4" in detail["artifacts"]
    assert [c["role"] for c in detail["llm"]] == [
        "spec_writer",
        "scene_author",
        "critic",
        "metadata_writer",
    ]
    assert ui.client.get(f"/files/jobs/{job_id}/preview/preview.mp4").status_code == 200

    # --- revise: the prompt text becomes the revision note, the job re-enters AUTHOR
    ui.pipe.claude.scenario("scene_reviser:hang,ok")  # hangs so Stop has something to cancel
    r = ui.client.post(f"/api/jobs/{job_id}/revise", json={"note": "warmer console lights"})
    assert r.status_code == 202, r.text
    assert ui.row(job_id).flags["revise_note"] == "warmer console lights"
    ui.wait_state(job_id, "AUTHOR")

    # --- stop in the middle of the revision
    r = ui.client.post(f"/api/jobs/{job_id}/stop")
    assert r.status_code == 200 and r.json()["state"] == "CANCELLED"
    assert r.json()["stage_detail"] == "CANCELLED in AUTHOR"
    assert (ui.pipe.job_dir(job_id) / "spec.json").is_file()  # workspace kept

    # --- resume finishes the revision
    ui.pipe.claude.scenario("ok")
    assert ui.client.post(f"/api/jobs/{job_id}/resume").status_code == 202
    ui.wait_state(job_id, "AWAITING_APPROVAL", timeout_s=120)
    assert ui.pipe.states(job_id)[-2:] == ["METADATA", "AWAITING_APPROVAL"]

    # --- save video (1 h) → PACKAGED, then download final.mp4
    r = ui.client.post(f"/api/jobs/{job_id}/render", json={"hours": 1})
    assert r.status_code == 202 and r.json()["not_implemented"] is False
    ui.wait_state(job_id, "PACKAGED", timeout_s=60)
    assert ui.row(job_id).publish_at  # approval scheduled it
    progress = [e.detail for e in ui.pipe.db.events(job_id, kinds={"render_progress"})]
    assert [p["phase"] for p in progress] == ["frames", "frames", "mux"]

    r = ui.client.get(f"/files/jobs/{job_id}/render/final.mp4?download=1")
    assert r.status_code == 200
    assert r.headers["content-type"] == "video/mp4"
    assert "attachment" in r.headers["content-disposition"]
    assert r.content == (ui.pipe.job_dir(job_id) / "render" / "final.mp4").read_bytes()
    assert not list(ui.pipe.job_dir(job_id).rglob("*.part"))
    assert ui.job(job_id)["has_final"] is True


class TestPortInUse:
    """`lw ui` must claim the port before it announces the URL.

    A neighbouring project was serving 127.0.0.1:8765 on the developer's machine. The command
    printed "Loopwright UI on http://127.0.0.1:8765", sending the human to somebody else's page,
    and only then died with a raw errno from uvicorn.
    """

    def test_a_busy_port_is_refused_by_name_before_any_url_is_printed(self, cli_runner) -> None:
        import socket

        from loopwright.cli import app

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
            held.bind(("127.0.0.1", 0))
            held.listen(1)
            port = held.getsockname()[1]
            result = cli_runner.invoke(app, ["ui", "--port", str(port)])

        assert result.exit_code == 1
        assert f"port {port} is already in use" in result.output
        assert f"--port {port + 1}" in result.output  # tells the human what to do instead
        assert "Loopwright UI on" not in result.output  # never claims a URL it does not own

    def test_a_free_port_is_accepted(self, monkeypatch) -> None:
        from loopwright.cli import _port_holder

        with __import__("socket").socket() as s:
            s.bind(("127.0.0.1", 0))
            free = s.getsockname()[1]
        assert _port_holder(free) is None
