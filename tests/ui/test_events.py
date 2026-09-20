"""SSE stream (ARCHITECTURE §21.3): replay, live tail, ``Last-Event-ID``, keep-alive, close.

The UI never polls for progress, so everything the pipeline records has to come out of this one
endpoint, in order, with resumable ids.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from loopwright.pipeline.db import EventRow
from loopwright.pipeline.states import JobState
from loopwright.ui import events as sse


def _row(seq=7, kind="progress", detail=None, frm=None, to=None) -> EventRow:
    return EventRow(
        seq=seq,
        job_id="job-1",
        ts="2026-09-19T10:00:00Z",
        kind=kind,
        from_state=frm,
        to_state=to,
        detail=detail or {},
    )


# ------------------------------------------------------------------------------- wire format
def test_state_events_carry_from_to_and_detail():
    row = _row(kind="state", frm="AUTHOR", to="CHECK", detail={"by": "runner"})
    assert sse.event_data(row) == {
        "seq": 7,
        "ts": "2026-09-19T10:00:00Z",
        "from": "AUTHOR",
        "to": "CHECK",
        "detail": {"by": "runner"},
    }


def test_other_events_are_their_detail():
    row = _row(kind="progress", detail={"stage": "CHECK", "current": 3, "total": 8})
    assert sse.event_data(row) == {
        "seq": 7,
        "ts": "2026-09-19T10:00:00Z",
        "stage": "CHECK",
        "current": 3,
        "total": 8,
    }


def test_the_frame_is_id_event_data_and_one_line_of_json():
    text = sse.format_event(_row(kind="error", detail={"stage": "CHECK", "message": "a\nb"}))
    head, _, body = text.partition("\n\n")
    lines = head.splitlines()
    assert lines[0] == "id: 7"
    assert lines[1] == "event: error"
    assert len(lines) == 3 and lines[2].startswith("data: ")
    assert json.loads(lines[2][6:])["message"] == "a\nb"
    assert body == ""


def test_last_event_id_comes_from_the_header_or_the_query():
    from starlette.requests import Request

    def request(headers):
        scope = {"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}
        return Request(scope)

    assert sse.parse_last_event_id(request({"last-event-id": "42"})) == 42
    assert sse.parse_last_event_id(request({}), "17") == 17
    assert sse.parse_last_event_id(request({"last-event-id": "nonsense"})) is None
    assert sse.parse_last_event_id(request({}), None) is None
    assert sse.parse_last_event_id(request({"last-event-id": "42"}), "1") == 42  # header wins


# ----------------------------------------------------------------------------------- the API
def test_events_of_an_unknown_job_are_404(ui):
    assert ui.client.get("/api/jobs/nope/events").status_code == 404


def test_replays_history_then_tails_live_events(ui):
    job_id = ui.pipe.new_job()
    for i in range(3):
        ui.pipe.db.add_event(job_id, "progress", {"stage": "SPEC", "current": i, "total": 3})

    def later() -> None:
        time.sleep(0.3)  # long enough that the replay is already on the wire
        ui.pipe.db.add_event(job_id, "artifact", {"path": "spec.json"})
        ui.pipe.db.close()

    thread = threading.Thread(target=later)
    thread.start()
    try:
        events = ui.stream(job_id, lambda e, _: e["event"] == "artifact", timeout_s=30)
    finally:
        thread.join(10)
    kinds = [e["event"] for e in events]
    assert kinds == ["state", "progress", "progress", "progress", "artifact"]  # state = created
    assert [e["data"]["current"] for e in events if e["event"] == "progress"] == [0, 1, 2]
    assert [e["id"] for e in events] == sorted(e["id"] for e in events)
    assert events[-1]["data"]["path"] == "spec.json"


def test_last_event_id_resumes_without_repeating(ui):
    job_id = ui.pipe.new_job()
    seqs = [ui.pipe.db.add_event(job_id, "progress", {"n": i}) for i in range(4)]
    after = seqs[1]

    header = ui.stream(
        job_id,
        lambda e, _: e["data"].get("n") == 3,
        headers={"Last-Event-ID": str(after)},
        timeout_s=20,
    )
    assert [e["data"]["n"] for e in header] == [2, 3]
    assert min(e["id"] for e in header) > after

    query = ui.stream(job_id, lambda e, _: e["data"].get("n") == 3, last_event_id=after)
    assert [e["data"]["n"] for e in query] == [2, 3]


def test_replay_without_an_id_is_capped(ui, monkeypatch):
    monkeypatch.setattr(sse, "REPLAY_LIMIT", 5)
    job_id = ui.pipe.new_job()
    for i in range(20):
        ui.pipe.db.add_event(job_id, "progress", {"n": i})
    events = ui.stream(job_id, lambda e, _: e["data"].get("n") == 19)
    assert [e["data"]["n"] for e in events] == [15, 16, 17, 18, 19]


def test_the_stream_closes_after_a_terminal_state(ui):
    """A job that will never emit again must not leave the browser holding an open stream."""
    job_id = ui.pipe.new_job()
    ui.pipe.db.transition(job_id, JobState.FAILED, {"stage": "CHECK"})
    t0 = time.monotonic()
    events = ui.stream(job_id, lambda e, _: False, timeout_s=20)  # ends on its own
    assert time.monotonic() - t0 < 10
    assert events[-1]["event"] == "state" and events[-1]["data"]["to"] == "FAILED"


def test_a_terminal_state_reached_while_streaming_closes_the_stream(ui):
    job_id = ui.pipe.new_job()

    def later() -> None:
        time.sleep(0.3)
        ui.pipe.db.transition(job_id, JobState.REJECTED, {"by": "critic"})
        ui.pipe.db.close()

    thread = threading.Thread(target=later)
    thread.start()
    try:
        events = ui.stream(job_id, lambda e, _: False, timeout_s=20)
    finally:
        thread.join(10)
    assert [e["data"]["to"] for e in events if e["event"] == "state"] == ["CREATED", "REJECTED"]


def test_a_quiet_stream_sends_keep_alive_comments(ui):
    """Without them a proxy or a browser would drop an idle stream (the job is simply waiting)."""
    job_id = ui.pipe.new_job()
    lines = ui.raw_stream(job_id, lambda line: line.startswith(":"), timeout_s=15)
    assert any(line.startswith(": keep-alive") for line in lines), lines


@pytest.mark.slow
def test_a_running_job_streams_its_whole_stage_sequence(ui, fast_heavy):
    """The event stream is the only progress channel the UI has (§21.3)."""
    job_id = ui.create()
    events = ui.stream(
        job_id, lambda e, _: e["event"] == "state" and e["data"]["to"] == "AWAITING_APPROVAL"
    )
    by_kind: dict[str, list[dict]] = {}
    for e in events:
        by_kind.setdefault(e["event"], []).append(e["data"])
    assert [e["to"] for e in by_kind["state"]] == [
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
    assert {d["role"] for d in by_kind["llm"]} == {
        "spec_writer",
        "scene_author",
        "critic",
        "metadata_writer",
    }
    assert {d["status"] for d in by_kind["llm"]} == {"started", "ok"}
    assert all(
        {"stage", "current", "total", "label", "eta_s"} <= set(d) for d in by_kind["progress"]
    )
    assert "preview/preview.mp4" in [d["path"] for d in by_kind["artifact"]]
    assert "error" not in by_kind
