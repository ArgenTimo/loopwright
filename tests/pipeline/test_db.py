from __future__ import annotations

import threading

from loopwright.pipeline.db import Database
from loopwright.pipeline.jobs import create_job
from loopwright.pipeline.states import JobState, next_state


def test_create_job_writes_workspace_and_row(db: Database, lw_root) -> None:
    job = create_job(
        db, "night shift in an orbital observatory, for focus", purpose="focus", hours=8
    )
    assert job.state == JobState.CREATED
    assert job.purpose == "focus"
    assert job.flags == {"requested_hours": 8}
    jd = lw_root / "jobs" / job.id
    assert (jd / "input.json").is_file()
    for sub in ("scene", "preview", "reports", "render", "publish", "llm"):
        assert (jd / sub).is_dir()
    assert db.get_job(job.id) is not None
    assert db.find_job(job.id[:12]) is not None
    events = db.events(job.id)
    assert len(events) == 1 and events[0].to_state == "CREATED"


def test_transition_records_event_and_updates_state(db: Database) -> None:
    job = create_job(db, "rainy window at night")
    j2 = db.transition(job.id, JobState.SPEC, {"note": "start"})
    assert j2.state == JobState.SPEC
    ev = db.events(job.id)
    assert [e.to_state for e in ev] == ["CREATED", "SPEC"]
    assert ev[-1].from_state == "CREATED" and ev[-1].detail == {"note": "start"}


def test_flags_merge_and_remove(db: Database) -> None:
    job = create_job(db, "x")
    assert db.set_flags(job.id, a=1, b="two") == {"a": 1, "b": "two"}
    assert db.set_flags(job.id, a=None) == {"b": "two"}


def test_events_after_seq_and_kind_filter(db: Database) -> None:
    job = create_job(db, "x")
    s1 = db.add_event(job.id, "progress", {"current": 1})
    db.add_event(job.id, "artifact", {"path": "preview/contact.png"})
    assert [e.kind for e in db.events(job.id, after_seq=s1)] == ["artifact"]
    assert [e.kind for e in db.events(job.id, kinds={"progress"})] == ["progress"]


def test_quota_counter(db: Database) -> None:
    assert db.quota_used("2026-09-16") == 0
    assert db.quota_add("2026-09-16", 1600) == 1600
    assert db.quota_add("2026-09-16", 50) == 1650


def test_threads_get_their_own_connections(db: Database) -> None:
    job = create_job(db, "threads")
    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            for _ in range(20):
                db.add_event(job.id, "progress", {"i": i})
        except BaseException as e:
            errors.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    assert len(db.events(job.id, kinds={"progress"})) == 80


def test_next_state_walks_main_line() -> None:
    assert next_state(JobState.CREATED) == JobState.SPEC
    assert next_state(JobState.METADATA) == JobState.AWAITING_APPROVAL
    assert next_state(JobState.SCHEDULED) is None
    assert next_state(JobState.CANCELLED) is None
