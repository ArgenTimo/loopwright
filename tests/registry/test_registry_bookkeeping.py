"""Registry bookkeeping is driven by the pipeline and the human gate, not only by the registry."""

from __future__ import annotations

from loopwright.pipeline.db import Database
from loopwright.pipeline.jobs import create_job
from loopwright.pipeline.review import reject_job
from loopwright.pipeline.states import JobState
from loopwright.registry import open_registry

DEDUP = (
    "purpose=focus; viewpoint=orbital station viewport; setting=low planetary orbit; "
    "primary_motion=slow planet rotation; weather=none; time=station night; "
    "soundscape=life support hum"
)


def test_human_reject_marks_the_registry_entry_rejected(db: Database, lw_root) -> None:
    from loopwright.config import load_config

    job = create_job(db, "orbital observatory", purpose="focus")
    reg = open_registry(db, load_config())
    reg.add("orbital-observatory", DEDUP, job_id=job.id, status="candidate")
    db.transition(job.id, JobState.AWAITING_APPROVAL)

    reject_job(db, job.id, "not calm enough")

    row = db.registry_get("orbital-observatory")
    assert row is not None and row.status == "rejected"
    # a rejected concept no longer blocks a new job with the same idea
    assert [n.slug for n in reg.similar(DEDUP)] == []
