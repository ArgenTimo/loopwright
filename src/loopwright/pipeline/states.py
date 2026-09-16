"""Job state machine (ARCHITECTURE §11.1)."""

from __future__ import annotations

from enum import StrEnum


class JobState(StrEnum):
    CREATED = "CREATED"
    SPEC = "SPEC"
    DEDUP = "DEDUP"
    AUTHOR = "AUTHOR"
    CHECK = "CHECK"
    CRITIQUE = "CRITIQUE"
    AUDIO = "AUDIO"
    AUDIO_QC = "AUDIO_QC"
    METADATA = "METADATA"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    RENDERING = "RENDERING"
    PACKAGED = "PACKAGED"
    UPLOADING = "UPLOADING"
    SCHEDULED = "SCHEDULED"
    # side / terminal
    WAITING_QUOTA = "WAITING_QUOTA"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


#: Main line in execution order. A stage's *name* equals the state the job is in while it runs.
MAIN_LINE: tuple[JobState, ...] = (
    JobState.CREATED,
    JobState.SPEC,
    JobState.DEDUP,
    JobState.AUTHOR,
    JobState.CHECK,
    JobState.CRITIQUE,
    JobState.AUDIO,
    JobState.AUDIO_QC,
    JobState.METADATA,
    JobState.AWAITING_APPROVAL,
    JobState.RENDERING,
    JobState.PACKAGED,
    JobState.UPLOADING,
    JobState.SCHEDULED,
)

TERMINAL: frozenset[JobState] = frozenset({JobState.SCHEDULED, JobState.REJECTED, JobState.FAILED})
#: States in which the worker does nothing until a human (or the scheduler) acts.
WAITING: frozenset[JobState] = frozenset(
    {JobState.AWAITING_APPROVAL, JobState.PACKAGED, JobState.WAITING_QUOTA, JobState.CANCELLED}
)
#: States from which `resume` is meaningful.
RESUMABLE: frozenset[JobState] = frozenset(
    {JobState.CANCELLED, JobState.FAILED, JobState.WAITING_QUOTA}
)
#: Working states = a stage is executing (or about to). Stop is allowed here.
WORKING: frozenset[JobState] = (
    frozenset(MAIN_LINE)
    - TERMINAL
    - {
        JobState.AWAITING_APPROVAL,
        JobState.PACKAGED,
    }
)

STAGE_ORDER: dict[JobState, int] = {s: i for i, s in enumerate(MAIN_LINE)}


def is_terminal(state: JobState) -> bool:
    return state in TERMINAL


def next_state(state: JobState) -> JobState | None:
    """Next main-line state, or None for the last / side states."""
    idx = STAGE_ORDER.get(state)
    if idx is None or idx + 1 >= len(MAIN_LINE):
        return None
    return MAIN_LINE[idx + 1]
