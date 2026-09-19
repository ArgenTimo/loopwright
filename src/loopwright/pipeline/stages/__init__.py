"""Pipeline stages. A stage's name equals the job state while it runs (ARCHITECTURE §11.1).

``STAGES[state](ctx) -> Outcome``; ``CLEANUPS[state](ctx)`` removes partial outputs after a cancel.
RENDERING / UPLOADING belong to M6 and are resolved lazily by the runner.
"""

from __future__ import annotations

from collections.abc import Callable

from loopwright.pipeline.context import RunContext
from loopwright.pipeline.stages import audio, author, check, critique, dedup, metadata, spec
from loopwright.pipeline.stages.common import Outcome, StageError
from loopwright.pipeline.states import JobState

StageFn = Callable[[RunContext], Outcome]


def _created(ctx: RunContext) -> Outcome:
    return Outcome(JobState.SPEC)


STAGES: dict[JobState, StageFn] = {
    JobState.CREATED: _created,
    JobState.SPEC: spec.run,
    JobState.DEDUP: dedup.run,
    JobState.AUTHOR: author.run,
    JobState.CHECK: check.run,
    JobState.CRITIQUE: critique.run,
    JobState.AUDIO: audio.run_audio,
    JobState.AUDIO_QC: audio.run_audio_qc,
    JobState.METADATA: metadata.run,
}

CLEANUPS: dict[JobState, Callable[[RunContext], None]] = {
    JobState.AUTHOR: author.cleanup,
    JobState.CHECK: check.cleanup,
    JobState.AUDIO_QC: audio.cleanup_audio_qc,
}

__all__ = ["CLEANUPS", "STAGES", "Outcome", "StageError", "StageFn"]
