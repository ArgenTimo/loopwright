"""Pipeline stages. A stage's name equals the job state while it runs (ARCHITECTURE §11.1).

``STAGES[state](ctx) -> Outcome``; ``CLEANUPS[state](ctx)`` removes partial outputs after a cancel.

``PACKAGED`` has no entry on purpose: it is a *waiting* state (``states.WORKING`` excludes it), so
the runner would never dispatch it. Its work — thumbnail, metadata lint, upload payload — runs at
the end of the RENDERING stage (``render.run`` calls ``package.run``); the human then triggers
``lw upload``, which moves PACKAGED → UPLOADING.
"""

from __future__ import annotations

from collections.abc import Callable

from loopwright.pipeline.context import RunContext
from loopwright.pipeline.stages import (
    audio,
    author,
    check,
    critique,
    dedup,
    metadata,
    package,
    render,
    spec,
    upload,
)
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
    JobState.RENDERING: render.run,
    JobState.UPLOADING: upload.run,
}

CLEANUPS: dict[JobState, Callable[[RunContext], None]] = {
    JobState.AUTHOR: author.cleanup,
    JobState.CHECK: check.cleanup,
    JobState.AUDIO_QC: audio.cleanup_audio_qc,
    JobState.RENDERING: render.cleanup,
    JobState.UPLOADING: upload.cleanup,
}

__all__ = [
    "CLEANUPS",
    "STAGES",
    "Outcome",
    "StageError",
    "StageFn",
    "package",
    "render",
    "upload",
]
