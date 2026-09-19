"""Run context shared by every pipeline stage: config, paths, DB, the job's cancel token and the
event emitter (ARCHITECTURE §11, §21.3/§21.4). The UI's SSE stream and `lw status` both read the
events this writes to SQLite, so stages never talk to the UI directly.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loopwright.config import Config, load_config
from loopwright.errors import JobCancelled
from loopwright.paths import Paths, get_paths
from loopwright.pipeline.db import Database, JobRow


@dataclass
class RunContext:
    job_id: str
    db: Database
    cfg: Config = field(default_factory=load_config)
    paths: Paths = field(default_factory=get_paths)
    cancel: threading.Event = field(default_factory=threading.Event)

    @property
    def job_dir(self) -> Path:
        return self.paths.job_dir(self.job_id)

    def job(self) -> JobRow:
        j = self.db.get_job(self.job_id)
        if j is None:
            raise KeyError(self.job_id)
        return j

    # -- cancellation --------------------------------------------------------------------
    def check_cancel(self) -> None:
        """Raise ``JobCancelled`` if Stop was requested; call between steps and in long loops."""
        if self.cancel.is_set():
            raise JobCancelled(f"job {self.job_id} cancelled")

    # -- events ---------------------------------------------------------------------------
    def emit(self, kind: str, **detail: Any) -> int:
        """Persist an event (kinds: progress, artifact, render_progress, llm, error, quota)."""
        return self.db.add_event(self.job_id, kind, detail)

    def progress(
        self, stage: str, current: int, total: int, label: str = "", eta_s: float | None = None
    ) -> None:
        self.emit("progress", stage=stage, current=current, total=total, label=label, eta_s=eta_s)

    def artifact(self, rel_path: str) -> None:
        self.emit("artifact", path=rel_path)

    def error(self, stage: str, message: str) -> None:
        self.emit("error", stage=stage, message=message)
