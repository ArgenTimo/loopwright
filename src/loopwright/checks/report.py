"""Report I/O helpers shared by the visual and audio checks (ARCHITECTURE §11.2, §12, I8)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from loopwright.paths import get_paths
from loopwright.pipeline.jobs import write_json_atomic
from loopwright.schema.reports import CheckReport, ReportKind

REPORT_FILES: dict[str, str] = {"visual": "check.json", "audio": "audio_qc.json"}


def current_git_sha(root: Path | None = None) -> str | None:
    """HEAD commit of the repository at ``root`` (default: Loopwright root); None if unavailable."""
    cwd = root if root is not None else get_paths().root
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else None


def report_path(job_dir: Path, kind: ReportKind) -> Path:
    return Path(job_dir) / "reports" / REPORT_FILES[kind]


def write_report(job_dir: Path, report: CheckReport) -> Path:
    """Atomically write ``reports/<kind>.json`` and return its path."""
    path = report_path(job_dir, report.kind)
    write_json_atomic(path, report.model_dump(mode="json"))
    return path


def load_report(path: Path) -> CheckReport:
    return CheckReport.model_validate_json(Path(path).read_text())


def job_id_of(job_dir: Path) -> str:
    return Path(job_dir).resolve().name
