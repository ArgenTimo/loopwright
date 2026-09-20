"""Sandbox path verification around runtime LLM calls (ARCHITECTURE §10.3 step 1, check V14).

``scene_author`` / ``scene_reviser`` may write only under ``jobs/<id>/`` and ``assets/audio/``.
``snapshot()`` is taken before the call and ``verify()`` after it; every other path that appeared
or changed is a violation and is restored:

* git checkouts: ``git status --porcelain=v1 -uall -z`` before/after. Paths that were already
  dirty before the call are additionally content-hashed (and small ones kept in memory) so a
  further modification is detected and rolled back to the *pre-call* content, not to HEAD.
* non-git roots (tests, exported trees): sha1 of every file under the root except
  ``jobs/<id>/``, ``assets/audio/``, ``data/``, ``.git/``, ``.venv/`` and caches.

Before anything is reverted the offending content is copied to
``jobs/<id>/reports/sandbox_quarantine/`` so that a concurrent human edit is never lost.
Ignored paths (``data/``, ``.venv/`` …) are invisible to git mode by design.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loopwright.errors import LoopwrightError
from loopwright.pipeline.db import utcnow
from loopwright.pipeline.jobs import read_json, write_json_atomic

SANDBOX_VIOLATION = "SANDBOX_VIOLATION"
KEEP_BYTES_MAX = 2_000_000
_EXCLUDE_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "data",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
        "node_modules",
    }
)


class SandboxViolation(LoopwrightError):
    """The runtime model changed files outside its job directory."""

    def __init__(self, paths: list[str]) -> None:
        shown = ", ".join(paths[:12]) + (f" (+{len(paths) - 12} more)" if len(paths) > 12 else "")
        super().__init__(f"{SANDBOX_VIOLATION}: changed outside the job directory: {shown}")
        self.paths = paths


@dataclass
class Snapshot:
    root: Path
    job_id: str
    mode: str  # "git" | "hash"
    #: git mode: rel path -> porcelain XY status; hash mode: unused
    status: dict[str, str] = field(default_factory=dict)
    #: rel path -> sha1 (git mode: dirty paths only; hash mode: every file)
    hashes: dict[str, str | None] = field(default_factory=dict)
    #: pre-call bytes of dirty files (git mode) so they can be restored exactly
    kept: dict[str, bytes] = field(default_factory=dict)


@dataclass
class SandboxResult:
    clean: bool
    mode: str
    violations: list[str] = field(default_factory=list)
    restored: list[str] = field(default_factory=list)
    unrestorable: list[str] = field(default_factory=list)
    #: changes inside ANOTHER job's workspace — reported, never fatal (D-036)
    foreign: list[str] = field(default_factory=list)
    checked_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean": self.clean,
            "mode": self.mode,
            "violations": self.violations,
            "restored": self.restored,
            "unrestorable": self.unrestorable,
            "foreign": self.foreign,
            "checked_at": self.checked_at,
        }


# ------------------------------------------------------------------------------------ helpers
def _sha1(path: Path) -> str | None:
    try:
        if path.is_symlink():
            return "link:" + str(path.readlink())
        h = hashlib.sha1(usedforsecurity=False)
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _allowed(rel: str, job_id: str) -> bool:
    """Paths this job's LLM call may legitimately create or change (I7)."""
    rel = rel.replace(os.sep, "/")
    return rel.startswith((f"jobs/{job_id}/", "assets/audio/")) or rel in (
        f"jobs/{job_id}",
        "assets/audio",
    )


def _foreign_job(rel: str, job_id: str) -> bool:
    """A path inside ANOTHER job's workspace (D-036).

    The pipeline runs jobs concurrently: the UI worker can create a job (writing
    ``jobs/<other>/input.json``) while this job's ``claude`` call is in flight, and a human can do
    the same from a second terminal. Those changes are not this model's doing, and failing the
    running job for them would make routine use impossible. They are reported as ``foreign`` and
    surfaced as a V14 warning instead of a violation; the engine, tests, docs, prompts and examples
    stay hard violations, which is what I7 exists to protect.
    """
    rel = rel.replace(os.sep, "/")
    return rel.startswith("jobs/") and not _allowed(rel, job_id)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=False, timeout=120, env=env
    )


def is_git_root(root: Path) -> bool:
    """True when ``root`` itself is the top of a git work tree (not merely inside one)."""
    if not (root / ".git").exists():
        return False
    try:
        out = _git(root, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.SubprocessError):
        return False
    if out.returncode != 0:
        return False
    return Path(out.stdout.decode().strip()).resolve() == root.resolve()


def _git_status(root: Path) -> dict[str, str]:
    out = _git(root, "status", "--porcelain=v1", "-uall", "-z")
    if out.returncode != 0:
        raise LoopwrightError(f"git status failed: {out.stderr.decode(errors='replace')[:300]}")
    entries = out.stdout.decode(errors="surrogateescape").split("\0")
    status: dict[str, str] = {}
    i = 0
    while i < len(entries):
        e = entries[i]
        i += 1
        if len(e) < 4:
            continue
        xy, path = e[:2], e[3:]
        status[path] = xy
        if xy[0] in "RC":  # rename/copy: the next entry is the source path
            if i < len(entries) and entries[i]:
                status.setdefault(entries[i], "D ")
            i += 1
    return status


def _hash_tree(root: Path, job_id: str) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir + "/"
        keep: list[str] = []
        for d in dirnames:
            rel = rel_dir + d
            if (d in _EXCLUDE_DIRS and (rel_dir == "" or d != "data")) or _allowed(
                rel + "/", job_id
            ):
                continue
            if (Path(dirpath) / d).is_symlink():
                continue
            keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            out[rel_dir + name] = _sha1(Path(dirpath) / name)
    return out


# ------------------------------------------------------------------------------------- public
def snapshot(root: Path, job_id: str) -> Snapshot:
    """Record the state of everything outside the job's sandbox before an LLM call."""
    root = Path(root).resolve()
    if is_git_root(root):
        status = {p: s for p, s in _git_status(root).items() if not _allowed(p, job_id)}
        snap = Snapshot(root, job_id, "git", status=status)
        for rel in status:
            f = root / rel
            snap.hashes[rel] = _sha1(f) if f.is_file() or f.is_symlink() else None
            try:
                if f.is_file() and not f.is_symlink() and f.stat().st_size <= KEEP_BYTES_MAX:
                    snap.kept[rel] = f.read_bytes()
            except OSError:
                pass
        return snap
    return Snapshot(root, job_id, "hash", hashes=_hash_tree(root, job_id))


def _quarantine(root: Path, job_id: str, rel: str) -> None:
    src = root / rel
    if not src.is_file() or src.is_symlink():
        return
    dst = root / "jobs" / job_id / "reports" / "sandbox_quarantine" / rel
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    except OSError:
        pass


def _remove(root: Path, rel: str) -> bool:
    f = root / rel
    try:
        f.unlink(missing_ok=True)
    except OSError:
        return False
    parent = f.parent
    while parent != root and parent.is_dir():  # drop directories the model created
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent
    return True


def verify(snap: Snapshot, *, restore: bool = True) -> SandboxResult:
    """Compare against ``snap``; restore offending paths; never raises for violations."""
    root, job_id = snap.root, snap.job_id
    res = SandboxResult(clean=True, mode=snap.mode, checked_at=utcnow())
    if snap.mode == "git":
        after = {p: s for p, s in _git_status(root).items() if not _allowed(p, job_id)}
        for rel in sorted(set(after) | set(snap.status)):
            f = root / rel
            if _foreign_job(rel, job_id):  # another job's workspace (D-036)
                if after.get(rel) != snap.status.get(rel) or _sha1(f) != snap.hashes.get(rel):
                    res.foreign.append(rel)
                continue
            if rel in snap.status:
                now = _sha1(f) if f.is_file() or f.is_symlink() else None
                if now == snap.hashes.get(rel):
                    continue
                res.violations.append(rel)
                if not restore:
                    continue
                _quarantine(root, job_id, rel)
                if rel in snap.kept:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(snap.kept[rel])
                    res.restored.append(rel)
                elif snap.hashes.get(rel) is None and snap.status[rel].strip() == "D":
                    ok = _remove(root, rel)  # was deleted before the call, exists again
                    (res.restored if ok else res.unrestorable).append(rel)
                else:
                    res.unrestorable.append(rel)
                continue
            res.violations.append(rel)
            if not restore:
                continue
            _quarantine(root, job_id, rel)
            if after[rel] == "??":
                ok = _remove(root, rel)
            else:
                _git(root, "reset", "-q", "--", rel)
                co = _git(root, "checkout", "--", rel)
                ok = co.returncode == 0
                if not ok and after[rel][0] == "A":  # newly added to the index by the model
                    ok = _remove(root, rel)
            (res.restored if ok else res.unrestorable).append(rel)
    else:
        after_h = _hash_tree(root, job_id)
        for rel in sorted(set(after_h) | set(snap.hashes)):
            if after_h.get(rel) == snap.hashes.get(rel) and (rel in after_h) == (
                rel in snap.hashes
            ):
                continue
            if _foreign_job(rel, job_id):  # another job's workspace (D-036)
                res.foreign.append(rel)
                continue
            res.violations.append(rel)
            if not restore:
                continue
            if rel not in snap.hashes:
                _quarantine(root, job_id, rel)
                ok = _remove(root, rel)
                (res.restored if ok else res.unrestorable).append(rel)
            else:
                _quarantine(root, job_id, rel)
                res.unrestorable.append(rel)  # no pristine copy without git
    res.clean = not res.violations
    return res


def sandbox_report_path(job_dir: Path) -> Path:
    return Path(job_dir) / "reports" / "sandbox.json"


def record(job_dir: Path, result: SandboxResult, role: str) -> None:
    """Append the verification to ``reports/sandbox.json`` (``last`` + ``history``)."""
    path = sandbox_report_path(job_dir)
    history: list[dict[str, Any]] = []
    if path.is_file():
        try:
            history = list(read_json(path).get("history", []))
        except (OSError, ValueError, AttributeError):
            history = []
    entry = {"role": role, **result.to_dict()}
    history.append(entry)
    write_json_atomic(path, {"last": entry, "history": history[-50:]})


def last_result(job_dir: Path) -> dict[str, Any] | None:
    path = sandbox_report_path(job_dir)
    if not path.is_file():
        return None
    try:
        last = read_json(path).get("last")
    except (OSError, ValueError, AttributeError):
        return None
    return last if isinstance(last, dict) else None


__all__ = [
    "SANDBOX_VIOLATION",
    "SandboxResult",
    "SandboxViolation",
    "Snapshot",
    "is_git_root",
    "last_result",
    "record",
    "snapshot",
    "verify",
]
