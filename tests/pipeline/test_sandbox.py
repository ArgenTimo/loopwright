"""Sandbox path verification (§10.3): both the git and the hashing back-end, on real trees."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from loopwright.pipeline import sandbox

JOB = "20260919-test-job-abcd"


def _tree(root: Path) -> Path:
    (root / "src" / "loopwright").mkdir(parents=True)
    (root / "src" / "loopwright" / "engine.py").write_text("ENGINE = 1\n")
    (root / "docs").mkdir()
    (root / "docs" / "GUIDE.md").write_text("# guide\n")
    (root / "jobs" / JOB / "scene").mkdir(parents=True)
    (root / "jobs" / "other-job").mkdir()
    (root / "jobs" / "other-job" / "spec.json").write_text("{}\n")
    (root / "assets" / "audio").mkdir(parents=True)
    (root / "data").mkdir()
    return root


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def hash_tree(tmp_path: Path) -> Path:
    return _tree(tmp_path / "root")


@pytest.fixture
def git_tree(hash_tree: Path) -> Path:
    (hash_tree / ".gitignore").write_text("data/\n")
    _git(hash_tree, "init", "-q")
    _git(hash_tree, "add", "-A")
    _git(hash_tree, "commit", "-q", "-m", "init")
    return hash_tree


@pytest.fixture(params=["hash", "git"])
def tree(request: pytest.FixtureRequest) -> Path:
    return request.getfixturevalue(f"{request.param}_tree")


def _mode(root: Path) -> str:
    return "git" if (root / ".git").exists() else "hash"


def test_writes_inside_the_job_and_asset_library_are_clean(tree: Path):
    snap = sandbox.snapshot(tree, JOB)
    assert snap.mode == _mode(tree)
    (tree / "jobs" / JOB / "scene" / "scene.py").write_text("def build(sc): ...\n")
    (tree / "jobs" / JOB / "spec.json").write_text("{}\n")
    (tree / "assets" / "audio" / "rain_01.flac").write_bytes(b"fLaC")
    (tree / "assets" / "audio" / "manifest.jsonl").write_text("{}\n")
    (tree / "data" / "loopwright.db").write_bytes(b"sqlite")  # runtime state, never checked
    res = sandbox.verify(snap)
    assert res.clean and res.violations == []
    assert (tree / "assets" / "audio" / "rain_01.flac").is_file()


def test_new_file_outside_is_a_violation_and_is_removed(tree: Path):
    snap = sandbox.snapshot(tree, JOB)
    evil = tree / "src" / "loopwright" / "plugins" / "evil.py"
    evil.parent.mkdir()
    evil.write_text("import os\n")
    res = sandbox.verify(snap)
    assert not res.clean
    assert res.violations == ["src/loopwright/plugins/evil.py"] == res.restored
    assert not evil.exists() and not evil.parent.exists()  # the directory it created goes too
    quarantined = tree / "jobs" / JOB / "reports" / "sandbox_quarantine" / res.violations[0]
    assert quarantined.read_text() == "import os\n"
    assert sandbox.verify(sandbox.snapshot(tree, JOB)).clean


def test_another_jobs_workspace_is_reported_but_never_fatal(tree: Path):
    """Expectation changed in D-036 (was: a sibling workspace is a violation).

    Jobs run concurrently: the UI worker writes ``jobs/<other>/input.json`` the moment a second
    job is created, and a human can do the same from another terminal while this job's `claude`
    call is in flight. Treating that as this model's violation failed the running job on ordinary
    use. Sibling workspaces are now reported as ``foreign`` (a V14 warning) and left alone; the
    engine, tests, docs, prompts and examples remain hard violations, which is what I7 protects.
    """
    snap = sandbox.snapshot(tree, JOB)
    sibling = tree / "jobs" / "other-job" / "scene.py"
    sibling.write_text("x = 1\n")
    res = sandbox.verify(snap)
    assert res.clean and res.violations == []
    assert res.foreign == ["jobs/other-job/scene.py"]
    assert sibling.read_text() == "x = 1\n"  # another job's work is never touched


def test_the_engine_is_still_protected_while_a_sibling_job_changes(tree: Path):
    """A foreign change must not mask a real violation happening in the same call."""
    snap = sandbox.snapshot(tree, JOB)
    (tree / "jobs" / "other-job" / "input.json").write_text("{}\n")
    evil = tree / "src" / "loopwright" / "evil.py"
    evil.write_text("import os\n")
    res = sandbox.verify(snap)
    assert res.violations == ["src/loopwright/evil.py"] and not res.clean
    assert res.foreign == ["jobs/other-job/input.json"]
    assert not evil.exists()


def test_report_only_mode_does_not_touch_files(tree: Path):
    snap = sandbox.snapshot(tree, JOB)
    f = tree / "docs" / "NEW.md"
    f.write_text("x\n")
    res = sandbox.verify(snap, restore=False)
    assert res.violations == ["docs/NEW.md"] and res.restored == []
    assert f.is_file()


def test_modified_and_deleted_tracked_files_are_restored_from_git(git_tree: Path):
    tree = git_tree
    snap = sandbox.snapshot(tree, JOB)
    engine = tree / "src" / "loopwright" / "engine.py"
    engine.write_text("ENGINE = 'patched by the model'\n")
    (tree / "docs" / "GUIDE.md").unlink()
    res = sandbox.verify(snap)
    assert sorted(res.violations) == ["docs/GUIDE.md", "src/loopwright/engine.py"]
    assert sorted(res.restored) == sorted(res.violations) and res.unrestorable == []
    assert engine.read_text() == "ENGINE = 1\n"
    assert (tree / "docs" / "GUIDE.md").read_text() == "# guide\n"
    q = tree / "jobs" / JOB / "reports" / "sandbox_quarantine" / "src" / "loopwright" / "engine.py"
    assert "patched by the model" in q.read_text()


def test_modified_file_without_git_is_reported_but_cannot_be_restored(hash_tree: Path):
    tree = hash_tree
    snap = sandbox.snapshot(tree, JOB)
    (tree / "src" / "loopwright" / "engine.py").write_text("ENGINE = 2\n")
    res = sandbox.verify(snap)
    assert res.violations == ["src/loopwright/engine.py"] == res.unrestorable
    assert not res.clean


def test_developers_uncommitted_work_is_not_a_violation_and_survives(git_tree: Path):
    """Files that were already dirty before the call are left alone — unless the model touches
    them, in which case they go back to the developer's version, not to HEAD."""
    tree = git_tree
    engine = tree / "src" / "loopwright" / "engine.py"
    engine.write_text("ENGINE = 'work in progress'\n")
    wip = tree / "src" / "loopwright" / "wip.py"
    wip.write_text("WIP = True\n")

    snap = sandbox.snapshot(tree, JOB)
    assert sandbox.verify(snap).clean  # nothing happened during the call

    snap = sandbox.snapshot(tree, JOB)
    engine.write_text("ENGINE = 'model was here'\n")
    wip.unlink()
    res = sandbox.verify(snap)
    assert sorted(res.violations) == ["src/loopwright/engine.py", "src/loopwright/wip.py"]
    assert engine.read_text() == "ENGINE = 'work in progress'\n"
    assert wip.read_text() == "WIP = True\n"


def test_git_back_end_is_used_only_at_the_repository_top(tmp_path: Path):
    outer = tmp_path / "outer"
    outer.mkdir()
    _git(outer, "init", "-q")
    inner = _tree(outer / "nested-root")
    assert sandbox.is_git_root(outer) and not sandbox.is_git_root(inner)
    assert sandbox.snapshot(inner, JOB).mode == "hash"


def test_record_keeps_last_and_history(tree: Path):
    job_dir = tree / "jobs" / JOB
    assert sandbox.last_result(job_dir) is None
    sandbox.record(job_dir, sandbox.verify(sandbox.snapshot(tree, JOB)), "scene_author")
    snap = sandbox.snapshot(tree, JOB)
    (tree / "docs" / "X.md").write_text("x\n")
    sandbox.record(job_dir, sandbox.verify(snap), "scene_reviser")
    last = sandbox.last_result(job_dir)
    assert last is not None and last["role"] == "scene_reviser" and last["clean"] is False
    import json

    doc = json.loads(sandbox.sandbox_report_path(job_dir).read_text())
    assert [h["clean"] for h in doc["history"]] == [True, False]


def test_violation_error_names_the_paths():
    err = sandbox.SandboxViolation([f"src/f{i}.py" for i in range(20)])
    assert str(err).startswith("SANDBOX_VIOLATION") and "src/f0.py" in str(err)
    assert "(+8 more)" in str(err)
