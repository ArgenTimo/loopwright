"""ROLES table and build_call (ARCHITECTURE §10.2)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import get_args

import jinja2
import pytest

from loopwright.config import Config
from loopwright.llm import bridge
from loopwright.llm.contracts import (
    AuthorReport,
    Critique,
    DedupVerdict,
    IdeaList,
    PublishPlan,
    SceneSpec,
)
from loopwright.llm.roles import (
    ROLES,
    SHORT_TIMEOUT_S,
    Role,
    build_call,
    preview_files,
    render_prompt,
)
from loopwright.paths import get_paths

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = REPO_ROOT / "examples" / "orbital_observatory"

# §10.2, one row per role: (max_turns, output model, cwd). Tools are asserted separately.
TABLE: dict[str, tuple[int, type, str]] = {
    "ideator": (3, IdeaList, "root"),
    "spec_writer": (30, SceneSpec, "job"),  # raised after a live run ran out (D-041)
    "dedup_judge": (1, DedupVerdict, "job"),
    "scene_author": (60, AuthorReport, "job"),
    "scene_reviser": (40, AuthorReport, "job"),
    # raised from §10.2's 6 and 4 after a live run exhausted the critic's turns mid-inspection
    # (D-037): every image the role opens costs a turn, and the critic opens up to eleven
    "critic": (20, Critique, "job"),
    "metadata_writer": (10, PublishPlan, "job"),
}
# The only pattern forms the installed CLI matches the way we need: `Bash(<prefix>:*)` (prefix on a
# word boundary) or a wildcard `Bash(... *)`/`Bash(.../*)` with the star at the very end.
TOOL_RE = re.compile(r"^(Read|Write|Edit|Glob|Grep|Bash\([^()*:]+(:\*|\*)\))$")


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    jd = tmp_path / "jobs" / "20260919-rainy-train-ab12"
    (jd / "preview").mkdir(parents=True)
    shutil.copy(GOLDEN / "spec.json", jd / "spec.json")
    for name in ("contact.png", "motion.png", "seam.png", "key_0.png", "key_1.png"):
        shutil.copy(GOLDEN / "preview" / name, jd / "preview" / name)
    return jd


def test_roles_cover_the_bridge_role_type_exactly() -> None:
    assert set(ROLES) == set(get_args(bridge.Role)) == set(get_args(Role)) == set(TABLE)


@pytest.mark.parametrize("role", sorted(TABLE))
def test_role_table_matches_architecture(role: str) -> None:
    rd = ROLES[role]  # type: ignore[index]
    turns, model, cwd = TABLE[role]
    assert (rd.name, rd.max_turns, rd.output_model, rd.cwd) == (role, turns, model, cwd)
    assert (REPO_ROOT / "prompts" / rd.template).is_file()
    assert all(TOOL_RE.match(t) for t in rd.tools), rd.tools
    assert len(set(rd.tools)) == len(rd.tools)


def test_tools_per_role() -> None:
    assert ROLES["dedup_judge"].tools == []
    for role in ("critic", "metadata_writer", "ideator"):
        assert ROLES[role].tools == ["Read"]  # type: ignore[index]
    author = ROLES["scene_author"].tools
    assert ROLES["scene_reviser"].tools == author
    assert {"Read", "Write", "Edit", "Glob", "Grep"} <= set(author)
    assert {t for t in author if t.startswith("Bash(")} == {
        "Bash(lw preview:*)",
        "Bash(lw check:*)",
        "Bash(lw effects list:*)",
        "Bash(lw assets search:*)",
        "Bash(lw assets fetch:*)",
        "Bash(python -m pytest jobs/*)",
    }
    spec = ROLES["spec_writer"].tools
    assert {t for t in spec if t.startswith("Bash(")} == {
        "Bash(lw effects list:*)",
        "Bash(lw assets search:*)",
        "Bash(lw spec validate:*)",
    }
    assert "Write" in spec  # it must be able to create spec.json
    assert "Glob" not in spec and "Grep" not in spec


def test_no_role_may_run_git_or_arbitrary_shell() -> None:
    for rd in ROLES.values():
        for tool in rd.tools:
            assert tool != "Bash"
            assert "git" not in tool
            if tool.startswith("Bash("):
                assert tool.startswith(("Bash(lw ", "Bash(python -m pytest jobs/"))


def test_build_call_job_role(job_dir: Path) -> None:
    cfg = Config()
    call = build_call("scene_author", job_dir=job_dir, cfg=cfg, paths=get_paths(REPO_ROOT))
    assert isinstance(call, bridge.LLMCall)
    assert call.role == "scene_author"
    assert call.cwd == job_dir
    assert call.job_id == job_dir.name
    assert call.allowed_tools == ROLES["scene_author"].tools
    assert call.allowed_tools is not ROLES["scene_author"].tools  # callers may mutate their copy
    assert call.max_turns == 60
    assert call.timeout_s == cfg.llm.timeout_s
    assert call.output_model is AuthorReport
    assert call.resume_session is None
    assert call.prompt.startswith("ROLE: scene_author\n")
    # purpose and hours come from the job's spec.json
    assert "Purpose: focus\n" in call.prompt
    assert "Requested hours: 8\n" in call.prompt


def test_build_call_resume_session_and_context_override(job_dir: Path) -> None:
    report = job_dir / "reports" / "critique_2.json"
    call = build_call(
        "scene_reviser",
        job_dir=job_dir,
        cfg=Config(),
        paths=get_paths(REPO_ROOT),
        resume_session="sess-123",
        report_files=[str(report)],
        human_note="The planet is too bright.",
        revision=2,
        purpose="sleep",
    )
    assert call.resume_session == "sess-123"
    assert call.max_turns == 40
    assert str(report) in call.prompt
    assert "The planet is too bright." in call.prompt
    assert 'Append a "Revision 2" section' in call.prompt
    assert "Purpose: sleep\n" in call.prompt  # explicit context wins over spec.json


def test_build_call_short_timeout_roles(job_dir: Path) -> None:
    cfg = Config()
    assert cfg.llm.timeout_s > SHORT_TIMEOUT_S
    paths = get_paths(REPO_ROOT)
    critic = build_call("critic", job_dir=job_dir, cfg=cfg, paths=paths, round=1)
    assert critic.timeout_s == SHORT_TIMEOUT_S
    small = Config.model_validate({"llm": {"timeout_s": 120}})
    assert build_call("critic", job_dir=job_dir, cfg=small, paths=paths).timeout_s == 120
    assert (
        build_call(
            "spec_writer", job_dir=job_dir, cfg=small, paths=paths, user_prompt="a quiet harbour"
        ).timeout_s
        == 120
    )


def test_build_call_critic_lists_existing_previews_in_order(job_dir: Path) -> None:
    call = build_call("critic", job_dir=job_dir, cfg=Config(), paths=get_paths(REPO_ROOT), round=3)
    files = preview_files(job_dir)
    assert [Path(f).name for f in files] == [
        "contact.png",
        "motion.png",
        "seam.png",
        "key_0.png",
        "key_1.png",
    ]
    positions = [call.prompt.index(f) for f in files]
    assert positions == sorted(positions)
    assert "C3-1" in call.prompt


def test_preview_files_sorts_keyframes_numerically(tmp_path: Path) -> None:
    prev = tmp_path / "preview"
    prev.mkdir()
    for k in (10, 2, 0):
        (prev / f"key_{k}.png").write_bytes(b"")
    assert [Path(f).name for f in preview_files(tmp_path)][3:] == [
        "key_0.png",
        "key_2.png",
        "key_10.png",
    ]


def test_build_call_metadata_uses_config(job_dir: Path) -> None:
    cfg = Config.model_validate(
        {
            "lint": {"banned_terms": ["starfleet", "tardis"]},
            "publish": {"production_note": "Made with code, note 7Q."},
        }
    )
    call = build_call("metadata_writer", job_dir=job_dir, cfg=cfg, paths=get_paths(REPO_ROOT))
    assert "Made with code, note 7Q." in call.prompt
    assert "starfleet, tardis" in call.prompt
    assert "Rendered hours: 8\n" in call.prompt  # spec.duration_hours unless the caller overrides
    assert str(job_dir / "preview" / "contact.png") in call.prompt
    over = build_call(
        "metadata_writer", job_dir=job_dir, cfg=cfg, paths=get_paths(REPO_ROOT), rendered_hours=1
    )
    assert "Rendered hours: 1\n" in over.prompt
    assert "is exactly 1." in over.prompt


def test_build_call_ideator_runs_in_root(tmp_path: Path) -> None:
    paths = get_paths(REPO_ROOT)
    call = build_call("ideator", job_dir=None, cfg=Config(), paths=paths, n=4, purpose_hint="sleep")
    assert call.cwd == paths.root
    assert call.job_id is None
    assert call.allowed_tools == ["Read"]
    assert "Propose exactly 4 ideas." in call.prompt


def test_build_call_job_role_requires_job_dir() -> None:
    with pytest.raises(ValueError, match="job_dir"):
        build_call("critic", job_dir=None, cfg=Config(), paths=get_paths(REPO_ROOT))


def test_missing_required_context_fails_loudly(job_dir: Path) -> None:
    with pytest.raises(jinja2.UndefinedError):
        render_prompt("spec_writer", job_dir=job_dir)  # no user_prompt
    with pytest.raises(jinja2.UndefinedError):
        render_prompt("dedup_judge", job_dir=job_dir)  # no candidate
    with pytest.raises(jinja2.UndefinedError):
        render_prompt("scene_author")  # no job_dir
    with pytest.raises(KeyError):
        render_prompt("narrator")  # type: ignore[arg-type]


def test_templates_come_from_the_active_root_with_checkout_fallback(
    lw_root: Path, job_dir: Path
) -> None:
    # tmp root without prompts/ → the checkout's templates are used
    text = render_prompt("dedup_judge", job_dir=job_dir, candidate="purpose=sleep; x")
    assert text.startswith("ROLE: dedup_judge\n")
    # a root with its own prompts/ wins
    (lw_root / "prompts").mkdir()
    (lw_root / "prompts" / "dedup_judge.md.j2").write_text(
        "ROLE: dedup_judge\nCUSTOM {{ candidate }}\n"
    )
    from loopwright.llm import roles

    roles._env.cache_clear()
    assert "CUSTOM purpose=sleep; x" in render_prompt(
        "dedup_judge", job_dir=job_dir, candidate="purpose=sleep; x"
    )


def test_template_with_wrong_first_line_is_rejected(lw_root: Path, job_dir: Path) -> None:
    (lw_root / "prompts").mkdir()
    (lw_root / "prompts" / "dedup_judge.md.j2").write_text("Hello\nROLE: dedup_judge\n")
    with pytest.raises(RuntimeError, match="first line"):
        render_prompt("dedup_judge", job_dir=job_dir, candidate="x")


def test_spec_json_garbage_does_not_break_build_call(job_dir: Path) -> None:
    (job_dir / "spec.json").write_text("{not json")
    call = build_call("scene_author", job_dir=job_dir, cfg=Config(), paths=get_paths(REPO_ROOT))
    assert "Purpose: see spec.json\n" in call.prompt
    (job_dir / "spec.json").write_text(json.dumps(["a list"]))
    build_call("scene_author", job_dir=job_dir, cfg=Config(), paths=get_paths(REPO_ROOT))
