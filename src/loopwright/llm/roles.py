"""Runtime LLM roles: tools, turn budgets, output models and prompt rendering (ARCHITECTURE §10.2).

The templates live in ``prompts/<role>.md.j2``. Every rendered prompt starts with the line
``ROLE: <role>`` and tells the runtime model which ``docs/SCENE_AUTHORING.md`` sections to read from
disk; the docs are never pasted into the prompt.

allowedTools pattern syntax (verified against the installed ``claude`` CLI 2.1.278):
``Bash(<prefix>:*)`` is prefix matching on a word boundary — it allows ``<prefix>`` and
``<prefix> <anything>``; ``Bash(<glob>)`` with a bare ``*`` is wildcard matching. The ``lw``
subcommands use the prefix form; ``python -m pytest jobs/*`` needs the wildcard form because the
text after ``jobs/`` is not separated by a space.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel

from loopwright.config import Config
from loopwright.llm.contracts import (
    SCORE_KEYS,
    SELF_CHECK_KEYS,
    AuthorReport,
    Critique,
    DedupVerdict,
    IdeaList,
    PublishPlan,
    SceneSpec,
)
from loopwright.paths import Paths, get_paths

if TYPE_CHECKING:
    from loopwright.llm.bridge import LLMCall

Role = Literal[
    "spec_writer",
    "scene_author",
    "scene_reviser",
    "critic",
    "dedup_judge",
    "metadata_writer",
    "ideator",
]
ROLE_NAMES: tuple[Role, ...] = get_args(Role)

SHORT_TIMEOUT_S = 900
"""Upper bound for the roles that do not author code (critic, metadata, dedup, ideator)."""

# §10.2 lists Read + Bash for spec_writer, but the role must write ``spec.json`` and iterate on
# ``lw spec validate`` — impossible without a file tool (Bash redirects are denied). Write/Edit added.
_SPEC_TOOLS: tuple[str, ...] = (
    "Read",
    "Write",
    "Edit",
    "Bash(lw effects list:*)",
    "Bash(lw assets search:*)",
    "Bash(lw spec validate:*)",
)
_AUTHOR_TOOLS: tuple[str, ...] = (
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "Bash(lw preview:*)",
    "Bash(lw check:*)",
    "Bash(lw effects list:*)",
    "Bash(lw assets search:*)",
    "Bash(lw assets fetch:*)",
    "Bash(python -m pytest jobs/*)",
)


@dataclass(frozen=True)
class RoleDef:
    name: Role
    template: str
    tools: list[str]
    max_turns: int
    output_model: type[BaseModel] | None
    cwd: Literal["job", "root"]
    short_timeout: bool = False


def _role(
    name: Role,
    tools: tuple[str, ...],
    max_turns: int,
    output_model: type[BaseModel],
    cwd: Literal["job", "root"] = "job",
    short_timeout: bool = False,
) -> RoleDef:
    return RoleDef(
        name=name,
        template=f"{name}.md.j2",
        tools=list(tools),
        max_turns=max_turns,
        output_model=output_model,
        cwd=cwd,
        short_timeout=short_timeout,
    )


ROLES: dict[Role, RoleDef] = {
    "ideator": _role("ideator", ("Read",), 3, IdeaList, cwd="root", short_timeout=True),
    # queries the effect catalogue, writes spec.json and iterates on `lw spec validate`; §10.2's
    # 12 ran out on a real run with the file already written (D-041)
    "spec_writer": _role("spec_writer", _SPEC_TOOLS, 30, SceneSpec),
    "dedup_judge": _role("dedup_judge", (), 1, DedupVerdict, short_timeout=True),
    "scene_author": _role("scene_author", _AUTHOR_TOOLS, 60, AuthorReport),
    "scene_reviser": _role("scene_reviser", _AUTHOR_TOOLS, 40, AuthorReport),
    # the critic opens up to 11 images (contact, motion, seam, key_0..7) plus spec.json, and each
    # Read costs a turn — §10.2's 6 was exhausted mid-inspection on a real run (D-037)
    "critic": _role("critic", ("Read",), 20, Critique, short_timeout=True),
    "metadata_writer": _role("metadata_writer", ("Read",), 10, PublishPlan, short_timeout=True),
}

# Optional context per role. Anything not listed here and not supplied by the caller makes the
# render fail (StrictUndefined) — a prompt with a hole in it must never reach the model.
_DEFAULTS: dict[Role, dict[str, Any]] = {
    "spec_writer": {"purpose": "auto", "hours": "auto", "neighbours": []},
    "scene_author": {"purpose": "see spec.json", "hours": "see spec.json"},
    "scene_reviser": {
        "purpose": "see spec.json",
        "hours": "see spec.json",
        "report_files": [],
        "human_note": None,
        "revision": 1,
    },
    "critic": {"purpose": "see spec.json", "hours": "see spec.json", "round": 1},
    "dedup_judge": {"neighbours": []},
    "metadata_writer": {"purpose": "see spec.json", "banned_terms": []},
    "ideator": {"registry_texts": [], "purpose_hint": None, "season_hint": None, "n": 10},
}

_PREVIEW_SHEETS: tuple[str, ...] = ("contact.png", "motion.png", "seam.png")


def _repo_prompts() -> Path:
    return Path(__file__).resolve().parents[3] / "prompts"


def _prompts_dir(paths: Paths) -> Path:
    """The root's ``prompts/``; falls back to the checkout's when the root has none (tmp roots)."""
    return paths.prompts if paths.prompts.is_dir() else _repo_prompts()


@lru_cache(maxsize=8)
def _env(prompts_dir: Path) -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(prompts_dir)),
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["tojson_compact"] = lambda v: json.dumps(v, ensure_ascii=False)
    return env


def _abs(p: Any) -> str:
    # absolute() — not resolve(): a tmp root may symlink docs/ and the prompt must name the root's path
    return str(Path(p).expanduser().absolute())


def _base_context(role: Role, paths: Paths) -> dict[str, Any]:
    return {
        "role": role,
        "repo_root": str(paths.root),
        "authoring_doc": str(paths.docs / "SCENE_AUTHORING.md"),
        "architecture_doc": str(paths.docs / "ARCHITECTURE.md"),
        "golden_dir": str(paths.examples / "orbital_observatory"),
        "self_check_keys": list(SELF_CHECK_KEYS),
        "score_keys": list(SCORE_KEYS),
    }


def _render(role: Role, paths: Paths, ctx: dict[str, Any]) -> str:
    if role not in ROLES:
        raise KeyError(f"unknown role: {role!r}")
    full: dict[str, Any] = {**_base_context(role, paths), **_DEFAULTS[role], **ctx}
    for key in ("job_dir", "repo_root", "authoring_doc", "architecture_doc", "golden_dir"):
        if full.get(key) is not None:
            full[key] = _abs(full[key])
    if full.get("job_dir") is not None and "job_id" not in full:
        full["job_id"] = Path(full["job_dir"]).name
    text = _env(_prompts_dir(paths)).get_template(ROLES[role].template).render(**full)
    first = text.split("\n", 1)[0]
    if first != f"ROLE: {role}":
        raise RuntimeError(f"prompts/{ROLES[role].template}: first line must be 'ROLE: {role}'")
    return text


def render_prompt(role: Role, **ctx: Any) -> str:
    """Render ``prompts/<role>.md.j2``. Missing required context raises ``UndefinedError``.

    Required context: job roles need ``job_dir`` (``job_id`` defaults to its name);
    ``spec_writer``: ``user_prompt``; ``dedup_judge``: ``candidate``; ``critic``:
    ``preview_files``; ``metadata_writer``: ``rendered_hours``, ``production_note``,
    ``contact_sheet``. Everything else has a default (see ``_DEFAULTS``). ``build_call`` fills the
    path- and config-derived values itself.
    """
    return _render(role, get_paths(), dict(ctx))


def _spec_facts(job_dir: Path) -> dict[str, Any]:
    """Purpose / hours from ``spec.json`` when it exists and parses (best effort, never raises)."""
    try:
        raw = json.loads((job_dir / "spec.json").read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if raw.get("purpose") in ("sleep", "focus", "relax"):
        out["purpose"] = raw["purpose"]
    if isinstance(raw.get("duration_hours"), int):
        out["hours"] = raw["duration_hours"]
    return out


def preview_files(job_dir: Path) -> list[str]:
    """Absolute paths of the critic's inputs: the three sheets, then ``key_*.png`` in order."""
    prev = Path(job_dir).resolve() / "preview"
    files = [prev / name for name in _PREVIEW_SHEETS]
    files += sorted(prev.glob("key_*.png"), key=lambda p: (len(p.name), p.name))
    return [str(p) for p in files]


def build_call(
    role: Role,
    *,
    job_dir: Path | None,
    cfg: Config,
    paths: Paths,
    resume_session: str | None = None,
    **ctx: Any,
) -> LLMCall:
    """Assemble the ``LLMCall`` for ``role``; ``ctx`` is the role-specific template context."""
    from loopwright.llm.bridge import LLMCall

    rd = ROLES[role]
    full: dict[str, Any] = {}
    cwd = paths.root
    job_id: str | None = None
    if rd.cwd == "job":
        if job_dir is None:
            raise ValueError(f"role {role!r} runs inside a job workspace; job_dir is required")
        job_dir = Path(job_dir).resolve()
        cwd = job_dir
        job_id = str(ctx.get("job_id") or job_dir.name)
        full.update(job_dir=str(job_dir), job_id=job_id)
        if role != "spec_writer":
            full.update(_spec_facts(job_dir))
        if role == "critic":
            full["preview_files"] = preview_files(job_dir)
        if role == "metadata_writer":
            full["contact_sheet"] = str(job_dir / "preview" / "contact.png")
            full["production_note"] = cfg.publish.production_note
            full["banned_terms"] = list(cfg.lint.banned_terms)
            if "hours" in full:
                full["rendered_hours"] = full["hours"]
    full.update(ctx)
    timeout = min(cfg.llm.timeout_s, SHORT_TIMEOUT_S) if rd.short_timeout else cfg.llm.timeout_s
    return LLMCall(
        role=role,
        prompt=_render(role, paths, full),
        cwd=cwd,
        allowed_tools=list(rd.tools),
        max_turns=rd.max_turns,
        timeout_s=timeout,
        output_model=rd.output_model,
        resume_session=resume_session,
        job_id=job_id,
    )


__all__ = [
    "ROLES",
    "ROLE_NAMES",
    "SHORT_TIMEOUT_S",
    "Role",
    "RoleDef",
    "build_call",
    "preview_files",
    "render_prompt",
]
