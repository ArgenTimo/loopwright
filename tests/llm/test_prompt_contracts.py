"""Every prompt template: header, absolute paths, no template residue, a contract example that
validates against the role's output model, and an end-to-end pass through the bridge (fake CLI)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from tests.fakes.claude_fixture import install_fake_claude, read_calls

from loopwright.config import Config
from loopwright.effects.doc import effects_json
from loopwright.llm import bridge
from loopwright.llm.contracts import SCORE_KEYS, SELF_CHECK_KEYS, Critique
from loopwright.llm.roles import ROLES, Role, build_call, render_prompt
from loopwright.paths import get_paths
from loopwright.schema.spec import DEDUP_RE

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = REPO_ROOT / "examples" / "orbital_observatory"
AUTHORING = REPO_ROOT / "docs" / "SCENE_AUTHORING.md"
ENDING = "End your answer with exactly one fenced ```json block. Nothing after it."
JOB_ROLES = [r for r, rd in ROLES.items() if rd.cwd == "job"]
ALL_ROLES = list(ROLES)

NEIGHBOURS = [
    {
        "slug": "orbital-observatory-night-shift",
        "dedup_text": "purpose=focus; viewpoint=orbital station viewport; setting=low planetary "
        "orbit; primary_motion=slow planet rotation; weather=none; time=station night; "
        "soundscape=life support hum and rare relay clicks",
        "score": 0.8123,
    },
    {
        "slug": "harbour-fog-dawn",
        "dedup_text": "purpose=relax; viewpoint=harbour office window; "
        "setting=small fishing harbour; primary_motion=drifting fog; weather=fog; time=dawn; "
        "soundscape=water lapping and distant buoy",
        "score": 0.41,
    },
]


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    jd = tmp_path / "jobs" / "20260919-rainy-night-train-ab12"
    jd.mkdir(parents=True)
    shutil.copy(GOLDEN / "spec.json", jd / "spec.json")
    shutil.copytree(GOLDEN / "preview", jd / "preview")
    (jd / "reports").mkdir()
    return jd


def _context(role: Role, job_dir: Path) -> dict[str, Any]:
    ctx: dict[str, dict[str, Any]] = {
        "spec_writer": {
            "user_prompt": "Night train compartment, rain on the window, distant town lights.",
            "purpose": "sleep",
            "hours": 8,
            "neighbours": NEIGHBOURS,
        },
        "scene_author": {},
        "scene_reviser": {
            "report_files": [
                str(job_dir / "reports" / "check.json"),
                str(job_dir / "reports" / "critique_2.json"),
            ],
            "human_note": "The console LEDs blink too fast for my taste.",
            "revision": 2,
        },
        "critic": {"round": 2},
        "dedup_judge": {"candidate": NEIGHBOURS[0]["dedup_text"], "neighbours": NEIGHBOURS},
        "metadata_writer": {"rendered_hours": 8},
        "ideator": {
            "registry_texts": [n["dedup_text"] for n in NEIGHBOURS],
            "purpose_hint": "sleep",
            "season_hint": "late autumn",
            "n": 6,
        },
    }
    return ctx[role]


def _call(role: Role, job_dir: Path) -> bridge.LLMCall:
    rd = ROLES[role]
    return build_call(
        role,
        job_dir=job_dir if rd.cwd == "job" else None,
        cfg=Config(),
        paths=get_paths(REPO_ROOT),
        **_context(role, job_dir),
    )


def _json_blocks(text: str) -> list[str]:
    return re.findall(r"```json\n(.*?)\n```", text, flags=re.DOTALL)


def _example(role: Role, prompt: str) -> BaseModel:
    blocks = _json_blocks(prompt)
    assert len(blocks) == 1, f"{role}: exactly one contract example expected, got {len(blocks)}"
    # the bridge's own extractor must find the same block (it is what parses the model's answer)
    assert json.loads(bridge.extract_last_json_block(prompt) or "null") == json.loads(blocks[0])
    model = ROLES[role].output_model
    assert model is not None
    return model.model_validate_json(blocks[0])


# ------------------------------------------------------------------------------- every role


@pytest.mark.parametrize("role", ALL_ROLES)
def test_header_and_ending(role: Role, job_dir: Path) -> None:
    prompt = _call(role, job_dir).prompt
    lines = prompt.splitlines()
    assert lines[0] == f"ROLE: {role}"
    assert prompt.rstrip().endswith(ENDING)
    assert prompt.count(ENDING) == 1
    if role in JOB_ROLES:
        assert f"Job id: {job_dir.name}" in lines
        assert any(
            line.startswith("Job directory") and line.endswith(str(job_dir)) for line in lines
        )


@pytest.mark.parametrize("role", ALL_ROLES)
def test_no_template_residue(role: Role, job_dir: Path) -> None:
    prompt = _call(role, job_dir).prompt
    for token in ("{{", "{%", "%}", "{#", "#}", "Undefined", "endraw", "None\n"):
        assert token not in prompt, f"{role}: {token!r} left in the prompt"
    assert "}}" not in re.sub(r"```json\n.*?\n```", "", prompt, flags=re.DOTALL)
    assert "\n\n\n\n" not in prompt


@pytest.mark.parametrize("role", ALL_ROLES)
def test_paths_are_absolute_and_exist(role: Role, job_dir: Path) -> None:
    prompt = _call(role, job_dir).prompt
    required = {
        "spec_writer": [AUTHORING, job_dir / "spec.json", GOLDEN / "spec.json", REPO_ROOT],
        "scene_author": [
            AUTHORING,
            job_dir / "spec.json",
            GOLDEN / "scene" / "scene.py",
            GOLDEN / "scene" / "audio.py",
            REPO_ROOT,
        ],
        "scene_reviser": [
            AUTHORING,
            job_dir / "spec.json",
            GOLDEN,
            REPO_ROOT,
            job_dir / "reports" / "check.json",
            job_dir / "reports" / "critique_2.json",
        ],
        "critic": [
            AUTHORING,
            job_dir / "spec.json",
            *(
                job_dir / "preview" / n
                for n in ("contact.png", "motion.png", "seam.png", "key_0.png", "key_7.png")
            ),
        ],
        "dedup_judge": [job_dir],
        "metadata_writer": [AUTHORING, job_dir / "spec.json", job_dir / "preview" / "contact.png"],
        "ideator": [AUTHORING, REPO_ROOT],
    }[role]
    for p in required:
        assert p.is_absolute()
        assert str(p) in prompt, f"{role}: {p} missing"
    # every docs/examples/jobs path mentioned is spelled absolutely (no `docs/SCENE_AUTHORING.md`)
    for m in re.finditer(r"(\S*)(docs/SCENE_AUTHORING\.md|examples/orbital_observatory)", prompt):
        assert m.group(1).startswith("/"), f"{role}: relative path {m.group(0)!r}"


@pytest.mark.parametrize("role", ALL_ROLES)
def test_docs_are_referenced_not_pasted(role: Role, job_dir: Path) -> None:
    prompt = _call(role, job_dir).prompt
    assert len(prompt) < 8000, f"{role}: {len(prompt)} chars — prompts stay short"
    if role != "dedup_judge":
        assert "§" in prompt and "from disk" in prompt
    doc_lines = {ln.strip() for ln in AUTHORING.read_text().splitlines() if len(ln.strip()) > 80}
    # the contract example is required in the prompt and may coincide with the guide's §13 JSON
    prose = re.sub(r"```json\n.*?\n```", "", prompt, flags=re.DOTALL)
    pasted = [ln for ln in prose.splitlines() if ln.strip() in doc_lines]
    assert not pasted, f"{role}: guide text pasted into the prompt: {pasted[:2]}"


@pytest.mark.parametrize("role", ALL_ROLES)
def test_referenced_sections_exist_in_the_guide(role: Role, job_dir: Path) -> None:
    prompt = _call(role, job_dir).prompt
    headings = set(re.findall(r"^#{2,3} (\d+(?:\.\d+)?)\.? ", AUTHORING.read_text(), flags=re.M))
    for ref in re.findall(r"§(\d+(?:\.\d+)?)", prompt):
        assert ref in headings, f"{role}: §{ref} is not a SCENE_AUTHORING section"


@pytest.mark.parametrize("role", ALL_ROLES)
def test_contract_example_validates(role: Role, job_dir: Path) -> None:
    parsed = _example(role, _call(role, job_dir).prompt)
    assert isinstance(parsed, ROLES[role].output_model)  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ALL_ROLES)
def test_prompt_mentions_only_commands_the_role_may_run(role: Role, job_dir: Path) -> None:
    """Every `lw …` command shown in backticks is covered by an allowed Bash prefix."""
    prompt = _call(role, job_dir).prompt
    prefixes = [t[len("Bash(") : -len(":*)")] for t in ROLES[role].tools if t.endswith(":*)")]
    shown = re.findall(r"`(lw [^`]+)`", prompt)
    for cmd in shown:
        if cmd.startswith("lw registry similar"):  # spec_writer is told NOT to run it
            assert "do not run" in prompt
            continue
        assert any(cmd == p or cmd.startswith(p + " ") for p in prefixes), f"{role}: {cmd}"
    if not prefixes:
        assert not shown
    assert "uv run lw" not in prompt


# ------------------------------------------------------------------------------ per role


def test_spec_writer_prompt(job_dir: Path) -> None:
    prompt = _call("spec_writer", job_dir).prompt
    assert "Night train compartment, rain on the window" in prompt
    assert "Requested purpose: sleep (binding" in prompt
    assert "Requested hours: 8" in prompt
    assert "0.81 · orbital-observatory-night-shift · purpose=focus;" in prompt
    assert "`lw spec validate spec.json`" in prompt
    assert "`publish` stays null" in prompt
    assert "define every ramp name" in prompt
    spec = _example("spec_writer", prompt)
    assert spec.publish is None  # type: ignore[attr-defined]


def test_spec_writer_auto_and_empty_registry(job_dir: Path) -> None:
    prompt = render_prompt("spec_writer", job_dir=job_dir, user_prompt="A quiet harbour at dawn.")
    assert "Requested purpose: auto (decide" in prompt
    assert "Requested hours: auto (choose" in prompt
    assert "None — the registry has nothing close." in prompt


def test_spec_example_uses_real_effects_stacks_and_is_not_the_golden_scene(job_dir: Path) -> None:
    spec = _example("spec_writer", _call("spec_writer", job_dir).prompt)
    golden = json.loads((GOLDEN / "spec.json").read_text())
    assert spec.slug != golden["slug"]  # type: ignore[attr-defined]
    catalog = {e["name"]: e for e in effects_json()}  # what `lw effects list --json` prints
    ramps = set(spec.palette.ramps)  # type: ignore[attr-defined]
    for lp in spec.layers_plan:  # type: ignore[attr-defined]
        assert lp.effect in catalog, f"example uses unknown effect {lp.effect!r}"
        entry = catalog[lp.effect]
        assert lp.stack.name in entry["stacks"], f"{lp.effect} does not list {lp.stack.name}"
        # the example obeys the rule it teaches: ramps named in the note exist in the palette
        for ramp in re.findall(r"ramp (\w+)", lp.note):
            assert ramp in ramps, f"{lp.name}: ramp {ramp!r} not in the example palette"


def test_author_prompt(job_dir: Path) -> None:
    prompt = _call("scene_author", job_dir).prompt
    jid = job_dir.name
    for cmd in (
        "lw effects list --json",
        f"lw check {jid} --visual --json",
        f"lw check {jid} --audio --json",
        f"lw preview {jid} --no-video",
    ):
        assert f"`{cmd}`" in prompt
    assert "At most 4 preview runs" in prompt
    for f in ("scene/scene.py", "scene/audio.py", "scene/NOTES.md"):
        assert f in prompt
    assert f"ONLY under {job_dir}/" in prompt
    assert "Never run `git`" in prompt
    assert "CC0 only" in prompt
    assert "§7.3 (forbidden sounds)" in prompt
    report = _example("scene_author", prompt)
    assert set(report.self_check) == set(SELF_CHECK_KEYS)  # type: ignore[attr-defined]
    assert report.addressed_issue_ids == []  # type: ignore[attr-defined]
    for key in SELF_CHECK_KEYS:
        assert key in prompt


def test_reviser_prompt(job_dir: Path) -> None:
    prompt = _call("scene_reviser", job_dir).prompt
    assert "The console LEDs blink too fast for my taste." in prompt
    assert "Revision: 2" in prompt
    assert "addressed_issue_ids`: REQUIRED" in prompt
    assert "not a rewrite" in prompt
    assert f"ONLY under {job_dir}/" in prompt
    report = _example("scene_reviser", prompt)
    assert report.addressed_issue_ids  # type: ignore[attr-defined]
    assert set(report.self_check) == set(SELF_CHECK_KEYS)  # type: ignore[attr-defined]


def test_reviser_without_inputs_still_has_a_task(job_dir: Path) -> None:
    prompt = render_prompt("scene_reviser", job_dir=job_dir)
    assert "No report was attached" in prompt
    assert "<human_note>" not in prompt
    only_note = render_prompt("scene_reviser", job_dir=job_dir, human_note="Dim the planet.")
    assert "Dim the planet." in only_note
    assert "No report was attached" not in only_note
    assert "Report files" not in only_note


def test_critic_prompt(job_dir: Path) -> None:
    prompt = _call("critic", job_dir).prompt
    assert "Critique round: 2" in prompt
    assert "`C2-1`, `C2-2`" in prompt
    assert "Purpose: focus" in prompt
    assert "§4" in prompt and "§10" in prompt
    for key in SCORE_KEYS:
        assert key in prompt
    assert "scene/scene.py" not in prompt  # fresh eyes: never pointed at the author's code
    crit = _example("critic", prompt)
    assert isinstance(crit, Critique)
    assert set(crit.scores) == set(SCORE_KEYS)
    assert [i.id for i in crit.issues] == ["C2-1", "C2-2"]
    # the example must be self-consistent with the pass rule the pipeline computes
    assert crit.computed_pass() == (crit.verdict == "pass")


def test_dedup_judge_prompt(job_dir: Path) -> None:
    prompt = _call("dedup_judge", job_dir).prompt
    assert NEIGHBOURS[0]["dedup_text"] in prompt
    assert "0.812 · slug `orbital-observatory-night-shift`" in prompt
    assert "You have no tools" in prompt
    many = [{"slug": f"s-{i}", "dedup_text": f"text {i}", "score": 0.9 - i / 10} for i in range(8)]
    capped = render_prompt("dedup_judge", job_dir=job_dir, candidate="c", neighbours=many)
    assert "slug `s-4`" in capped and "slug `s-5`" not in capped  # top-5 only
    empty = render_prompt("dedup_judge", job_dir=job_dir, candidate="c")
    assert "None." in empty


def test_metadata_prompt(job_dir: Path) -> None:
    cfg = Config.model_validate({"lint": {"banned_terms": ["starfleet"]}})
    call = build_call("metadata_writer", job_dir=job_dir, cfg=cfg, paths=get_paths(REPO_ROOT))
    assert cfg.publish.production_note in call.prompt
    assert "must not appear anywhere, in any casing: starfleet." in call.prompt
    assert "§12" in call.prompt
    plan = _example("metadata_writer", call.prompt)
    assert len(plan.title) <= 90 and len(plan.tags) <= 15  # type: ignore[attr-defined]
    assert cfg.publish.production_note in plan.description  # type: ignore[attr-defined]
    no_terms = build_call(
        "metadata_writer", job_dir=job_dir, cfg=Config(), paths=get_paths(REPO_ROOT)
    )
    assert "must not appear anywhere" not in no_terms.prompt


def test_ideator_prompt(job_dir: Path) -> None:
    prompt = _call("ideator", job_dir).prompt
    assert "Propose exactly 6 ideas." in prompt
    assert 'use "sleep" for every idea' in prompt
    assert "late autumn" in prompt
    assert NEIGHBOURS[1]["dedup_text"] in prompt
    ideas = _example("ideator", prompt)
    for idea in ideas.ideas:  # type: ignore[attr-defined]
        assert DEDUP_RE.match(idea.dedup_text)
        assert idea.dedup_text.startswith(f"purpose={idea.purpose};")
    bare = render_prompt("ideator")
    assert "Nothing yet." in bare and "Propose exactly 10 ideas." in bare


def test_user_text_cannot_inject_template_code(job_dir: Path) -> None:
    evil = '{{ job_dir }} {% raw %} ```json {"x": 1} ```'
    prompt = render_prompt("spec_writer", job_dir=job_dir, user_prompt=evil)
    assert evil in prompt  # rendered verbatim, not evaluated


# ---------------------------------------------------------------- through the bridge (fake CLI)


@pytest.mark.parametrize("role", ALL_ROLES)
def test_prompt_through_bridge_with_fake_cli(
    role: Role, job_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = install_fake_claude(tmp_path, monkeypatch)
    if role == "spec_writer":
        (job_dir / "spec.json").unlink()
    call = _call(role, job_dir)
    result = bridge.run(call, cfg=Config(), log_dir=job_dir / "llm")

    assert isinstance(result.parsed, ROLES[role].output_model)  # type: ignore[arg-type]
    assert result.retried is False
    calls = read_calls(state)
    assert len(calls) == 1
    assert calls[0]["prompt"] == call.prompt  # the rendered prompt reached the CLI on stdin
    assert calls[0]["prompt"].splitlines()[0] == f"ROLE: {role}"
    assert Path(calls[0]["cwd"]) == call.cwd
    if role == "spec_writer":
        assert (job_dir / "spec.json").is_file()
    if role in ("scene_author", "scene_reviser"):
        assert (job_dir / "scene" / "scene.py").is_file()
        assert (job_dir / "scene" / "audio.py").is_file()
    assert result.raw_path is not None and result.raw_path.parent == job_dir / "llm"
