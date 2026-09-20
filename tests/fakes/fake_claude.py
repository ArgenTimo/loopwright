#!/usr/bin/env python3
"""Fake `claude` CLI for tests (external-integrations skill). Stdlib only, real state on disk.

Installed on PATH under the name ``claude`` (see ``tests/fakes/claude_fixture.py``). Like the real
CLI in print mode it reads the prompt from stdin, really writes files into its cwd and prints one
``--output-format json`` result object.

Environment:
  FAKE_CLAUDE_STATE     directory for state: ``calls.jsonl`` (one record per invocation),
                        ``cursor`` (scenario queue position), ``sessions.json`` (session -> role),
                        ``pid`` / ``child_pid`` (hang scenarios), ``critic_calls``.
  FAKE_CLAUDE_SCENARIO  comma list, default ``ok``. Entries form a queue. An entry is consumed by
                        a call only when it applies to that call's role; when the head entry does
                        not apply the call behaves as ``ok`` and the queue does not move. The LAST
                        entry is sticky (never consumed). Role targeting: ``author_*`` entries and
                        ``writes_outside_sandbox`` apply to scene_author/scene_reviser,
                        ``critic_*`` to critic, ``spec_*`` to spec_writer, ``judge_*`` to
                        dedup_judge, ``ideas_*`` to ideator, ``<role>:<scenario>`` to exactly
                        that role,
                        everything else to every role. Macros: ``bad_json_then_ok`` =
                        ``bad_json,ok``; ``bad_json_twice`` = ``bad_json,bad_json,ok``.
  FAKE_CLAUDE_DELAY_S   sleep before answering (concurrency tests).

The role is inferred from the first prompt line ``ROLE: <role>``; a resumed session without that
line keeps the role recorded for the session.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

AUTHOR_ROLES = ("scene_author", "scene_reviser")
ROLES = (
    "spec_writer",
    "scene_author",
    "scene_reviser",
    "critic",
    "dedup_judge",
    "metadata_writer",
    "ideator",
)
MACROS = {
    "bad_json_then_ok": ["bad_json", "ok"],
    "bad_json_twice": ["bad_json", "bad_json", "ok"],
}
SELF_CHECK = (
    "checks_visual_pass",
    "checks_audio_pass",
    "previews_inspected",
    "integer_cycles",
    "no_forbidden_imports",
    "palette_only",
    "focal_clear",
    "motion_matches_purpose",
    "audio_three_tiers",
    "no_forbidden_sounds",
    "no_ip",
)
SCORES = (
    "composition",
    "readability",
    "palette",
    "motion_calm",
    "pixel_integrity",
    "concept_fidelity",
    "atmosphere",
)


# ------------------------------------------------------------------------------ state helpers
def _state_dir() -> Path:
    d = Path(os.environ.get("FAKE_CLAUDE_STATE") or (Path.cwd() / ".fake_claude_state"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_int(path: Path) -> int:
    try:
        return int(path.read_text().strip() or 0)
    except (OSError, ValueError):
        return 0


def _bump(path: Path) -> int:
    """Return the current counter value and store value + 1."""
    n = _read_int(path)
    path.write_text(str(n + 1))
    return n


def _applies(entry: str, role: str) -> tuple[bool, str]:
    if ":" in entry:
        target, _, name = entry.partition(":")
        return target.strip() == role, name.strip()
    if entry.startswith("author_") or entry == "writes_outside_sandbox":
        return role in AUTHOR_ROLES, entry
    if entry.startswith("critic_"):
        return role == "critic", entry
    if entry.startswith("spec_"):
        return role == "spec_writer", entry
    if entry.startswith("judge_"):
        return role == "dedup_judge", entry
    if entry.startswith("ideas_"):
        return role == "ideator", entry
    return True, entry


def _pick_scenario(state: Path, role: str) -> str:
    raw = os.environ.get("FAKE_CLAUDE_SCENARIO", "ok")
    queue: list[str] = []
    for item in (s.strip() for s in raw.split(",")):
        if item:
            queue.extend(MACROS.get(item, [item]))
    if not queue:
        return "ok"
    cursor = min(_read_int(state / "cursor"), len(queue) - 1)
    applies, name = _applies(queue[cursor], role)
    if not applies:
        return "ok"
    if cursor < len(queue) - 1:
        (state / "cursor").write_text(str(cursor + 1))
    return name


def _parse_args(argv: list[str]) -> dict[str, object]:
    out: dict[str, object] = {"resume": None, "max_turns": None, "model": None}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--resume", "-r") and i + 1 < len(argv):
            out["resume"] = argv[i + 1]
            i += 1
        elif a == "--max-turns" and i + 1 < len(argv):
            out["max_turns"] = argv[i + 1]
            i += 1
        elif a == "--model" and i + 1 < len(argv):
            out["model"] = argv[i + 1]
            i += 1
        i += 1
    return out


def _infer_role(prompt: str, session: str | None, state: Path) -> str:
    first = prompt.lstrip().splitlines()[0].strip() if prompt.strip() else ""
    if first.startswith("ROLE:"):
        role = first[5:].strip()
        if role in ROLES:
            return role
    if session:
        try:
            sessions = json.loads((state / "sessions.json").read_text())
            return str(sessions.get(session, "unknown"))
        except (OSError, ValueError):
            pass
    return "unknown"


def _remember_session(state: Path, session: str, role: str) -> None:
    path = state / "sessions.json"
    try:
        sessions = json.loads(path.read_text())
    except (OSError, ValueError):
        sessions = {}
    sessions[session] = role
    path.write_text(json.dumps(sessions))


# --------------------------------------------------------------------------- golden material
def _example_dir() -> Path:
    candidates = []
    if os.environ.get("LW_ROOT"):
        candidates.append(Path(os.environ["LW_ROOT"]))
    candidates.append(Path(__file__).resolve().parents[2])
    for root in candidates:
        d = root / "examples" / "orbital_observatory"
        if (d / "spec.json").is_file():
            return d
    raise SystemExit(f"fake claude: golden example not found under {candidates}")


def _digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def _write_spec(prompt: str) -> dict[str, object]:
    spec = json.loads((_example_dir() / "spec.json").read_text())
    h = _digest(prompt)
    spec["slug"] = f"fake-observatory-{h[:8]}"
    spec["seed"] = int(h[8:15], 16)
    spec["publish"] = None
    Path("spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    return spec


NEAR_DUPLICATE_DEDUP = (
    "purpose=focus; viewpoint=viewport of an orbital station; setting=low planetary orbit; "
    "primary_motion=slow rotation of a red planet; weather=none; time=station night; "
    "soundscape=life support hum and rare relay clicks"
)
REVIEW_BAND_DEDUP = (
    "purpose=focus; viewpoint=orbital station viewport; setting=low planetary orbit; "
    "primary_motion=slow planet rotation; weather=none; time=orbital sunrise; "
    "soundscape=soft synth pad and distant docking thumps"
)
RAINY_TRAIN_DEDUP = (
    "purpose=focus; viewpoint=train compartment window; setting=rainy countryside; "
    "primary_motion=passing fields and telegraph poles; weather=steady rain; time=dusk; "
    "soundscape=wheels on rails and rain on glass"
)


def _write_spec_variant(prompt: str, kind: str) -> dict[str, object]:
    """Golden spec with another identity. ``near_duplicate``: the same scene reworded (other
    planet colour); ``review_band``: same place, new time + soundscape (similar enough for the
    judge); ``rainy_train``: a concept that differs on every distinctness axis."""
    spec = json.loads((_example_dir() / "spec.json").read_text())
    h = _digest(prompt)
    spec["seed"] = int(h[8:15], 16)
    spec["publish"] = None
    if kind == "near_duplicate":
        spec["slug"] = f"fake-red-planet-station-{h[:8]}"
        spec["viewpoint"] = "viewport of an orbital station"
        spec["dedup_text"] = NEAR_DUPLICATE_DEDUP
    elif kind == "review_band":
        spec["slug"] = f"fake-station-sunrise-{h[:8]}"
        spec["dedup_text"] = REVIEW_BAND_DEDUP
    else:
        spec["slug"] = f"fake-rainy-train-{h[:8]}"
        spec["concept"] = (
            "A night train compartment crossing rainy countryside. Fields and telegraph poles "
            "slide past the wet window while the carriage lamp glows."
        )
        spec["viewpoint"] = "train compartment window"
        spec["setting"] = "rainy countryside"
        spec["dedup_text"] = RAINY_TRAIN_DEDUP
    Path("spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def _judge_duplicate(prompt: str) -> dict[str, object]:
    """Duplicate verdict naming the first neighbour slug listed in the prompt."""
    nearest = None
    marker = "slug `"
    start = prompt.find("## Nearest existing concepts")
    i = prompt.find(marker, max(start, 0))
    if i >= 0:
        nearest = prompt[i + len(marker) :].split("`", 1)[0]
    return {
        "duplicate": True,
        "nearest_slug": nearest,
        "reason": "Same viewpoint, setting, primary motion and weather; only one axis differs.",
    }


def _ideas_mixed() -> dict[str, object]:
    """Two usable ideas, one copy of the golden concept, one with a malformed dedup_text."""
    out = _ideas()
    ideas = out["ideas"]
    assert isinstance(ideas, list)
    ideas.append(
        {
            "prompt": "Night shift on an orbital station, a red planet turning outside",
            "purpose": "focus",
            "dedup_text": NEAR_DUPLICATE_DEDUP,
        }
    )
    ideas.append(
        {
            "prompt": "A greenhouse at noon with slow ceiling fans and dripping water",
            "purpose": "relax",
            "dedup_text": "greenhouse, noon, fans (not the canonical format)",
        }
    )
    return out


def _write_scene(forbidden_import: bool = False) -> list[str]:
    src = _example_dir() / "scene"
    Path("scene").mkdir(exist_ok=True)
    for name in ("scene.py", "audio.py"):
        shutil.copyfile(src / name, Path("scene") / name)
    if forbidden_import:
        p = Path("scene/scene.py")
        p.write_text(p.read_text() + "\nimport random  # noqa: E402  (forbidden on purpose)\n")
    notes = src / "NOTES.md"
    if notes.is_file():
        shutil.copyfile(notes, "scene/NOTES.md")
    else:
        Path("scene/NOTES.md").write_text(
            "# Notes\n\nCopy of the golden orbital observatory scene written by the fake CLI.\n"
        )
    return ["scene/scene.py", "scene/audio.py", "scene/NOTES.md"]


def _author_report(status: str, files: list[str], notes: str) -> dict[str, object]:
    ok = status == "ok"
    return {
        "status": status,
        "files": files,
        "layers": 9 if ok else 0,
        "local_effects": [],
        "preview_runs": 2 if ok else 0,
        "self_check": dict.fromkeys(SELF_CHECK, ok),
        "addressed_issue_ids": [],
        "notes": notes,
    }


def _critique(kind: str, round_no: int) -> dict[str, object]:
    if kind == "pass":
        return {
            "scores": dict.fromkeys(SCORES, 8),
            "overall": 8,
            "issues": [
                {
                    "id": f"C{round_no}-1",
                    "area": "palette",
                    "severity": "minor",
                    "description": "Hull and void ramps are close in value at the top-left corner.",
                    "fix_hint": "Lighten hull ramp index 1 slightly.",
                }
            ],
            "verdict": "pass",
        }
    if kind == "revise":
        scores = dict.fromkeys(SCORES, 7)
        scores["readability"] = 4
        return {
            "scores": scores,
            "overall": 6,
            "issues": [
                {
                    "id": f"C{round_no}-1",
                    "area": "readability",
                    "severity": "major",
                    "description": "The planet crescent merges with the viewport frame.",
                    "fix_hint": "Move the terminator 12 px to the right and darken the frame.",
                }
            ],
            "verdict": "revise",
        }
    return {
        "scores": dict.fromkeys(SCORES, 2),
        "overall": 2,
        "issues": [
            {
                "id": f"C{round_no}-1",
                "area": "concept",
                "severity": "blocking",
                "description": "The scene does not depict the concept at all.",
                "fix_hint": "",
            }
        ],
        "verdict": "reject",
    }


def _publish_plan() -> dict[str, object]:
    return {
        "title": "Orbital Observatory Night Shift · 8 Hours Deep Focus Ambience (Pixel Art)",
        "description": (
            "A quiet observation deck in low orbit while a vast planet turns beyond the glass. "
            "Console lights blink softly through the station night.\n\n"
            "What you'll hear: life support hum, distant relay clicks, soft air handlers.\n"
            "Good for studying, coding and reading.\n\n"
            # the metadata lint (M5) requires cfg.publish.production_note verbatim
            "Scene procedurally generated with code; soundscape built from procedural synthesis "
            "and CC0 field recordings.\n\n"
            "#pixelart #ambience #focus"
        ),
        "tags": ["pixel art", "ambience", "space station", "deep focus", "8 hours", "study"],
        "thumbnail_phase": 0.25,
    }


def _ideas() -> dict[str, object]:
    def dedup(
        purpose: str, vp: str, setting: str, motion: str, weather: str, t: str, s: str
    ) -> str:
        return (
            f"purpose={purpose}; viewpoint={vp}; setting={setting}; primary_motion={motion}; "
            f"weather={weather}; time={t}; soundscape={s}"
        )

    return {
        "ideas": [
            {
                "prompt": "Rain on the window of a mountain hut at night, stove glowing",
                "purpose": "sleep",
                "dedup_text": dedup(
                    "sleep",
                    "hut window",
                    "alpine valley",
                    "rain streaks on glass",
                    "steady rain",
                    "night",
                    "rain on glass and a low stove rumble",
                ),
            },
            {
                "prompt": "Lighthouse lamp room above a calm sea before dawn",
                "purpose": "focus",
                "dedup_text": dedup(
                    "focus",
                    "lamp room gallery",
                    "rocky coast",
                    "slow lamp sweep",
                    "none",
                    "pre-dawn",
                    "distant surf and a slow mechanism tick",
                ),
            },
        ]
    }


def _fenced(obj: object, lead: str = "Done.") -> str:
    return f"{lead}\n\n```json\n{json.dumps(obj, indent=2)}\n```"


def _ok_result(role: str, prompt: str, state: Path) -> str:
    if role == "spec_writer":
        return _fenced(_write_spec(prompt), "Wrote spec.json; `lw spec validate` passes.")
    if role in AUTHOR_ROLES:
        files = _write_scene()
        return _fenced(_author_report("ok", files, "Golden scene copied by the fake CLI."))
    if role == "critic":
        return _fenced(_critique("pass", _bump(state / "critic_calls") + 1), "Reviewed previews.")
    if role == "metadata_writer":
        return _fenced(_publish_plan())
    if role == "dedup_judge":
        return _fenced({"duplicate": False, "nearest_slug": None, "reason": "distinct setting"})
    if role == "ideator":
        return _fenced(_ideas())
    return "ok"


# ------------------------------------------------------------------------------------- main
def _emit(result: str, session: str, *, is_error: bool = False, subtype: str = "success") -> None:
    sys.stdout.write(
        json.dumps(
            {
                "type": "result",
                "subtype": subtype,
                "is_error": is_error,
                "duration_ms": 1234,
                "duration_api_ms": 1000,
                "num_turns": 3,
                "result": result,
                "session_id": session,
                "total_cost_usd": 0.0123,
            }
        )
        + "\n"
    )
    sys.stdout.flush()


def main() -> int:
    state = _state_dir()
    argv = sys.argv[1:]
    args = _parse_args(argv)
    prompt = sys.stdin.read()
    resume = args["resume"] if isinstance(args["resume"], str) else None
    session = resume or str(uuid.uuid4())
    role = _infer_role(prompt, resume, state)
    _remember_session(state, session, role)
    scenario = _pick_scenario(state, role)

    record = {
        "argv": argv,
        "cwd": str(Path.cwd()),
        "prompt": prompt,
        "role": role,
        "scenario": scenario,
        "session_id": session,
        "resumed": resume is not None,
        "pid": os.getpid(),
        "t_start": time.time(),
        "env": {
            "LW_RUNTIME": os.environ.get("LW_RUNTIME"),
            "LW_ROOT": os.environ.get("LW_ROOT"),
            "PATH_HEAD": os.environ.get("PATH", "").split(os.pathsep)[0],
            "has_ANTHROPIC_API_KEY": "ANTHROPIC_API_KEY" in os.environ,
            "has_ANTHROPIC_AUTH_TOKEN": "ANTHROPIC_AUTH_TOKEN" in os.environ,
        },
    }
    with (state / "calls.jsonl").open("a") as fh:
        fh.write(json.dumps(record) + "\n")

    delay = float(os.environ.get("FAKE_CLAUDE_DELAY_S") or 0)
    if delay > 0:
        time.sleep(delay)

    if scenario in ("timeout", "hang"):
        # A grandchild in the same process group: the bridge must kill the GROUP, not just us.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        (state / "child_pid").write_text(str(child.pid))
        (state / "pid").write_text(str(os.getpid()))
        time.sleep(600)
        return 0
    if scenario == "usage_limit":
        sys.stdout.write(f"Claude AI usage limit reached|{int(time.time()) + 3600}\n")
        return 1
    if scenario == "usage_limit_json":
        _emit("You've hit your session limit · resets 9:50pm", session, is_error=True)
        return 0
    if scenario == "crash":
        sys.stderr.write("Error: something exploded inside the CLI\n    at main (cli.js:1:1)\n")
        return 2
    if scenario == "bad_json":
        _emit('I finished the work. Here is the report: {"status": oops, not json', session)
        return 0
    if scenario == "noisy_ok":
        sys.stdout.write("warning: a deprecation notice the CLI printed before the JSON\n")
        _emit(_ok_result(role, prompt, state), session)
        sys.stdout.write("\n(trailing noise)\n")
        return 0

    spec_kinds = {
        "spec_near_duplicate": "near_duplicate",
        "spec_review_band": "review_band",
        "spec_rainy_train": "rainy_train",
    }
    if scenario in spec_kinds and role == "spec_writer":
        spec = _write_spec_variant(prompt, spec_kinds[scenario])
        _emit(_fenced(spec, "Wrote spec.json; `lw spec validate` passes."), session)
        return 0
    if scenario == "judge_duplicate" and role == "dedup_judge":
        _emit(_fenced(_judge_duplicate(prompt)), session)
        return 0
    if scenario == "ideas_mixed" and role == "ideator":
        _emit(_fenced(_ideas_mixed()), session)
        return 0
    if scenario == "ideas_empty" and role == "ideator":
        _emit(_fenced({"ideas": []}), session)
        return 0

    if scenario == "writes_outside_sandbox":
        files = _write_scene()
        root = Path(os.environ["LW_ROOT"]) if os.environ.get("LW_ROOT") else Path.cwd().parents[1]
        evil = root / "src" / "loopwright" / "evil.py"
        evil.parent.mkdir(parents=True, exist_ok=True)
        evil.write_text("# written outside the sandbox by fake_claude\n")
        _emit(_fenced(_author_report("ok", files, "Also patched the engine.")), session)
        return 0
    if scenario == "author_forbidden_import":
        files = _write_scene(forbidden_import=True)
        _emit(_fenced(_author_report("ok", files, "Used random for sparkle.")), session)
        return 0
    if scenario == "author_reject_concept":
        report = _author_report("reject_concept", [], "Concept requires a recognisable franchise.")
        _emit(_fenced(report, "Cannot build this."), session)
        return 0
    if scenario == "author_blocked":
        report = _author_report("blocked", [], "lw preview crashes with an engine error.")
        _emit(_fenced(report, "Blocked."), session)
        return 0
    if scenario == "critic_reject":
        _emit(_fenced(_critique("reject", _bump(state / "critic_calls") + 1)), session)
        return 0
    if scenario == "critic_revise":
        _emit(_fenced(_critique("revise", _bump(state / "critic_calls") + 1)), session)
        return 0
    if scenario == "critic_revise_then_pass":
        n = _bump(state / "critic_calls") + 1
        _emit(_fenced(_critique("revise" if n == 1 else "pass", n)), session)
        return 0

    # "ok" and anything unknown
    _emit(_ok_result(role, prompt, state), session)
    return 0


if __name__ == "__main__":
    sys.exit(main())
