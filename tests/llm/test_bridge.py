"""LLM bridge against the fake `claude` executable: outcomes are read from real state (the fake's
calls.jsonl, files in cwd, log files, process liveness), never from call sequences."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from tests.fakes.claude_fixture import FakeClaude, pid_alive

from loopwright.config import Config
from loopwright.errors import ContractError, JobCancelled, QuotaExceeded
from loopwright.llm import bridge
from loopwright.llm.bridge import LLMCall, LLMProcessError, LLMTimeout
from loopwright.llm.contracts import (
    AuthorReport,
    Critique,
    DedupVerdict,
    IdeaList,
    PublishPlan,
    SceneSpec,
)


def make_call(tmp_path: Path, role: str = "scene_author", **kw: Any) -> LLMCall:
    cwd = tmp_path / "jobs" / "20260919-test-abcd"
    cwd.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = {
        "role": role,
        "prompt": f"ROLE: {role}\nJob: 20260919-test-abcd\nDo the work.",
        "cwd": cwd,
        "allowed_tools": ["Read", "Write", "Bash(lw preview:*)"],
        "max_turns": 7,
        "timeout_s": 60,
        "output_model": AuthorReport,
        "job_id": "20260919-test-abcd",
    }
    defaults.update(kw)
    return LLMCall(**defaults)


def wait_dead(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid)


# ------------------------------------------------------------------------------- pure helpers
def test_extract_last_block_wins() -> None:
    text = 'First:\n```json\n{"a": 1}\n```\nthen\n```json\n{"a": 2}\n```\n'
    assert json.loads(bridge.extract_last_json_block(text) or "") == {"a": 2}


def test_extract_ignores_other_fences_and_accepts_bare_object() -> None:
    text = '```json\n{"a": 1}\n```\n```python\nprint({"b": 2})\n```'
    assert json.loads(bridge.extract_last_json_block(text) or "") == {"a": 1}
    assert bridge.extract_last_json_block('  {"bare": true}\n') == '{"bare": true}'


def test_extract_none() -> None:
    assert bridge.extract_last_json_block("no json here") is None
    assert bridge.extract_last_json_block("{not json}") is None
    assert bridge.extract_last_json_block("") is None


NOW = datetime(2026, 9, 19, 20, 0, 0).timestamp()  # local 20:00

QUOTA_CASES: list[tuple[str, float | None]] = [
    (f"Claude AI usage limit reached|{int(NOW) + 1800}", 1800.0),
    ("You've hit your session limit · resets 9:50pm", 6600.0),
    ("You've hit your weekly limit · resets at 21:50", 6600.0),
    ("You've hit your usage limit. Resets 3am", 25200.0),
    ("5-hour limit reached ∙ resets 8pm", 86400.0),  # already 20:00 → tomorrow
    ("API Error: Rate limit exceeded, slow down", None),
    ("Error: quota exhausted for this billing period", None),
    ('API Error: 529 {"type":"overloaded_error","message":"Overloaded"}', None),
    ("API Error: 429 Too Many Requests", None),
]


@pytest.mark.parametrize(("message", "retry_after"), QUOTA_CASES)
def test_detect_quota_known_messages(message: str, retry_after: float | None) -> None:
    is_quota, after = bridge.detect_quota(message, 1, now=NOW)
    assert is_quota
    assert after == pytest.approx(retry_after) if retry_after is not None else after is None


def test_every_quota_pattern_is_exercised() -> None:
    import re

    for pattern in bridge.QUOTA_PATTERNS:
        assert any(re.search(pattern, msg, re.IGNORECASE) for msg, _ in QUOTA_CASES), pattern


def test_detect_quota_negative() -> None:
    assert bridge.detect_quota("TypeError: cannot read properties of undefined", 2) == (False, None)
    # a successful answer that merely talks about quotas is not a quota failure
    assert bridge.detect_quota("The spec mentions a rate limit of events.", 0) == (False, None)
    assert bridge.detect_quota("port 14290 refused", 1) == (False, None)


def test_detect_quota_timezone_hint() -> None:
    is_quota, after = bridge.detect_quota("limit reached · resets 9pm (Europe/Berlin)", 1, now=NOW)
    assert is_quota
    assert after is not None and 0 < after <= 86400


def test_build_argv_shapes(tmp_path: Path) -> None:
    cfg = Config()
    call = make_call(tmp_path, resume_session="sess-1")
    argv = bridge.build_argv(call, cfg)
    head = ["claude", "-p", "--output-format", "json", "--model", "opus", "--max-turns", "7"]
    assert argv[:8] == head
    i = argv.index("--allowedTools")
    assert argv[i + 1 : i + 4] == ["Read", "Write", "Bash(lw preview:*)"]
    assert argv[-2:] == ["--resume", "sess-1"]
    assert call.prompt not in argv

    toolless = bridge.build_argv(make_call(tmp_path, "dedup_judge", allowed_tools=[]), cfg)
    assert "--allowedTools" not in toolless
    assert toolless[toolless.index("--tools") + 1] == ""


def test_build_env_scrubs_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    monkeypatch.setattr(bridge, "_warned_credentials", False)
    parent = {
        "PATH": "/usr/bin",
        "HOME": "/home/x",
        "ANTHROPIC_API_KEY": "placeholder",
        "ANTHROPIC_AUTH_TOKEN": "placeholder",
        "LW_ROOT": str(tmp_path),
    }
    with caplog.at_level(logging.WARNING, logger="loopwright.llm.bridge"):
        env = bridge.build_env(parent)
        bridge.build_env(parent)
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_AUTH_TOKEN" not in env
    assert env["LW_RUNTIME"] == "1"
    assert env["LW_ROOT"] == str(tmp_path)
    assert env["HOME"] == "/home/x"
    assert env["PATH"].split(os.pathsep) == [str(Path(sys.executable).parent), "/usr/bin"]
    warnings = [r for r in caplog.records if "ANTHROPIC_API_KEY" in r.getMessage()]
    assert len(warnings) == 1
    assert "placeholder" not in warnings[0].getMessage()
    assert "ANTHROPIC_API_KEY" in parent  # the parent mapping is not mutated


# ---------------------------------------------------------------------------- against the fake
def test_child_env_scrubbed_and_prompt_on_stdin(
    fake_claude: FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lw_root: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "placeholder")
    call = make_call(tmp_path, prompt="ROLE: scene_author\n" + "long prompt line\n" * 20000)
    res = bridge.run(call, cfg=Config())

    (rec,) = fake_claude.calls()
    assert rec["env"]["LW_RUNTIME"] == "1"
    assert rec["env"]["has_ANTHROPIC_API_KEY"] is False
    assert rec["env"]["has_ANTHROPIC_AUTH_TOKEN"] is False
    assert rec["env"]["LW_ROOT"] == str(lw_root)
    assert rec["env"]["PATH_HEAD"] == str(Path(sys.executable).parent)
    assert rec["prompt"] == call.prompt  # > 64 KiB delivered intact on stdin
    assert all("long prompt line" not in a for a in rec["argv"])
    assert rec["cwd"] == str(call.cwd)
    assert rec["argv"][:3] == ["-p", "--output-format", "json"]

    assert isinstance(res.parsed, AuthorReport) and res.parsed.status == "ok"
    assert res.session_id == rec["session_id"]
    assert res.num_turns == 3 and res.cost_usd == pytest.approx(0.0123)
    assert not res.retried and res.raw_path is None
    for name in ("scene.py", "audio.py", "NOTES.md"):
        assert (call.cwd / "scene" / name).is_file()


@pytest.mark.parametrize(
    ("role", "model"),
    [
        ("spec_writer", SceneSpec),
        ("scene_author", AuthorReport),
        ("scene_reviser", AuthorReport),
        ("critic", Critique),
        ("dedup_judge", DedupVerdict),
        ("metadata_writer", PublishPlan),
        ("ideator", IdeaList),
    ],
)
def test_ok_scenario_satisfies_every_role_contract(
    fake_claude: FakeClaude, tmp_path: Path, role: str, model: type[BaseModel]
) -> None:
    res = bridge.run(make_call(tmp_path, role, output_model=model), cfg=Config())
    assert isinstance(res.parsed, model)
    assert not res.retried
    if isinstance(res.parsed, Critique):
        assert res.parsed.computed_pass()


def test_ok_spec_writer_writes_a_valid_varied_spec(fake_claude: FakeClaude, tmp_path: Path) -> None:
    from loopwright.schema.spec import validate_spec_file

    a = make_call(tmp_path, "spec_writer", output_model=SceneSpec)
    bridge.run(a, cfg=Config())
    spec_a, errors = validate_spec_file(a.cwd / "spec.json")
    assert spec_a is not None and errors == []
    assert spec_a.publish is None

    b = make_call(tmp_path, "spec_writer", output_model=SceneSpec)
    b.prompt += "\nanother idea"
    res_b = bridge.run(b, cfg=Config())
    assert isinstance(res_b.parsed, SceneSpec)
    assert (res_b.parsed.slug, res_b.parsed.seed) != (spec_a.slug, spec_a.seed)


def test_output_model_none_returns_text_only(fake_claude: FakeClaude, tmp_path: Path) -> None:
    res = bridge.run(make_call(tmp_path, output_model=None), cfg=Config())
    assert res.parsed is None and "```json" in res.text


def test_noise_around_cli_json_is_tolerated(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("noisy_ok")
    res = bridge.run(make_call(tmp_path, "critic", output_model=Critique), cfg=Config())
    assert isinstance(res.parsed, Critique)


def test_contract_retry_resumes_the_session(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("bad_json_then_ok")
    log_dir = tmp_path / "llm"
    res = bridge.run(make_call(tmp_path), cfg=Config(), log_dir=log_dir)

    assert res.retried and isinstance(res.parsed, AuthorReport)
    first, second = fake_claude.calls()
    assert not first["resumed"] and second["resumed"]
    assert second["session_id"] == first["session_id"] == res.session_id
    assert second["role"] == "scene_author"  # the fake keeps the role per session, like the CLI
    assert "exactly one fenced ```json block" in second["prompt"]
    assert "no fenced" in second["prompt"]  # the validation error text is passed back
    assert res.num_turns == 6

    logs = sorted(log_dir.iterdir())
    assert [p.name for p in logs] == ["01_scene_author.json", "02_scene_author.json"]
    statuses = [json.loads(p.read_text())["status"] for p in logs]
    assert statuses == ["contract_error", "ok"]
    assert res.raw_path == logs[1]


def test_contract_error_after_single_retry(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("bad_json_twice")
    log_dir = tmp_path / "llm"
    with pytest.raises(ContractError, match="after one retry"):
        bridge.run(make_call(tmp_path), cfg=Config(), log_dir=log_dir)
    assert len(fake_claude.calls()) == 2  # exactly one retry, the third (ok) entry is never reached
    statuses = [json.loads(p.read_text())["status"] for p in sorted(log_dir.iterdir())]
    assert statuses == ["contract_error", "contract_error"]


def test_contract_error_message_carries_pydantic_errors(
    fake_claude: FakeClaude, tmp_path: Path
) -> None:
    # The fake answers with a valid AuthorReport; demanding a Critique fails validation twice.
    with pytest.raises(ContractError) as exc:
        bridge.run(make_call(tmp_path, output_model=Critique), cfg=Config())
    msg = str(exc.value)
    assert "Critique validation failed" in msg
    assert "scores" in msg and "verdict" in msg
    assert "Field required" in fake_claude.calls()[1]["prompt"]


def test_usage_limit_exit_code_form(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("usage_limit")
    log_dir = tmp_path / "llm"
    with pytest.raises(QuotaExceeded) as exc:
        bridge.run(make_call(tmp_path), cfg=Config(), log_dir=log_dir)
    assert exc.value.retry_after_s == pytest.approx(3600, abs=120)
    assert "usage limit" in str(exc.value)
    assert len(fake_claude.calls()) == 1  # quota is never retried by the bridge
    (entry,) = list(log_dir.iterdir())
    assert json.loads(entry.read_text())["status"] == "quota"


def test_usage_limit_is_error_json_form(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("usage_limit_json")
    with pytest.raises(QuotaExceeded) as exc:
        bridge.run(make_call(tmp_path), cfg=Config())
    assert exc.value.retry_after_s is not None and 0 < exc.value.retry_after_s <= 86400
    assert "session limit" in str(exc.value)


def test_crash_is_a_process_error_not_quota(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("crash")
    log_dir = tmp_path / "llm"
    with pytest.raises(LLMProcessError, match="exit 2") as exc:
        bridge.run(make_call(tmp_path), cfg=Config(), log_dir=log_dir)
    assert not isinstance(exc.value, QuotaExceeded)
    assert "something exploded" in str(exc.value)
    entry = json.loads(next(iter(log_dir.iterdir())).read_text())
    assert entry["status"] == "error" and "something exploded" in entry["stderr_tail"]


def test_missing_executable_is_a_process_error(tmp_path: Path) -> None:
    cfg = Config()
    cfg.llm.command = "definitely-not-a-real-claude-binary"
    with pytest.raises(LLMProcessError, match="not found"):
        bridge.run(make_call(tmp_path), cfg=cfg)


def test_timeout_raises_and_is_logged(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("hang")
    log_dir = tmp_path / "llm"
    t0 = time.monotonic()
    with pytest.raises(LLMTimeout, match="process group killed"):
        bridge.run(make_call(tmp_path, timeout_s=1), cfg=Config(), log_dir=log_dir)
    assert time.monotonic() - t0 < 10  # nowhere near the fake's 600 s sleep
    (entry,) = list(log_dir.iterdir())
    assert json.loads(entry.read_text())["status"] == "timeout"
    for rec in fake_claude.calls():  # the record is written before the fake starts hanging
        assert wait_dead(rec["pid"])


@pytest.mark.slow
def test_timeout_kills_the_process_group(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("hang")
    log_dir = tmp_path / "llm"
    # 3 s: the fake must get far enough to write its pid files on a loaded machine.
    with pytest.raises(LLMTimeout):
        bridge.run(make_call(tmp_path, timeout_s=3), cfg=Config(), log_dir=log_dir)
    pid, child = fake_claude.pid(), fake_claude.pid("child_pid")
    assert pid is not None and child is not None
    assert wait_dead(pid), "CLI process survived the timeout"
    assert wait_dead(child), "grandchild in the CLI's process group survived the timeout"
    (entry,) = list(log_dir.iterdir())
    assert json.loads(entry.read_text())["status"] == "timeout"


def test_cancel_kills_the_process_group_quickly(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("hang")
    cancel = threading.Event()
    outcome: dict[str, Any] = {}
    events: list[dict[str, Any]] = []

    def target() -> None:
        try:
            bridge.run(
                make_call(tmp_path, timeout_s=300),
                cfg=Config(),
                cancel=cancel,
                on_event=lambda kind, data: events.append({"kind": kind, **data}),
            )
        except BaseException as exc:
            outcome["exc"] = exc
            outcome["t"] = time.monotonic()

    thread = threading.Thread(target=target)
    thread.start()
    deadline = time.monotonic() + 30
    while fake_claude.pid("pid") is None and time.monotonic() < deadline:
        time.sleep(0.05)
    pid, child = fake_claude.pid(), fake_claude.pid("child_pid")
    assert pid is not None and child is not None and pid_alive(pid)

    t_cancel = time.monotonic()
    cancel.set()
    thread.join(timeout=20)
    assert not thread.is_alive()
    assert isinstance(outcome["exc"], JobCancelled)
    assert outcome["t"] - t_cancel < 2.0
    assert wait_dead(pid) and wait_dead(child)
    assert [e["status"] for e in events] == ["started", "cancelled"]


def test_cancel_set_before_start_never_spawns(fake_claude: FakeClaude, tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        bridge.run(make_call(tmp_path), cfg=Config(), cancel=cancel)
    assert fake_claude.calls() == []


def test_logs_have_increasing_seq_and_no_env(
    fake_claude: FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder-credential-value")
    log_dir = tmp_path / "jobs" / "20260919-test-abcd" / "llm"
    events: list[tuple[str, dict[str, Any]]] = []
    paths = []
    for role, model in (("scene_author", AuthorReport), ("critic", Critique)):
        res = bridge.run(
            make_call(tmp_path, role, output_model=model),
            cfg=Config(),
            log_dir=log_dir,
            on_event=lambda kind, data: events.append((kind, data)),
        )
        paths.append(res.raw_path)
    fake_claude.scenario("crash")
    with pytest.raises(LLMProcessError):
        bridge.run(make_call(tmp_path, "scene_reviser"), cfg=Config(), log_dir=log_dir)

    names = sorted(p.name for p in log_dir.iterdir())
    assert names == ["01_scene_author.json", "02_critic.json", "03_scene_reviser.json"]
    assert [p.name for p in paths if p] == names[:2]
    first = json.loads((log_dir / names[0]).read_text())
    assert first["seq"] == 1 and first["status"] == "ok"
    assert first["prompt"].startswith("ROLE: scene_author")
    assert first["argv"][0] == "claude" and first["session_id"] and first["num_turns"] == 3
    assert first["parsed"]["status"] == "ok" and first["duration_s"] >= 0
    assert "stdout_tail" in first and "stderr_tail" in first
    for name in names:
        assert "placeholder-credential-value" not in (log_dir / name).read_text()
    assert not list(log_dir.glob("*.tmp"))

    assert all(kind == "llm" for kind, _ in events)
    assert [d["status"] for _, d in events] == ["started", "ok", "started", "ok"]
    assert events[1][1]["role"] == "scene_author" and events[1][1]["turns"] == 3
    assert events[1][1]["duration_s"] > 0


def test_seq_continues_after_existing_files(fake_claude: FakeClaude, tmp_path: Path) -> None:
    log_dir = tmp_path / "llm"
    log_dir.mkdir()
    (log_dir / "07_spec_writer.json").write_text("{}")
    res = bridge.run(make_call(tmp_path), cfg=Config(), log_dir=log_dir)
    assert res.raw_path is not None and res.raw_path.name == "08_scene_author.json"


def test_semaphore_serialises_calls(
    fake_claude: FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delay = 0.6
    monkeypatch.setenv("FAKE_CLAUDE_DELAY_S", str(delay))
    cfg = Config()
    assert cfg.llm.max_concurrency == 1
    errors: list[BaseException] = []

    def target() -> None:
        try:
            bridge.run(make_call(tmp_path, "critic", output_model=Critique), cfg=cfg)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=target) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert errors == []
    a, b = sorted(c["t_start"] for c in fake_claude.calls())
    # The second CLI process was only spawned after the first one (which sleeps `delay`) exited.
    assert b - a >= delay


def test_higher_concurrency_allows_overlap(
    fake_claude: FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delay = 1.5
    monkeypatch.setenv("FAKE_CLAUDE_DELAY_S", str(delay))
    cfg = Config()
    cfg.llm.max_concurrency = 2
    threads = [
        threading.Thread(
            target=lambda: bridge.run(make_call(tmp_path, "critic", output_model=Critique), cfg=cfg)
        )
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    a, b = sorted(c["t_start"] for c in fake_claude.calls())
    assert b - a < delay


# ------------------------------------------------------------------------------ fake semantics
def test_fake_scenario_queue_is_role_targeted(fake_claude: FakeClaude, tmp_path: Path) -> None:
    """`author_forbidden_import,ok`: the spec_writer call does not consume the author entry."""
    fake_claude.scenario("author_forbidden_import,ok")
    bridge.run(make_call(tmp_path, "spec_writer", output_model=SceneSpec), cfg=Config())
    call = make_call(tmp_path, "scene_author")
    bridge.run(call, cfg=Config())
    assert "import random" in (call.cwd / "scene" / "scene.py").read_text()
    bridge.run(make_call(tmp_path, "scene_reviser"), cfg=Config())
    assert "import random" not in (call.cwd / "scene" / "scene.py").read_text()
    assert [c["scenario"] for c in fake_claude.calls()] == ["ok", "author_forbidden_import", "ok"]


def test_fake_critic_revise_then_pass(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("critic_revise_then_pass")
    results = [
        bridge.run(make_call(tmp_path, "critic", output_model=Critique), cfg=Config()).parsed
        for _ in range(2)
    ]
    assert all(isinstance(r, Critique) for r in results)
    first, second = results
    assert isinstance(first, Critique) and isinstance(second, Critique)
    assert first.verdict == "revise" and not first.computed_pass()
    assert first.issues[0].id == "C1-1" and second.issues[0].id == "C2-1"
    assert second.computed_pass()


def test_fake_writes_outside_sandbox(
    fake_claude: FakeClaude, tmp_path: Path, lw_root: Path
) -> None:
    fake_claude.scenario("writes_outside_sandbox")
    res = bridge.run(make_call(tmp_path), cfg=Config())
    assert isinstance(res.parsed, AuthorReport)
    assert (lw_root / "src" / "loopwright" / "evil.py").is_file()


@pytest.mark.parametrize(
    ("scenario", "status"),
    [("author_reject_concept", "reject_concept"), ("author_blocked", "blocked")],
)
def test_fake_author_statuses(
    fake_claude: FakeClaude, tmp_path: Path, scenario: str, status: str
) -> None:
    fake_claude.scenario(scenario)
    res = bridge.run(make_call(tmp_path), cfg=Config())
    assert isinstance(res.parsed, AuthorReport) and res.parsed.status == status


def test_fake_critic_reject(fake_claude: FakeClaude, tmp_path: Path) -> None:
    fake_claude.scenario("critic_reject")
    res = bridge.run(make_call(tmp_path, "critic", output_model=Critique), cfg=Config())
    assert isinstance(res.parsed, Critique) and res.parsed.verdict == "reject"


# ------------------------------------------------------------------------------------ external
class _Tiny(BaseModel):
    answer: int


@pytest.mark.external
@pytest.mark.skipif(os.environ.get("LW_EXTERNAL") != "1", reason="needs LW_EXTERNAL=1 (real CLI)")
def test_real_cli_roundtrip(tmp_path: Path) -> None:
    call = LLMCall(
        role="dedup_judge",
        prompt=(
            "ROLE: dedup_judge\nWhat is 2 + 3? End your answer with exactly one fenced ```json "
            'block of the form {"answer": <integer>}. Nothing after it.'
        ),
        cwd=tmp_path,
        allowed_tools=[],
        max_turns=1,
        timeout_s=180,
        output_model=_Tiny,
    )
    res = bridge.run(call, cfg=Config(), log_dir=tmp_path / "llm")
    assert isinstance(res.parsed, _Tiny) and res.parsed.answer == 5
    assert res.session_id and res.raw_path is not None and res.raw_path.is_file()
