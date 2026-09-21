"""`claude -p` bridge (ARCHITECTURE §10.1, H1/H2; CLAUDE.md "Runtime isolation").

One call = one headless CLI process in its own process group, prompt on stdin, scrubbed
environment (`LW_RUNTIME=1`, no ``ANTHROPIC_*`` credentials), hard timeout, cooperative cancel,
JSON result parsing, output-contract validation with a single ``--resume`` retry, usage-limit
detection and a per-call log file under ``jobs/<id>/llm/``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError

from loopwright.config import Config
from loopwright.errors import ContractError, JobCancelled, LoopwrightError, QuotaExceeded
from loopwright.paths import find_root

log = logging.getLogger(__name__)

Role = Literal[
    "spec_writer",
    "scene_author",
    "scene_reviser",
    "critic",
    "dedup_judge",
    "metadata_writer",
    "ideator",
]

SCRUBBED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
POLL_S = 0.2
KILL_GRACE_S = 5.0
TAIL_CHARS = 20_000


class LLMTimeout(LoopwrightError):
    """The CLI exceeded the call's hard timeout; its process group was killed."""


class LLMTurnsExhausted(LoopwrightError):
    """The model hit ``--max-turns`` before giving its final answer (D-041).

    Recoverable by design: the role may already have written its real output (a spec, a scene) to
    disk and only lost the closing JSON block, so a stage that can verify its own output on disk
    should accept it instead of failing the job.
    """


class LLMProcessError(LoopwrightError):
    """The CLI failed (non-zero exit, error result, unparseable output) for a non-quota reason."""


@dataclass
class LLMCall:
    role: Role
    prompt: str
    cwd: Path
    allowed_tools: list[str]
    max_turns: int
    timeout_s: int
    output_model: type[BaseModel] | None
    resume_session: str | None = None
    job_id: str | None = None


@dataclass
class LLMResult:
    role: Role
    parsed: BaseModel | None
    text: str
    session_id: str | None
    num_turns: int
    duration_s: float
    cost_usd: float | None
    raw_path: Path | None
    retried: bool


# ------------------------------------------------------------------------------ argv and env
def build_argv(call: LLMCall, cfg: Config) -> list[str]:
    """CLI arguments. The prompt is NOT here: it goes on stdin (D-002).

    Tool-less roles get ``--tools ""`` (CLI help: 'Use "" to disable all tools'); an empty
    ``--allowedTools`` would only mean "nothing pre-approved", not "no tools".
    """
    argv = [
        cfg.llm.command,
        "-p",
        "--output-format",
        "json",
        "--model",
        cfg.llm.model,
        "--max-turns",
        str(call.max_turns),
    ]
    if call.allowed_tools:
        argv += ["--allowedTools", *call.allowed_tools]
    else:
        argv += ["--tools", ""]
    if call.resume_session:
        argv += ["--resume", call.resume_session]
    return argv


_warned_credentials = False


def build_env(parent: Mapping[str, str]) -> dict[str, str]:
    """Child environment: parent minus API credentials, plus LW_RUNTIME / LW_ROOT / venv PATH."""
    global _warned_credentials
    env = {k: v for k, v in parent.items() if k not in SCRUBBED_ENV}
    present = [k for k in SCRUBBED_ENV if k in parent]
    if present and not _warned_credentials:
        _warned_credentials = True
        log.warning(
            "%s set in the environment; stripped for runtime LLM calls "
            "(subscription auth only, H2)",
            ", ".join(present),
        )
    env["LW_RUNTIME"] = "1"
    env["LW_ROOT"] = parent.get("LW_ROOT") or str(find_root())
    bin_dir = str(Path(sys.executable).parent)
    env["PATH"] = bin_dir + os.pathsep + parent.get("PATH", os.defpath)
    return env


# ----------------------------------------------------------------------------- text parsing
_FENCE_RE = re.compile(r"```[ \t]*json[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_last_json_block(text: str) -> str | None:
    """The last fenced ```json block; else the whole text when it is a bare JSON object."""
    blocks = _FENCE_RE.findall(text)
    if blocks:
        return str(blocks[-1]).strip()
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            json.loads(stripped)
        except ValueError:
            return None
        return stripped
    return None


# All usage-limit / rate-limit wordings in one table (one test per entry in tests/llm).
QUOTA_PATTERNS: tuple[str, ...] = (
    r"usage limit",
    r"hit your (session|usage|weekly) limit",
    r"rate limit",
    r"limit reached",
    r"quota",
    r"overloaded",
    r"\b429\b",
)
_QUOTA_RE = re.compile("|".join(f"(?:{p})" for p in QUOTA_PATTERNS), re.IGNORECASE)
_RESET_EPOCH_RE = re.compile(r"\|\s*(\d{9,13})\b")
_RESET_CLOCK_RE = re.compile(
    r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?(?:\s*\(([A-Za-z_]+/[A-Za-z_/+-]+)\))?",
    re.IGNORECASE,
)


def _retry_after(text: str, now: float) -> float | None:
    m = _RESET_EPOCH_RE.search(text)
    if m:
        ts = float(m.group(1))
        if ts > 1e11:  # milliseconds
            ts /= 1000.0
        return max(0.0, ts - now)
    m = _RESET_CLOCK_RE.search(text)
    if not m:
        return None
    hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()
    if ampm:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ampm == "pm" else 0)
    if hour > 23 or minute > 59:
        return None
    tz = None
    if m.group(4):
        with contextlib.suppress(Exception):
            tz = ZoneInfo(m.group(4))
    current = datetime.fromtimestamp(now, tz) if tz else datetime.fromtimestamp(now)
    target = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= current:
        target += timedelta(days=1)
    return (target - current).total_seconds()


def detect_quota(
    text: str, returncode: int, *, now: float | None = None
) -> tuple[bool, float | None]:
    """(is_quota, retry_after_s). Only failed calls count: pass a non-zero `returncode` for a
    non-zero exit or for an ``is_error`` result; a successful answer mentioning "quota" is not one.
    """
    if returncode == 0 or not _QUOTA_RE.search(text):
        return False, None
    return True, _retry_after(text, time.time() if now is None else now)


def _parse_cli_json(stdout: str) -> dict[str, Any] | None:
    """The CLI result object, tolerating noise lines around it (and the verbose array form)."""

    def pick(obj: Any) -> dict[str, Any] | None:
        if isinstance(obj, dict) and ("result" in obj or obj.get("type") == "result"):
            return obj
        if isinstance(obj, list):
            for item in reversed(obj):
                if isinstance(item, dict) and item.get("type") == "result":
                    return item
        return None

    text = stdout.strip()
    if not text:
        return None
    with contextlib.suppress(ValueError):
        found = pick(json.loads(text))
        if found is not None:
            return found
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line[:1] in ("{", "["):
            with contextlib.suppress(ValueError):
                found = pick(json.loads(line))
                if found is not None:
                    return found
    decoder = json.JSONDecoder()
    for m in re.finditer(r"[{\[]", text):
        with contextlib.suppress(ValueError):
            found = pick(decoder.raw_decode(text, m.start())[0])
            if found is not None:
                return found
    return None


# ------------------------------------------------------------------------------ concurrency
_sem_lock = threading.Lock()
_semaphores: dict[int, threading.BoundedSemaphore] = {}
_log_lock = threading.Lock()


def _semaphore(n: int) -> threading.BoundedSemaphore:
    n = max(1, int(n))
    with _sem_lock:
        if n not in _semaphores:
            _semaphores[n] = threading.BoundedSemaphore(n)
        return _semaphores[n]


# ------------------------------------------------------------------------------ process run
@dataclass
class _Proc:
    returncode: int | None
    stdout: str
    stderr: str
    duration_s: float
    outcome: Literal["exited", "timeout", "cancelled"]


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """SIGTERM the whole process group, SIGKILL whatever is left after the grace period."""
    pgid = proc.pid  # start_new_session=True → the child is its own group leader
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + KILL_GRACE_S
    while time.monotonic() < deadline:
        proc.poll()  # reap the leader so it does not linger as a zombie keeping the group "alive"
        if proc.returncode is not None and not _group_alive(pgid):
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)


def _feed_stdin(pipe: IO[bytes], data: bytes) -> None:
    with contextlib.suppress(BrokenPipeError, OSError, ValueError):
        pipe.write(data)
    with contextlib.suppress(BrokenPipeError, OSError, ValueError):
        pipe.close()


def _read_back(fh: IO[bytes]) -> str:
    fh.seek(0)
    return fh.read().decode("utf-8", errors="replace")


def _run_process(
    argv: list[str],
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
    cancel: threading.Event | None,
) -> _Proc:
    exe = shutil.which(argv[0], path=env.get("PATH"))
    if exe is None:
        raise LLMProcessError(f"LLM command {argv[0]!r} not found on PATH")
    t0 = time.monotonic()
    # stdout/stderr go to temp files, not pipes: no reader threads, no deadlock on large output,
    # and a surviving grandchild holding the write end can never block us.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [exe, *argv[1:]],
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        assert proc.stdin is not None
        feeder = threading.Thread(
            target=_feed_stdin, args=(proc.stdin, prompt.encode("utf-8")), daemon=True
        )
        feeder.start()
        outcome: Literal["exited", "timeout", "cancelled"] = "exited"
        try:
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    outcome = "cancelled"
                    break
                if time.monotonic() - t0 > timeout_s:
                    outcome = "timeout"
                    break
                time.sleep(POLL_S)
        finally:
            # Also on KeyboardInterrupt / unexpected errors: never leave the CLI running.
            if proc.poll() is None or outcome != "exited":
                _kill_group(proc)
        feeder.join(timeout=1)
        return _Proc(
            returncode=proc.returncode,
            stdout=_read_back(out),
            stderr=_read_back(err),
            duration_s=time.monotonic() - t0,
            outcome=outcome,
        )


# ---------------------------------------------------------------------------------- logging
def _write_log(log_dir: Path | None, role: str, record: dict[str, Any]) -> Path | None:
    if log_dir is None:
        return None
    with _log_lock:
        log_dir.mkdir(parents=True, exist_ok=True)
        seqs = [int(m.group(1)) for p in log_dir.iterdir() if (m := re.match(r"(\d+)_", p.name))]
        seq = max(seqs, default=0) + 1
        path = log_dir / f"{seq:02d}_{role}.json"
        record = {"seq": seq, **record}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n")
        tmp.replace(path)
    return path


def _tail(text: str) -> str:
    return text if len(text) <= TAIL_CHARS else text[-TAIL_CHARS:]


# -------------------------------------------------------------------------------- attempts
@dataclass
class _Attempt:
    text: str = ""
    session_id: str | None = None
    num_turns: int = 0
    cost_usd: float | None = None
    duration_s: float = 0.0
    parsed: BaseModel | None = None
    contract_error: str | None = None
    raw_path: Path | None = None


def _validate(text: str, model: type[BaseModel]) -> tuple[BaseModel | None, str | None]:
    block = extract_last_json_block(text)
    if block is None:
        return None, "no fenced ```json block found in the answer"
    try:
        data = json.loads(block)
    except ValueError as exc:
        return None, f"the json block is not valid JSON: {exc}"
    try:
        return model.model_validate(data), None
    except ValidationError as exc:
        lines = [
            f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()
        ]
        return None, f"{model.__name__} validation failed: " + "; ".join(lines)


def _attempt(
    call: LLMCall,
    prompt: str,
    session: str | None,
    cfg: Config,
    cancel: threading.Event | None,
    log_dir: Path | None,
    is_retry: bool,
) -> _Attempt:
    """One CLI process. Always writes a log file; raises for everything except contract errors."""
    this = LLMCall(**{**call.__dict__, "prompt": prompt, "resume_session": session})
    argv = build_argv(this, cfg)
    record: dict[str, Any] = {
        "role": call.role,
        "job_id": call.job_id,
        "argv": argv,
        "cwd": str(call.cwd),
        "prompt": prompt,
        "is_contract_retry": is_retry,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    att = _Attempt()

    def finish(status: str, error: str | None = None) -> None:
        record.update(
            status=status,
            error=error,
            session_id=att.session_id,
            num_turns=att.num_turns,
            cost_usd=att.cost_usd,
            duration_s=round(att.duration_s, 3),
            result_text=att.text,
            parsed=att.parsed.model_dump(mode="json") if att.parsed is not None else None,
        )
        att.raw_path = _write_log(log_dir, call.role, record)

    try:
        proc = _run_process(argv, prompt, call.cwd, build_env(os.environ), call.timeout_s, cancel)
    except LLMProcessError as exc:
        finish("error", str(exc))
        raise
    att.duration_s = proc.duration_s
    record.update(
        returncode=proc.returncode,
        stdout_tail=_tail(proc.stdout),
        stderr_tail=_tail(proc.stderr),
    )
    if proc.outcome == "cancelled":
        finish("cancelled")
        raise JobCancelled(f"{call.role}: cancelled; claude process group killed")
    if proc.outcome == "timeout":
        finish("timeout")
        raise LLMTimeout(f"{call.role}: no result after {call.timeout_s} s; process group killed")

    obj = _parse_cli_json(proc.stdout)
    if obj is not None:
        att.text = str(obj.get("result") or "")
        att.session_id = obj.get("session_id") or session
        att.num_turns = int(obj.get("num_turns") or 0)
        cost = obj.get("total_cost_usd")
        att.cost_usd = float(cost) if isinstance(cost, int | float) else None
    rc = proc.returncode or 0
    is_error = bool(obj and obj.get("is_error"))
    if rc != 0 or is_error:
        blob = "\n".join(s for s in (att.text, proc.stdout, proc.stderr) if s)
        quota, retry_after = detect_quota(blob, rc or 1)
        detail = (att.text or proc.stderr or proc.stdout).strip()[-600:]
        if quota:
            finish("quota", detail)
            raise QuotaExceeded(f"{call.role}: {detail}", retry_after_s=retry_after)
        subtype = obj.get("subtype") if obj else None
        if subtype == "error_max_turns":
            finish("turns_exhausted", detail)
            raise LLMTurnsExhausted(
                f"{call.role}: ran out of turns (max_turns={call.max_turns}) before answering"
            )
        finish("error", detail)
        raise LLMProcessError(
            f"{call.role}: claude failed (exit {rc}, subtype {subtype}): {detail}"
        )
    if obj is None:
        finish("error", "stdout is not a CLI JSON result")
        raise LLMProcessError(
            f"{call.role}: could not parse CLI output as JSON: {proc.stdout.strip()[-300:]!r}"
        )

    if call.output_model is not None:
        att.parsed, att.contract_error = _validate(att.text, call.output_model)
    finish("ok" if att.contract_error is None else "contract_error", att.contract_error)
    return att


RETRY_PROMPT = """Your previous answer did not satisfy the output contract.

Problem: {error}

Do not redo the work and do not change any files. Reply with exactly one fenced ```json block \
that satisfies the contract ({model}) and nothing after it."""


def run(
    call: LLMCall,
    *,
    cfg: Config,
    cancel: threading.Event | None = None,
    log_dir: Path | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> LLMResult:
    """Run one role call. See the module docstring; raises QuotaExceeded, ContractError,
    LLMTimeout, JobCancelled, LLMProcessError."""

    def event(status: str, **extra: Any) -> None:
        if on_event is not None:
            on_event("llm", {"role": call.role, "job_id": call.job_id, "status": status, **extra})

    t0 = time.monotonic()
    sem = _semaphore(cfg.llm.max_concurrency)
    while not sem.acquire(timeout=POLL_S):
        if cancel is not None and cancel.is_set():
            raise JobCancelled(f"{call.role}: cancelled while waiting for an LLM slot")
    status = "error"
    turns = 0
    retried = False
    try:
        if cancel is not None and cancel.is_set():
            status = "cancelled"
            raise JobCancelled(f"{call.role}: cancelled before start")
        event("started", turns=0, duration_s=0.0)
        try:
            att = _attempt(call, call.prompt, call.resume_session, cfg, cancel, log_dir, False)
            turns = att.num_turns
            if att.contract_error is not None:
                if att.session_id is None:
                    status = "contract_error"
                    raise ContractError(
                        f"{call.role}: {att.contract_error} (no session id to resume for a retry)"
                    )
                retried = True
                first_error = att.contract_error
                model_name = call.output_model.__name__ if call.output_model else "json"
                att = _attempt(
                    call,
                    RETRY_PROMPT.format(error=first_error, model=model_name),
                    att.session_id,
                    cfg,
                    cancel,
                    log_dir,
                    True,
                )
                turns += att.num_turns
                if att.contract_error is not None:
                    status = "contract_error"
                    raise ContractError(
                        f"{call.role}: output contract not met after one retry: "
                        f"{att.contract_error} (first attempt: {first_error})"
                    )
        except QuotaExceeded:
            status = "quota"
            raise
        except LLMTimeout:
            status = "timeout"
            raise
        except JobCancelled:
            status = "cancelled"
            raise
        status = "ok"
        return LLMResult(
            role=call.role,
            parsed=att.parsed,
            text=att.text,
            session_id=att.session_id,
            num_turns=turns,
            duration_s=time.monotonic() - t0,
            cost_usd=att.cost_usd,
            raw_path=att.raw_path,
            retried=retried,
        )
    finally:
        sem.release()
        event(status, turns=turns, duration_s=round(time.monotonic() - t0, 3), retried=retried)


__all__ = [
    "QUOTA_PATTERNS",
    "LLMCall",
    "LLMProcessError",
    "LLMResult",
    "LLMTimeout",
    "LLMTurnsExhausted",
    "Role",
    "build_argv",
    "build_env",
    "detect_quota",
    "extract_last_json_block",
    "run",
]
