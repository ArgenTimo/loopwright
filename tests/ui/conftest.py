"""UI test fixtures: a real FastAPI app over a tmp LW_ROOT, the fake `claude` CLI and the light
stand-ins for the render-heavy steps. ``tests/pipeline/conftest.py`` already builds that root
(``pipeline_root``, ``fake_claude``, ``pipe``, ``fast_heavy``); they are re-exported here so the
UI suite runs on exactly the same fakes as the pipeline suite.

The worker is real — a background thread running the real pipeline runner against the fake CLI —
because what M8 must prove (queueing, cancellation, the event stream) only exists there. Timings
are turned down so the fast tier stays fast.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from tests.pipeline import conftest as pipeline_fixtures

from loopwright.paths import Paths, get_paths
from loopwright.pipeline.db import JobRow
from loopwright.ui import events as sse
from loopwright.ui.app import create_app
from loopwright.ui.worker import PipelineWorker

# the pipeline suite's root, fake CLI and cheap stand-ins, re-exported as fixtures of this package
# (assignment, not `from ... import`: the names are also fixture *arguments* below)
Pipe = pipeline_fixtures.Pipe
pipeline_root = pipeline_fixtures.pipeline_root
fake_claude = pipeline_fixtures.fake_claude
pipe = pipeline_fixtures.pipe
fast_heavy = pipeline_fixtures.fast_heavy


def wait_for(predicate: Any, timeout_s: float = 30.0, interval_s: float = 0.02) -> Any:
    """Poll ``predicate`` until it returns something truthy; None on timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval_s)
    return None


@dataclass
class UI:
    """Thin helper around the app: the API plus the waits the tests need.

    Plain requests go through ``TestClient`` (fast, in-process). The SSE stream cannot: the test
    client runs the ASGI app to completion before it hands the response back, so reading an open
    stream through it deadlocks. ``stream()`` therefore starts a real uvicorn server on
    127.0.0.1 (the first time it is used) and reads the socket — which is also what the browser
    does, including the disconnect that must end the generator.
    """

    client: TestClient
    pipe: Pipe
    worker: PipelineWorker
    paths: Paths
    app: Any
    _server: Any = None
    _thread: Any = None

    # -- HTTP ---------------------------------------------------------------------------------
    def create(self, prompt: str = "night shift in an orbital observatory", **body: Any) -> str:
        r = self.client.post("/api/jobs", json={"prompt": prompt, **body})
        assert r.status_code == 201, r.text
        return str(r.json()["id"])

    def job(self, job_id: str) -> dict[str, Any]:
        r = self.client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200, r.text
        return dict(r.json())

    def jobs(self) -> list[dict[str, Any]]:
        r = self.client.get("/api/jobs")
        assert r.status_code == 200, r.text
        return list(r.json())

    # -- waits --------------------------------------------------------------------------------
    def row(self, job_id: str) -> JobRow:
        job = self.pipe.db.get_job(job_id)
        assert job is not None, f"job {job_id} disappeared"
        return job

    def wait_state(self, job_id: str, *states: str, timeout_s: float = 60.0) -> str:
        wanted = set(states)
        got = wait_for(lambda: str(self.row(job_id).state) in wanted or None, timeout_s)
        if not got:
            raise AssertionError(
                f"{job_id} never reached {sorted(wanted)}; now {self.row(job_id).state}, "
                f"history {self.pipe.states(job_id)}"
            )
        return str(self.row(job_id).state)

    def wait_file(self, job_id: str, rel: str, timeout_s: float = 60.0) -> Path:
        path = self.pipe.job_dir(job_id) / rel
        assert wait_for(lambda: path.is_file() or None, timeout_s), f"{rel} never appeared"
        return path

    def wait_idle(self, timeout_s: float = 60.0) -> None:
        assert wait_for(
            lambda: (self.worker.active_job_id() is None and not self.worker.pending()) or None,
            timeout_s,
        ), "worker never went idle"

    # -- a real server, for the SSE stream -----------------------------------------------------
    def base_url(self) -> str:
        """Start (once) a uvicorn server on 127.0.0.1 with an ephemeral port; return its URL."""
        if self._server is None:
            import uvicorn

            config = uvicorn.Config(
                self.app, host="127.0.0.1", port=0, log_level="warning", lifespan="off"
            )
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, name="lw-ui-test-server", daemon=True)
            thread.start()
            assert wait_for(lambda: server.started or None, 30), "uvicorn did not start"
            self._server, self._thread = server, thread
        host, port = self._server.servers[0].sockets[0].getsockname()[:2]
        return f"http://{host}:{port}"

    def close_server(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
            self._thread.join(15)
            self._server = self._thread = None

    def stream(
        self,
        job_id: str,
        stop: Any,
        *,
        last_event_id: int | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 120.0,
    ) -> list[dict[str, Any]]:
        """Read the job's event stream until ``stop(event, events)`` is true (or it closes).

        The keep-alive interval is turned right down (see the ``ui`` fixture), so even a silent
        stream wakes this loop regularly and the deadline is enforced instead of hanging.
        """
        url = f"{self.base_url()}/api/jobs/{job_id}/events"
        if last_event_id is not None:
            url += f"?last_event_id={last_event_id}"
        events: list[dict[str, Any]] = []
        deadline = time.monotonic() + timeout_s
        with (
            httpx.Client(timeout=httpx.Timeout(30.0)) as client,
            client.stream("GET", url, headers=headers or {}) as r,
        ):
            assert r.status_code == 200, r.read()
            assert r.headers["content-type"].startswith("text/event-stream")
            fields: dict[str, str] = {}
            for line in r.iter_lines():
                if time.monotonic() > deadline:
                    raise AssertionError(f"stream deadline; got {[e['event'] for e in events]}")
                if line.startswith(":"):
                    continue
                if line.strip():
                    key, _, value = line.partition(":")
                    fields[key.strip()] = value.strip()
                    continue
                if not fields:
                    continue
                events.append(
                    {
                        "id": int(fields.get("id", 0)),
                        "event": fields.get("event", ""),
                        "data": json.loads(fields.get("data", "{}")),
                    }
                )
                fields = {}
                if stop(events[-1], events):
                    break
        return events

    def raw_stream(self, job_id: str, stop_after: Any, timeout_s: float = 20.0) -> list[str]:
        """Raw SSE lines (comments included), for the keep-alive test."""
        lines: list[str] = []
        deadline = time.monotonic() + timeout_s
        with (
            httpx.Client(timeout=httpx.Timeout(timeout_s)) as client,
            client.stream("GET", f"{self.base_url()}/api/jobs/{job_id}/events") as r,
        ):
            for line in r.iter_lines():
                lines.append(line)
                if stop_after(line) or time.monotonic() > deadline:
                    break
        return lines


@pytest.fixture
def ui(pipe: Pipe, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[UI]:
    """App + started worker + TestClient over the isolated pipeline root."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))  # capabilities: no YouTube token unless a test adds one
    monkeypatch.delenv(pipe.cfg.freesound.api_key_env, raising=False)
    monkeypatch.setattr(sse, "KEEPALIVE_S", 0.25)  # tests must never block on a quiet stream
    paths = get_paths()
    worker = PipelineWorker(pipe.db, pipe.cfg, paths, tick_s=0.1, stop_wait_s=25.0)
    app = create_app(
        db=pipe.db, cfg=pipe.cfg, paths=paths, worker=worker, static_dir=tmp_path / "static"
    )
    helper: UI | None = None
    try:
        with TestClient(app) as client:
            helper = UI(client, pipe, worker, paths, app)
            yield helper
    finally:
        if helper is not None:
            helper.close_server()
        worker.shutdown(timeout=20)


@pytest.fixture
def render_stage(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Register a stand-in RENDERING stage, so UI tests never pay for a real 4K render (M6's own
    tests cover ``stages/render.py``).

    It behaves like the real one has to: it writes ``render/final.mp4.part`` first, emits
    ``render_progress`` events, honours the cancel token between frames and only renames the
    part file into place when it finished. ``steps``/``step_s`` make it long enough to cancel.
    """
    from loopwright.pipeline import stages
    from loopwright.pipeline.stages.common import Outcome
    from loopwright.pipeline.states import JobState

    def install(*, steps: int = 2, step_s: float = 0.0) -> dict[str, Any]:
        seen: dict[str, Any] = {"runs": 0, "cancelled": 0}

        def run(ctx: Any) -> Outcome:
            seen["runs"] += 1
            hours = int(ctx.job().flags.get("render_hours") or 8)
            part = ctx.job_dir / "render" / "final.mp4.part"
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(b"")
            try:
                for i in range(steps):
                    ctx.check_cancel()
                    part.write_bytes(b"fake final mp4 " * (i + 1))
                    ctx.emit(
                        "render_progress", phase="frames", current=i + 1, total=steps, eta_s=0.0
                    )
                    if step_s:
                        time.sleep(step_s)
                ctx.check_cancel()
            except BaseException:
                seen["cancelled"] += 1
                raise
            ctx.emit("render_progress", phase="mux", current=1, total=1, eta_s=0.0)
            part.replace(part.with_suffix(""))  # atomic: .part -> final.mp4
            ctx.artifact("render/final.mp4")
            return Outcome(JobState.PACKAGED, detail={"hours": hours})

        monkeypatch.setitem(stages.STAGES, JobState.RENDERING, run)
        return seen

    return install
