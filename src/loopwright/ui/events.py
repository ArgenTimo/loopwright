"""Server-Sent Events for the local UI (ARCHITECTURE §21.3).

The pipeline writes every event to the SQLite ``events`` table (``RunContext.emit``), so the UI
stream is a tail of that table for one job: replay from ``Last-Event-ID`` (or the last
``REPLAY_LIMIT`` events), then live.

SQLite has no change notification, so the generator **polls** ``events(job_id, after_seq)`` every
``poll_s`` (250 ms by default). The query is indexed on ``(job_id, seq)`` and returns nothing most
of the time; that is cheap enough for a single local user and keeps the UI free of progress
polling — every state change, progress tick, artifact and error arrives through this stream.

Wire format per event::

    id: <events.seq>
    event: <kind>            # state | progress | artifact | render_progress | llm | error | quota
    data: {...}              # one line of JSON

plus a ``: keep-alive`` comment every ``keepalive_s`` of silence so proxies and browsers keep the
connection. The stream ends when the client disconnects or, once the job reaches a terminal state,
``grace_s`` after the final ``state`` event.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from starlette.requests import Request
from starlette.responses import StreamingResponse

from loopwright.pipeline.db import Database, EventRow
from loopwright.pipeline.states import TERMINAL, JobState

#: event kinds the UI understands (§21.3); unknown kinds are still forwarded
KINDS = ("state", "progress", "artifact", "render_progress", "llm", "error", "quota")
REPLAY_LIMIT = 200
POLL_S = 0.25
KEEPALIVE_S = 15.0
GRACE_S = 0.5

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def event_data(row: EventRow) -> dict[str, Any]:
    """JSON payload of one event. ``state`` carries from/to; everything else carries its detail."""
    if row.kind == "state":
        return {
            "seq": row.seq,
            "ts": row.ts,
            "from": row.from_state,
            "to": row.to_state,
            "detail": row.detail,
        }
    return {"seq": row.seq, "ts": row.ts, **row.detail}


def format_event(row: EventRow) -> str:
    payload = json.dumps(event_data(row), ensure_ascii=False, default=str)
    return f"id: {row.seq}\nevent: {row.kind}\ndata: {payload}\n\n"


def parse_last_event_id(request: Request, query_value: str | None = None) -> int | None:
    """``Last-Event-ID`` header (browser reconnect) or ``?last_event_id=`` (manual reconnect)."""
    raw = request.headers.get("last-event-id") or query_value
    try:
        return max(0, int(str(raw)))
    except (TypeError, ValueError):
        return None


def start_seq(db: Database, job_id: str, last_event_id: int | None) -> int:
    """Where the replay starts: after ``last_event_id``, else before the last ``REPLAY_LIMIT``."""
    if last_event_id is not None:
        return last_event_id
    rows = db.events(job_id)
    return 0 if len(rows) <= REPLAY_LIMIT else rows[-REPLAY_LIMIT].seq - 1


async def event_generator(
    request: Request,
    db: Database,
    job_id: str,
    after_seq: int,
    *,
    poll_s: float | None = None,
    keepalive_s: float | None = None,
    grace_s: float | None = None,
) -> AsyncIterator[str]:
    # resolved at call time so tests can turn the intervals down on the module
    poll_s = POLL_S if poll_s is None else poll_s
    keepalive_s = KEEPALIVE_S if keepalive_s is None else keepalive_s
    grace_s = GRACE_S if grace_s is None else grace_s
    last = after_seq
    quiet_since = time.monotonic()
    closing_at: float | None = None
    job = db.get_job(job_id)
    if job is not None and job.state in TERMINAL:
        # already finished before the client connected: replay, then close
        closing_at = time.monotonic() + grace_s
    while True:
        if await request.is_disconnected():
            return
        rows = db.events(job_id, after_seq=last)
        for row in rows:
            yield format_event(row)
            last = row.seq
            if row.kind == "state" and _is_terminal(row.to_state):
                closing_at = time.monotonic() + grace_s
        now = time.monotonic()
        if rows:
            quiet_since = now
        elif now - quiet_since >= keepalive_s:
            yield ": keep-alive\n\n"
            quiet_since = now
        if closing_at is not None and now >= closing_at:
            return
        await asyncio.sleep(poll_s)


def _is_terminal(state: str | None) -> bool:
    try:
        return JobState(str(state)) in TERMINAL
    except ValueError:
        return False


def sse_response(
    request: Request,
    db: Database,
    job_id: str,
    *,
    last_event_id: int | None = None,
    poll_s: float | None = None,
    keepalive_s: float | None = None,
    grace_s: float | None = None,
) -> StreamingResponse:
    gen = event_generator(
        request,
        db,
        job_id,
        start_seq(db, job_id, last_event_id),
        poll_s=poll_s,
        keepalive_s=keepalive_s,
        grace_s=grace_s,
    )
    return StreamingResponse(gen, media_type="text/event-stream", headers=dict(SSE_HEADERS))


__all__ = [
    "GRACE_S",
    "KEEPALIVE_S",
    "KINDS",
    "POLL_S",
    "REPLAY_LIMIT",
    "event_data",
    "event_generator",
    "format_event",
    "parse_last_event_id",
    "sse_response",
    "start_seq",
]
