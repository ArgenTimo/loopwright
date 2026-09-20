"""SQLite persistence: jobs, events, registry, quota (ARCHITECTURE §11.1, §13, §14.3).

One ``Database`` per process; connections are per-thread (SQLite WAL mode). All timestamps are
UTC ISO-8601 strings.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loopwright.paths import get_paths
from loopwright.pipeline.states import JobState

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    slug        TEXT NOT NULL,
    title       TEXT,
    state       TEXT NOT NULL,
    purpose     TEXT,
    prompt      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    flags       TEXT NOT NULL DEFAULT '{}',
    publish_at  TEXT,
    video_id    TEXT,
    error       TEXT
);
CREATE TABLE IF NOT EXISTS events (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL,
    ts          TEXT NOT NULL,
    kind        TEXT NOT NULL,
    from_state  TEXT,
    to_state    TEXT,
    detail_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS events_job ON events(job_id, seq);
CREATE TABLE IF NOT EXISTS registry (
    slug         TEXT PRIMARY KEY,
    job_id       TEXT,
    dedup_text   TEXT NOT NULL,
    embedding    BLOB,
    status       TEXT NOT NULL,
    published_at TEXT,
    video_id     TEXT,
    tuple_key    TEXT
);
CREATE TABLE IF NOT EXISTS quota (day TEXT PRIMARY KEY, units INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS assets_pending (
    asset_id    TEXT PRIMARY KEY,
    job_id      TEXT,
    status      TEXT NOT NULL,
    added_at    TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class JobRow:
    id: str
    slug: str
    title: str | None
    state: JobState
    purpose: str | None
    prompt: str
    created_at: str
    updated_at: str
    flags: dict[str, Any] = field(default_factory=dict)
    publish_at: str | None = None
    video_id: str | None = None
    error: str | None = None

    @classmethod
    def from_row(cls, r: sqlite3.Row) -> JobRow:
        return cls(
            id=r["id"],
            slug=r["slug"],
            title=r["title"],
            state=JobState(r["state"]),
            purpose=r["purpose"],
            prompt=r["prompt"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            flags=json.loads(r["flags"] or "{}"),
            publish_at=r["publish_at"],
            video_id=r["video_id"],
            error=r["error"],
        )

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["state"] = str(self.state)
        return d


@dataclass
class EventRow:
    seq: int
    job_id: str
    ts: str
    kind: str
    from_state: str | None
    to_state: str | None
    detail: dict[str, Any]

    @classmethod
    def from_row(cls, r: sqlite3.Row) -> EventRow:
        return cls(
            seq=r["seq"],
            job_id=r["job_id"],
            ts=r["ts"],
            kind=r["kind"],
            from_state=r["from_state"],
            to_state=r["to_state"],
            detail=json.loads(r["detail_json"] or "{}"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "job_id": self.job_id,
            "ts": self.ts,
            "kind": self.kind,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "detail": self.detail,
        }


@dataclass
class RegistryRow:
    slug: str
    job_id: str | None
    dedup_text: str
    embedding: bytes | None
    embedder: str | None
    status: str
    published_at: str | None
    video_id: str | None
    tuple_key: str | None
    job_state: str | None = None  # state of the owning job, when it still exists

    @classmethod
    def from_row(cls, r: sqlite3.Row) -> RegistryRow:
        keys = r.keys()
        return cls(
            slug=r["slug"],
            job_id=r["job_id"],
            dedup_text=r["dedup_text"],
            embedding=r["embedding"],
            embedder=r["embedder"],
            status=r["status"],
            published_at=r["published_at"],
            video_id=r["video_id"],
            tuple_key=r["tuple_key"],
            job_state=r["job_state"] if "job_state" in keys else None,
        )


class Database:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else get_paths().db
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_lock = threading.Lock()
        self._initialized = False
        self.init_schema()

    # -- connections ---------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                self.path, timeout=30, isolation_level=None, check_same_thread=False
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")

    def init_schema(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            conn = self._conn()
            conn.executescript(SCHEMA)
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self._migrate_registry(conn)
            self._initialized = True

    @staticmethod
    def _migrate_registry(conn: sqlite3.Connection) -> None:
        """Additive M5 columns on ``registry`` (older databases were created without them)."""
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(registry)").fetchall()}
        for name in ("embedder", "created_at"):
            if name not in cols:
                try:
                    conn.execute(f"ALTER TABLE registry ADD COLUMN {name} TEXT")
                except sqlite3.OperationalError as e:  # another process added it first
                    if "duplicate column" not in str(e).lower():
                        raise
        conn.execute("CREATE INDEX IF NOT EXISTS registry_tuple ON registry(tuple_key)")
        conn.execute("CREATE INDEX IF NOT EXISTS registry_job ON registry(job_id)")

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # -- jobs ------------------------------------------------------------------------------
    def insert_job(self, job: JobRow) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO jobs(id, slug, title, state, purpose, prompt, created_at, updated_at,"
                " flags, publish_at, video_id, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job.id,
                    job.slug,
                    job.title,
                    str(job.state),
                    job.purpose,
                    job.prompt,
                    job.created_at,
                    job.updated_at,
                    json.dumps(job.flags),
                    job.publish_at,
                    job.video_id,
                    job.error,
                ),
            )
            self._append_event(c, job.id, "state", None, str(job.state), {"detail": "created"})

    def get_job(self, job_id: str) -> JobRow | None:
        r = self._conn().execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return JobRow.from_row(r) if r else None

    def find_job(self, ref: str) -> JobRow | None:
        """Look a job up by exact id, then by unique id prefix or slug."""
        job = self.get_job(ref)
        if job:
            return job
        rows = (
            self._conn()
            .execute(
                "SELECT * FROM jobs WHERE id LIKE ? OR slug = ? ORDER BY created_at DESC",
                (f"{ref}%", ref),
            )
            .fetchall()
        )
        if len(rows) == 1 or (rows and all(r["slug"] == ref for r in rows)):
            return JobRow.from_row(rows[0])
        return None

    def list_jobs(
        self, states: set[JobState] | None = None, limit: int | None = None
    ) -> list[JobRow]:
        q = "SELECT * FROM jobs"
        params: list[Any] = []
        if states:
            q += " WHERE state IN ({})".format(",".join("?" * len(states)))
            params += [str(s) for s in states]
        q += " ORDER BY created_at DESC, id DESC"
        if limit:
            q += " LIMIT ?"
            params.append(limit)
        return [JobRow.from_row(r) for r in self._conn().execute(q, params).fetchall()]

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        if "flags" in fields and not isinstance(fields["flags"], str):
            fields["flags"] = json.dumps(fields["flags"])
        if "state" in fields:
            fields["state"] = str(fields["state"])
        fields.setdefault("updated_at", utcnow())  # an explicit value wins (backfills, imports)
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE jobs SET {sets} WHERE id = ?", (*fields.values(), job_id))

    def set_flags(self, job_id: str, **flags: Any) -> dict[str, Any]:
        with self.tx() as c:
            r = c.execute("SELECT flags FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if r is None:
                raise KeyError(job_id)
            cur: dict[str, Any] = json.loads(r["flags"] or "{}")
            for k, v in flags.items():
                if v is None:
                    cur.pop(k, None)
                else:
                    cur[k] = v
            c.execute(
                "UPDATE jobs SET flags = ?, updated_at = ? WHERE id = ?",
                (json.dumps(cur), utcnow(), job_id),
            )
        return cur

    def transition(
        self, job_id: str, to: JobState, detail: dict[str, Any] | None = None, **fields: Any
    ) -> JobRow:
        """Atomically change state, record the event, apply extra column updates."""
        if "flags" in fields and not isinstance(fields["flags"], str):
            fields["flags"] = json.dumps(fields["flags"])
        with self.tx() as c:
            r = c.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if r is None:
                raise KeyError(job_id)
            frm = r["state"]
            sets = ", ".join(f"{k} = ?" for k in fields)
            extra = ", " + sets if sets else ""
            c.execute(
                f"UPDATE jobs SET state = ?, updated_at = ?{extra} WHERE id = ?",
                (str(to), utcnow(), *fields.values(), job_id),
            )
            self._append_event(c, job_id, "state", frm, str(to), detail or {})
        job = self.get_job(job_id)
        assert job is not None
        return job

    # -- events ----------------------------------------------------------------------------
    def _append_event(
        self,
        c: sqlite3.Connection,
        job_id: str,
        kind: str,
        frm: str | None,
        to: str | None,
        detail: dict[str, Any],
    ) -> int:
        cur = c.execute(
            "INSERT INTO events(job_id, ts, kind, from_state, to_state, detail_json) VALUES (?,?,?,?,?,?)",
            (job_id, utcnow(), kind, frm, to, json.dumps(detail)),
        )
        return int(cur.lastrowid or 0)

    def add_event(self, job_id: str, kind: str, detail: dict[str, Any] | None = None) -> int:
        with self.tx() as c:
            return self._append_event(c, job_id, kind, None, None, detail or {})

    def events(
        self, job_id: str, after_seq: int = 0, kinds: set[str] | None = None
    ) -> list[EventRow]:
        q = "SELECT * FROM events WHERE job_id = ? AND seq > ?"
        params: list[Any] = [job_id, after_seq]
        if kinds:
            q += " AND kind IN ({})".format(",".join("?" * len(kinds)))
            params += sorted(kinds)
        q += " ORDER BY seq"
        return [EventRow.from_row(r) for r in self._conn().execute(q, params).fetchall()]

    def last_event_seq(self) -> int:
        r = self._conn().execute("SELECT COALESCE(MAX(seq), 0) AS m FROM events").fetchone()
        return int(r["m"])

    # -- registry (§13) ----------------------------------------------------------------------
    _REGISTRY_SELECT = (
        "SELECT r.*, j.state AS job_state FROM registry r LEFT JOIN jobs j ON j.id = r.job_id"
    )

    def registry_upsert(
        self,
        slug: str,
        dedup_text: str,
        *,
        embedding: bytes | None,
        embedder: str | None,
        status: str,
        tuple_key: str | None,
        job_id: str | None = None,
        published_at: str | None = None,
        video_id: str | None = None,
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO registry(slug, job_id, dedup_text, embedding, status, published_at,"
                " video_id, tuple_key, embedder, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(slug) DO UPDATE SET job_id = excluded.job_id,"
                " dedup_text = excluded.dedup_text, embedding = excluded.embedding,"
                " status = excluded.status, tuple_key = excluded.tuple_key,"
                " embedder = excluded.embedder,"
                " published_at = COALESCE(excluded.published_at, registry.published_at),"
                " video_id = COALESCE(excluded.video_id, registry.video_id)",
                (
                    slug,
                    job_id,
                    dedup_text,
                    embedding,
                    status,
                    published_at,
                    video_id,
                    tuple_key,
                    embedder,
                    utcnow(),
                ),
            )

    def registry_get(self, slug: str) -> RegistryRow | None:
        r = self._conn().execute(self._REGISTRY_SELECT + " WHERE r.slug = ?", (slug,)).fetchone()
        return RegistryRow.from_row(r) if r else None

    def registry_rows(self, job_id: str | None = None) -> list[RegistryRow]:
        q = self._REGISTRY_SELECT
        params: list[Any] = []
        if job_id is not None:
            q += " WHERE r.job_id = ?"
            params.append(job_id)
        q += " ORDER BY r.rowid"
        return [RegistryRow.from_row(r) for r in self._conn().execute(q, params).fetchall()]

    def registry_set_embedding(self, slug: str, embedding: bytes, embedder: str) -> None:
        with self.tx() as c:
            c.execute(
                "UPDATE registry SET embedding = ?, embedder = ? WHERE slug = ?",
                (embedding, embedder, slug),
            )

    def registry_set_status(
        self,
        *,
        status: str,
        slug: str | None = None,
        job_id: str | None = None,
        published_at: str | None = None,
        video_id: str | None = None,
    ) -> int:
        """Set the status of one entry (``slug``) or of every entry of ``job_id``; returns the
        number of rows changed."""
        if (slug is None) == (job_id is None):
            raise ValueError("exactly one of slug / job_id is required")
        key, value = ("slug", slug) if slug is not None else ("job_id", job_id)
        with self.tx() as c:
            cur = c.execute(
                "UPDATE registry SET status = ?, published_at = COALESCE(?, published_at),"
                f" video_id = COALESCE(?, video_id) WHERE {key} = ?",
                (status, published_at, video_id, value),
            )
        return int(cur.rowcount or 0)

    def registry_delete(self, slug: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM registry WHERE slug = ?", (slug,))

    # -- quota ------------------------------------------------------------------------------
    def quota_used(self, day: str) -> int:
        r = self._conn().execute("SELECT units FROM quota WHERE day = ?", (day,)).fetchone()
        return int(r["units"]) if r else 0

    def quota_add(self, day: str, units: int) -> int:
        with self.tx() as c:
            c.execute(
                "INSERT INTO quota(day, units) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET units = units + excluded.units",
                (day, units),
            )
            r = c.execute("SELECT units FROM quota WHERE day = ?", (day,)).fetchone()
        return int(r["units"])

    # -- meta -------------------------------------------------------------------------------
    def meta_get(self, key: str) -> str | None:
        r = self._conn().execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return r["value"] if r else None

    def meta_set(self, key: str, value: str) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
