"""FastAPI application for the local UI (ARCHITECTURE §21.1).

    create_app()                      # production: own Database, Config, Paths and worker
    create_app(db=..., cfg=..., paths=..., worker=..., static_dir=...)   # tests / embedding

The app owns nothing heavy: the pipeline worker runs in a background thread started by the
lifespan, the frontend is static files, and all state lives in the same SQLite database the CLI
uses. Bind it to ``127.0.0.1`` only (§21.5) — there is no authentication.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from loopwright import __version__
from loopwright.config import Config, load_config
from loopwright.log import get_logger
from loopwright.paths import Paths, get_paths
from loopwright.pipeline.db import Database
from loopwright.ui import api as api_module
from loopwright.ui import files as files_module
from loopwright.ui.worker import PipelineWorker

log = get_logger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
PLACEHOLDER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Loopwright</title>
<style>body{background:#0d0f13;color:#c9d1d9;font:14px/1.5 system-ui,sans-serif;padding:2rem}</style>
</head><body><h1>Loopwright</h1>
<p>The API is running. The frontend has not been installed into
<code>src/loopwright/ui/static/</code> yet.</p>
<p><a href="/docs" style="color:#6cb6ff">/docs</a> · <a href="/api/jobs" style="color:#6cb6ff">/api/jobs</a></p>
</body></html>
"""


def create_app(
    db: Database | None = None,
    cfg: Config | None = None,
    paths: Paths | None = None,
    worker: PipelineWorker | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Build the UI app. Everything it needs can be injected, so tests run it over a tmp root
    without uvicorn; the worker is started and stopped by the lifespan."""
    cfg = cfg if cfg is not None else load_config()
    paths = paths if paths is not None else get_paths()
    db = db if db is not None else Database()
    worker = worker if worker is not None else PipelineWorker(db, cfg, paths)
    static = Path(static_dir) if static_dir is not None else STATIC_DIR

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        worker.start()
        try:
            yield
        finally:
            worker.shutdown()
            db.close()

    app = FastAPI(
        title="Loopwright",
        version=__version__,
        summary="Local UI for the Loopwright pipeline (ARCHITECTURE §21)",
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.cfg = cfg
    app.state.paths = paths
    app.state.worker = worker
    app.include_router(api_module.build_router(db, cfg, paths, worker))
    app.include_router(files_module.build_router(db, paths))
    # mounted last: /api and /files win, everything else is the frontend (index.html at /)
    app.mount("/", StaticFiles(directory=ensure_static(static), html=True), name="static")
    return app


def ensure_static(static: Path) -> Path:
    """Make sure there is something to serve; never touches a frontend that already exists."""
    static.mkdir(parents=True, exist_ok=True)
    index = static / "index.html"
    if not index.exists():
        index.write_text(PLACEHOLDER)
    return static


__all__ = ["STATIC_DIR", "create_app", "ensure_static"]
