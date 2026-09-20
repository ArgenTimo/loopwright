"""Local single-user web UI (ARCHITECTURE §21).

A thin FastAPI client over the same pipeline code and SQLite database the CLI uses:

    from loopwright.ui.app import create_app
    uvicorn.run(create_app(), host="127.0.0.1", port=8765)

``app.py`` wires the pieces (``api.py`` JSON endpoints, ``events.py`` SSE, ``files.py`` read-only
artifact serving, ``worker.py`` the in-process pipeline worker) and mounts ``static/`` at ``/``.
"""

from __future__ import annotations

__all__ = ["create_app"]


def __getattr__(name: str) -> object:  # lazy re-export (keeps `import loopwright.ui` cheap)
    if name == "create_app":
        from loopwright.ui.app import create_app

        return create_app
    raise AttributeError(name)
