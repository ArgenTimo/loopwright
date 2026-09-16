"""Process-wide logging setup. ``LW_LOG=debug|info|warning`` controls the level."""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False


def setup_logging(level: str | None = None) -> logging.Logger:
    global _CONFIGURED
    log = logging.getLogger("lw")
    if not _CONFIGURED:
        lvl = (level or os.environ.get("LW_LOG") or "info").upper()
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(handler)
        log.setLevel(getattr(logging, lvl, logging.INFO))
        log.propagate = False
        _CONFIGURED = True
    return log


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(f"lw.{name}")
