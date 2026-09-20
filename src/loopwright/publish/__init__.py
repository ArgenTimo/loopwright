"""Packaging and upload (ARCHITECTURE §14): thumbnail, metadata lint, YouTube.

Nothing here touches the pipeline database or the job state machine — the PACKAGED and UPLOADING
stages do. Importing this package must never require the optional ``youtube`` extra.
"""

from __future__ import annotations

from loopwright.publish.metadata import build_payload, lint_metadata
from loopwright.publish.thumbnail import make_thumbnail

__all__ = ["build_payload", "lint_metadata", "make_thumbnail"]
