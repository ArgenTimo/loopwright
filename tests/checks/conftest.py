"""Make ``tests.helpers`` importable as a module path (no ``tests/__init__.py``; pytest only puts
``tests/`` itself on ``sys.path``). Spawned child processes inherit ``sys.path``, so
``SceneSource.from_factory("tests.helpers:...")`` resolves there as well.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
