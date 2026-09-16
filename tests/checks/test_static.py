"""Static AST scan (ARCHITECTURE §10.3) — one case per rule plus clean files."""

from __future__ import annotations

from pathlib import Path

import pytest

from loopwright.checks.static import Violation, scan_scene_files, scan_source

CLEAN = """
from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass
from typing import Any
from itertools import cycle
from functools import lru_cache
from collections import deque
from enum import Enum
from loopwright.engine import Layer, Stack, SceneCtx, FrameCtx
from loopwright.engine import periodic as P
from effects_local import Aurora

class L(Layer):
    def setup(self, sc):
        rng = sc.rng(self.name)
        self.g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1, 2])))
        self.buf = np.zeros((sc.h, sc.w, 4), np.float32)
        self.k = math.floor(rng.uniform(0, 3))
    def draw(self, fc):
        self.buf[:] = 0.0
        return self.buf

def build(spec, sc):
    return [L("a", Stack.EXTERIOR_FAR)]
"""


def test_clean_file_has_no_violations() -> None:
    assert scan_source(CLEAN, "scene.py") == []


# The snippets below are source *strings* handed to the AST scanner; nothing here is executed.
@pytest.mark.parametrize(
    ("snippet", "rule", "needle"),
    [
        ("import random\n", "forbidden_import", "random"),
        ("from random import randint\n", "forbidden_import", "random"),
        ("import time\n", "forbidden_import", "time"),
        ("import subprocess\n", "forbidden_import", "subprocess"),
        ("import socket\n", "forbidden_import", "socket"),
        ("import requests\n", "forbidden_import", "requests"),
        ("import urllib.request\n", "forbidden_import", "urllib"),
        ("from http import client\n", "forbidden_import", "http"),
        ("import shutil\n", "forbidden_import", "shutil"),
        ("import os\n", "forbidden_import", "os"),
        ("import os.path\n", "forbidden_import", "os"),
        ("from loopwright.engine.render import render_frames\n", "forbidden_import", "render"),
        ("import loopwright.engine.export\n", "forbidden_import", "export"),
        ("from loopwright.engine import render\n", "forbidden_import", "render"),
        ("import scipy\n", "import_not_allowed", "scipy"),
        ("import sys\n", "import_not_allowed", "sys"),
        ("from . import helper\n", "import_not_allowed", "relative"),
        ("x = os.system('ls')\n", "forbidden_call", "os.system"),
        ("f = open('x.txt')\n", "forbidden_call", "open"),
        ("h = hash('name')\n", "forbidden_call", "hash"),
        ("eval('1+1')\n", "forbidden_call", "eval"),
        ("exec('x=1')\n", "forbidden_call", "exec"),
        ("m = __import__('os')\n", "forbidden_call", "__import__"),
        ("import numpy as np\nnp.random.seed(1)\n", "np_random", "seed"),
        ("import numpy as np\nv = np.random.rand(3)\n", "np_random", "rand"),
        ("import numpy as np\nr = np.random.default_rng(1)\n", "np_random", "default_rng"),
        ("import numpy\nnumpy.random.uniform(0, 1)\n", "np_random", "uniform"),
        ("import numpy as N\nN.random.normal()\n", "np_random", "normal"),
        ("import numpy as np\nr = np.random\n", "np_random", "global state"),
        ("from numpy import random\n", "np_random", "numpy import random"),
        ("from numpy.random import rand\n", "np_random", "rand"),
        ("import numpy.random as npr\n", "np_random", "numpy.random"),
    ],
)
def test_each_rule_flags_with_line_number(snippet: str, rule: str, needle: str) -> None:
    src = "import numpy as np\n# comment\n" + snippet if "import numpy" not in snippet else snippet
    violations = scan_source(src, "scene.py")
    assert violations, f"expected a {rule} violation for {snippet!r}"
    hit = [v for v in violations if v.rule == rule]
    assert hit, f"expected rule {rule}, got {[v.rule for v in violations]}"
    assert any(needle in v.message for v in hit), [v.message for v in hit]
    assert all(v.file == "scene.py" for v in hit)
    last_line = src.rstrip("\n").count("\n") + 1
    assert hit[0].line == last_line, (hit[0], src)


def test_allowed_np_random_types_do_not_flag() -> None:
    src = (
        "import numpy as np\n"
        "from numpy.random import Generator, PCG64, SeedSequence\n"
        "g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1])))\n"
    )
    assert scan_source(src) == []


def test_syntax_error_is_a_violation_not_a_crash() -> None:
    v = scan_source("def build(spec, sc:\n    return []\n", "scene.py")
    assert len(v) == 1 and v[0].rule == "syntax_error" and v[0].line == 1


def test_multiple_violations_sorted_by_line() -> None:
    src = "import numpy as np\nimport random\nx = 1\nh = hash('a')\nnp.random.seed(0)\n"
    v = scan_source(src)
    assert [x.line for x in v] == [2, 4, 5]
    assert [x.rule for x in v] == ["forbidden_import", "forbidden_call", "np_random"]


def test_scan_scene_files_covers_every_py_file(tmp_path: Path) -> None:
    (tmp_path / "scene.py").write_text(
        "import numpy as np\n\ndef build(spec, sc):\n    return []\n"
    )
    (tmp_path / "effects_local.py").write_text("import time\n")
    (tmp_path / "audio.py").write_text("import subprocess\n")
    (tmp_path / "NOTES.md").write_text("import random\n")  # not python: ignored
    v = scan_scene_files(tmp_path)
    assert [(x.file, x.line, x.rule) for x in v] == [
        ("audio.py", 1, "forbidden_import"),
        ("effects_local.py", 1, "forbidden_import"),
    ]
    assert str(v[0]) == "audio.py:1: [forbidden_import] import of 'subprocess' is not allowed"
    assert isinstance(v[0], Violation)


def test_scan_empty_dir(tmp_path: Path) -> None:
    assert scan_scene_files(tmp_path) == []
