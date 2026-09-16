"""Static AST scan of runtime-authored scene files (ARCHITECTURE §10.3, I3, I7).

Runs before any scene code is imported (V2). Rules:

* imports: only ``numpy``, ``loopwright.*``, ``effects_local``, ``math``, ``dataclasses``,
  ``typing``, ``itertools``, ``functools``, ``collections``, ``enum`` (and ``__future__``);
  ``random``, ``time``, ``subprocess``, ``socket``, ``requests``, ``urllib``, ``http``,
  ``shutil``, ``os`` are named explicitly; ``loopwright.engine.render`` / ``export`` are off
  limits (the render pipeline is not scene API);
* calls: ``os.system``, ``open``, ``hash``, ``eval``, ``exec``, ``__import__``;
* ``np.random.*`` global state: everything except the seedable types ``Generator``, ``PCG64``,
  ``SeedSequence`` (``default_rng`` included — all seeds come from ``SceneCtx.rng``).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "numpy",
        "loopwright",
        "effects_local",
        "math",
        "dataclasses",
        "typing",
        "itertools",
        "functools",
        "collections",
        "enum",
        "__future__",
    }
)
FORBIDDEN_IMPORT_ROOTS: frozenset[str] = frozenset(
    {"random", "time", "subprocess", "socket", "requests", "urllib", "http", "shutil", "os"}
)
FORBIDDEN_LOOPWRIGHT_MODULES: tuple[str, ...] = (
    "loopwright.engine.render",
    "loopwright.engine.export",
)
FORBIDDEN_BUILTIN_CALLS: frozenset[str] = frozenset({"open", "hash", "eval", "exec", "__import__"})
NP_RANDOM_ALLOWED: frozenset[str] = frozenset({"Generator", "PCG64", "SeedSequence"})


@dataclass(frozen=True)
class Violation:
    file: str
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: [{self.rule}] {self.message}"


def scan_scene_files(scene_dir: Path) -> list[Violation]:
    """Scan every ``*.py`` directly under ``scene_dir``; sorted by (file, line)."""
    out: list[Violation] = []
    for path in sorted(Path(scene_dir).glob("*.py")):
        out.extend(scan_source(path.read_text(encoding="utf-8"), path.name))
    return sorted(out, key=lambda v: (v.file, v.line))


def scan_source(source: str, filename: str = "<scene>") -> list[Violation]:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as e:
        return [Violation(filename, e.lineno or 0, "syntax_error", e.msg)]
    scanner = _Scanner(filename)
    scanner.visit(tree)
    return sorted(scanner.violations, key=lambda v: v.line)


class _Scanner(ast.NodeVisitor):
    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.violations: list[Violation] = []
        self.numpy_names: set[str] = {"np", "numpy"}
        self.os_names: set[str] = {"os"}
        # ids of ``<numpy>.random`` Attribute nodes already judged as the base of a leaf
        self._handled_random_bases: set[int] = set()

    # -- helpers ------------------------------------------------------------------------
    def _flag(self, node: ast.AST, rule: str, message: str) -> None:
        self.violations.append(Violation(self.filename, getattr(node, "lineno", 0), rule, message))

    def _check_module(self, node: ast.AST, module: str) -> None:
        root = module.split(".", 1)[0]
        if root in FORBIDDEN_IMPORT_ROOTS:
            self._flag(node, "forbidden_import", f"import of {module!r} is not allowed")
        elif module in FORBIDDEN_LOOPWRIGHT_MODULES or module.startswith(
            tuple(m + "." for m in FORBIDDEN_LOOPWRIGHT_MODULES)
        ):
            self._flag(node, "forbidden_import", f"{module!r} is not scene API")
        elif root not in ALLOWED_IMPORT_ROOTS:
            self._flag(
                node,
                "import_not_allowed",
                f"import of {module!r}; allowed roots: {', '.join(sorted(ALLOWED_IMPORT_ROOTS))}",
            )

    # -- imports ------------------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(node, alias.name)
            bound = alias.asname or alias.name.split(".", 1)[0]
            if alias.name == "numpy" or alias.name.startswith("numpy."):
                self.numpy_names.add(bound)
            if alias.name == "os" or alias.name.startswith("os."):
                self.os_names.add(bound)
            if alias.name == "numpy.random" and alias.asname is not None:
                self._flag(node, "np_random", "binding numpy.random directly is not allowed")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._flag(node, "import_not_allowed", "relative imports are not allowed")
            return
        module = node.module or ""
        self._check_module(node, module)
        names = [a.name for a in node.names]
        if module == "numpy" and "random" in names:
            self._flag(node, "np_random", "from numpy import random is not allowed")
        if module == "numpy.random":
            for n in names:
                if n not in NP_RANDOM_ALLOWED:
                    self._flag(node, "np_random", f"numpy.random.{n} is not allowed")
        if module == "loopwright.engine":
            for n in names:
                if n in ("render", "export"):
                    self._flag(node, "forbidden_import", f"loopwright.engine.{n} is not scene API")
        for alias in node.names:
            if module == "numpy" and alias.name == "random":
                continue
            if module == "os" or module.startswith("os."):
                self.os_names.add(alias.asname or alias.name)
        self.generic_visit(node)

    # -- calls --------------------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_BUILTIN_CALLS:
            self._flag(node, "forbidden_call", f"call to {fn.id}() is not allowed")
        elif isinstance(fn, ast.Attribute):
            dotted = _dotted(fn)
            if dotted is not None:
                root, _, rest = dotted.partition(".")
                if root in self.os_names and rest in ("system", "popen", "remove", "unlink"):
                    self._flag(node, "forbidden_call", f"call to {dotted}() is not allowed")
                if dotted in ("builtins.open", "builtins.eval", "builtins.exec"):
                    self._flag(node, "forbidden_call", f"call to {dotted}() is not allowed")
        self.generic_visit(node)

    # -- numpy.random -------------------------------------------------------------------
    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = node.value
        if self._is_np_random(base):
            self._handled_random_bases.add(id(base))
            if node.attr not in NP_RANDOM_ALLOWED:
                self._flag(node, "np_random", f"np.random.{node.attr} is not allowed (use sc.rng)")
        elif self._is_np_random(node) and id(node) not in self._handled_random_bases:
            self._flag(node, "np_random", "np.random global state is not allowed (use sc.rng)")
        self.generic_visit(node)

    def _is_np_random(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "random"
            and isinstance(node.value, ast.Name)
            and node.value.id in self.numpy_names
        )


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    return ".".join(reversed(parts))
