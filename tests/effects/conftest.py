"""Fixtures and helpers for the effect library tests.

``effect_items`` is the picklable factory used for cross-process determinism checks
(``SceneSource.from_factory("tests.effects.conftest:effect_items", spec, effect=..., params=...)``).
``random_params`` derives valid parameter sets from an effect's JSON schema (ARCHITECTURE §17).
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Make ``tests.helpers`` / ``tests.effects.conftest`` importable as module paths (no
# tests/__init__.py; pytest only puts ``tests/`` itself on sys.path). Spawned child
# processes inherit sys.path, so the factory path above resolves there as well.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.helpers import RAMPS, make_spec, make_spec_4k  # noqa: E402

from loopwright.effects import get_effect  # noqa: E402
from loopwright.engine import SceneCtx, stable_hash  # noqa: E402
from loopwright.engine import periodic as P  # noqa: E402
from loopwright.engine.layer import SceneItem  # noqa: E402
from loopwright.engine.scene_loader import make_scene_ctx  # noqa: E402
from loopwright.schema.spec import SceneSpec  # noqa: E402

ITEM_NAME = "fx"


def effect_items(
    spec: SceneSpec, sc: SceneCtx, effect: str, params: dict[str, Any] | None = None
) -> list[SceneItem]:
    """Factory for ``SceneSource.from_factory``: one registered effect with ``params``."""
    return [get_effect(effect)(name=ITEM_NAME, **(params or {}))]


def build_effect(sc: SceneCtx, effect: str, params: dict[str, Any]) -> SceneItem:
    """Instantiate + ``setup`` one registered effect (default stack)."""
    item = get_effect(effect)(name=ITEM_NAME, **params)
    item.setup(sc)
    return item


# ------------------------------------------------------------ random params from the schema
def _is_bbox(prop: dict[str, Any]) -> bool:
    pi = prop.get("prefixItems")
    return (
        prop.get("type") == "array"
        and isinstance(pi, list)
        and len(pi) == 4
        and all(p.get("type") == "integer" for p in pi)
    )


def _random_value(
    name: str,
    prop: dict[str, Any],
    rng: np.random.Generator,
    ramps: list[str],
    w: int,
    h: int,
    n: int,
) -> tuple[bool, Any]:
    """``(generated, value)``; ``generated`` False means "use the default"."""
    if "anyOf" in prop:
        branches = [b for b in prop["anyOf"] if b.get("type") != "null"]
        nullable = len(branches) < len(prop["anyOf"])
        if nullable and rng.random() < 0.3:
            return True, None
        rng.shuffle(branches)
        for b in branches:
            ok, v = _random_value(name, b, rng, ramps, w, h, n)
            if ok:
                return True, v
        return (True, None) if nullable else (False, None)
    if "enum" in prop:
        return True, prop["enum"][int(rng.integers(0, len(prop["enum"])))]
    t = prop.get("type")
    if t == "boolean":
        return True, bool(rng.integers(0, 2))
    if t == "string":
        if name == "ramp" or name.endswith("_ramp") or name.startswith("ramp_"):
            return True, ramps[int(rng.integers(0, len(ramps)))]
        return False, None
    if t == "integer":
        if name.endswith("_cycles"):
            return True, int(rng.integers(0, 7))
        if name.endswith("_frames"):
            lo, hi = prop.get("minimum", 1), prop.get("maximum", n)
            cands = [d for d in P.divisors(n) if lo <= d <= hi]
            return (True, int(cands[int(rng.integers(0, len(cands)))])) if cands else (False, None)
        lo = prop.get("minimum", prop.get("exclusiveMinimum", -1) + 1)
        hi = prop.get("maximum", prop.get("exclusiveMaximum", 65) - 1)
        if "minimum" not in prop and "exclusiveMinimum" not in prop:
            return False, None
        if "maximum" not in prop and "exclusiveMaximum" not in prop:
            hi = lo + 8
        return True, int(rng.integers(lo, hi + 1))
    if t == "number":
        lo = prop.get("minimum", prop.get("exclusiveMinimum"))
        hi = prop.get("maximum", prop.get("exclusiveMaximum"))
        if lo is None or hi is None:
            return False, None
        v = float(rng.uniform(lo, hi))
        if "exclusiveMinimum" in prop and v <= lo:
            v = lo + (hi - lo) * 0.01
        if "exclusiveMaximum" in prop and v >= hi:
            v = hi - (hi - lo) * 0.01
        return True, round(v, 4)
    if t == "array":
        if _is_bbox(prop):
            x0, x1 = sorted(rng.integers(0, w, size=2).tolist())
            y0, y1 = sorted(rng.integers(0, h, size=2).tolist())
            return True, (int(x0), int(y0), int(max(x1, x0 + 8)), int(max(y1, y0 + 8)))
        items = prop.get("items")
        if isinstance(items, dict) and items.get("type") in ("number", "integer"):
            lo_n, hi_n = prop.get("minItems", 1), prop.get("maxItems", prop.get("minItems", 1) + 3)
            count = int(rng.integers(lo_n, hi_n + 1))
            vals = []
            for _ in range(count):
                ok, v = _random_value(name, items, rng, ramps, w, h, n)
                if not ok:
                    return False, None
                vals.append(v)
            return True, vals
        return False, None
    return False, None


def random_params(effect: str, i: int, spec: SceneSpec) -> dict[str, Any]:
    """The ``i``-th deterministic random valid param set for ``effect`` (schema-driven)."""
    schema = get_effect(effect).Params.model_json_schema()
    rng = np.random.Generator(np.random.PCG64(stable_hash(f"random_params:{effect}:{i}")))
    ramps = list(spec.palette.ramps)
    out: dict[str, Any] = {}
    for name, prop in schema.get("properties", {}).items():
        ok, v = _random_value(
            name, prop, rng, ramps, spec.render.base_w, spec.render.base_h, spec.n
        )
        if ok:
            out[name] = v
    return out


# ------------------------------------------------------------------------ per-effect specs
def _is_ramp_field(name: str, prop: dict[str, Any]) -> bool:
    return prop.get("type") == "string" and (
        name == "ramp" or name.endswith("_ramp") or name.startswith("ramp_")
    )


def default_ramp_names(effect: str) -> set[str]:
    """Ramp names an effect's Params default to (e.g. ``sky``, ``fog``)."""
    schema = get_effect(effect).Params.model_json_schema()
    return {
        str(prop["default"])
        for name, prop in schema.get("properties", {}).items()
        if _is_ramp_field(name, prop) and isinstance(prop.get("default"), str)
    }


def _palette_with(names: set[str]) -> dict[str, Any]:
    """The test palette plus aliases for ``names`` (reusing existing colors, ≤ 32 stay ≤ 32)."""
    ramps: dict[str, list[str]] = {k: list(v) for k, v in RAMPS.items()}
    base = list(RAMPS.values())
    for i, r in enumerate(sorted(n for n in names if n not in ramps)):
        ramps[r] = list(base[i % len(base)])
    return {"name": "test", "ramps": ramps}


@functools.cache
def spec_for(effect: str, big: bool = False) -> SceneSpec:
    """Small (320×180) or production-size (480×270) spec whose palette has the effect's
    default ramp names."""
    pal = _palette_with(default_ramp_names(effect))
    return make_spec_4k(palette=pal) if big else make_spec(palette=pal)


@functools.cache
def ctx_for(effect: str, big: bool = False) -> SceneCtx:
    return make_scene_ctx(spec_for(effect, big))


# --------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def spec() -> SceneSpec:
    return make_spec()


@pytest.fixture(scope="session")
def sc(spec: SceneSpec) -> SceneCtx:
    return make_scene_ctx(spec)


@pytest.fixture(scope="session")
def spec_4k() -> SceneSpec:
    return make_spec_4k()


@pytest.fixture(scope="session")
def sc_4k(spec_4k: SceneSpec) -> SceneCtx:
    return make_scene_ctx(spec_4k)
