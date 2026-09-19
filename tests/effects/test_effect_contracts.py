"""Generic contract tests over every registered effect (ARCHITECTURE §17, invariants §6).

Each effect is exercised with its default params, every entry of ``EXAMPLES`` and three
schema-derived random param sets. Random sets that a setup-time validation rejects
(``EffectParamError`` — cross-field constraints the JSON schema cannot express) are skipped
visibly; defaults and examples must always work.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from tests.effects.conftest import ITEM_NAME, build_effect, ctx_for, random_params, spec_for

from loopwright.checks import contracts as C
from loopwright.effects import (
    EffectParamError,
    PostFx,
    get_effect,
    list_effects,
    save_costs,
    set_cost,
)
from loopwright.engine import SceneCtx, Stack
from loopwright.engine.source import SceneSource

_EFFECTS = [info.name for info in list_effects()]
_CASES: list[tuple[str, str, dict[str, Any]]] = []
for _name in _EFFECTS:
    _cls = get_effect(_name)
    _CASES.append((_name, "default", {}))
    _CASES.extend((_name, f"ex{i}", dict(ex)) for i, ex in enumerate(_cls.EXAMPLES))
    _CASES.extend((_name, f"rand{i}", random_params(_name, i, spec_for(_name))) for i in range(3))

CASES = pytest.mark.parametrize(
    ("effect", "params"),
    [pytest.param(n, p, id=f"{n}-{cid}") for n, cid, p in _CASES],
)
EFFECTS = pytest.mark.parametrize("effect", _EFFECTS)


def _build(effect: str, params: dict[str, Any], case_random: bool) -> tuple[SceneCtx, Any]:
    sc = ctx_for(effect)
    try:
        return sc, build_effect(sc, effect, params)
    except EffectParamError as e:
        if case_random:
            pytest.skip(f"random params rejected at setup: {e}")
        raise


def _is_random(request: pytest.FixtureRequest) -> bool:
    return "-rand" in request.node.callspec.id


def test_library_not_empty() -> None:
    assert _EFFECTS, "no effects registered"


def test_examples_present() -> None:
    missing = [n for n in _EFFECTS if len(get_effect(n).EXAMPLES) < 2]
    assert not missing, f"effects need ≥ 2 EXAMPLES: {missing}"


@CASES
def test_shape_dtype_range(effect: str, params: dict, request) -> None:
    sc, item = _build(effect, params, _is_random(request))
    r = C.check_shape(item, sc)
    assert r.passed, r.details


@CASES
def test_purity(effect: str, params: dict, request) -> None:
    sc, item = _build(effect, params, _is_random(request))
    r = C.check_purity(item, sc)
    assert r.passed, r.details


@CASES
def test_closure(effect: str, params: dict, request) -> None:
    sc, item = _build(effect, params, _is_random(request))
    r = C.check_closure(item, sc, dither=spec_for(effect).render.dither_strength)
    assert r.passed, r.details
    # also byte-identical before quantization for φ=0 vs φ=1.0
    a = C._out(item, sc.frame(0))
    b = C._out(item, C.FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h))
    assert np.array_equal(a, b)


@CASES
def test_determinism_two_instances(effect: str, params: dict, request) -> None:
    sc, a = _build(effect, params, _is_random(request))
    _, b = _build(effect, params, _is_random(request))
    for f in (0, sc.n // 3, sc.n - 1):
        fc = sc.frame(f)
        assert np.array_equal(C._out(a, fc), C._out(b, fc)), f"frame {f} differs"


@EFFECTS
def test_params_schema_roundtrip(effect: str) -> None:
    cls = get_effect(effect)
    schema = cls.Params.model_json_schema()
    props = schema.get("properties", {})
    assert set(props) == set(cls.Params.model_fields)
    for name, prop in props.items():
        assert prop.get("description"), f"{effect}.{name} has no description"
    assert schema.get("additionalProperties") is False

    # examples validate and round-trip through the model
    for ex in cls.EXAMPLES:
        model = cls.Params(**ex)
        again = cls.Params(**model.model_dump())
        assert again == model

    # unknown param → EffectParamError listing the valid names
    with pytest.raises(EffectParamError) as ei:
        cls(name=ITEM_NAME, definitely_not_a_param=1)
    msg = str(ei.value)
    assert "definitely_not_a_param" in msg
    for name in props:
        assert name in msg
    assert "Valid params" in msg

    # stack outside the allowed set → EffectParamError (layer effects only)
    if not issubclass(cls, PostFx):
        bad = next(s for s in Stack if s not in cls.STACKS)
        with pytest.raises(EffectParamError):
            cls(name=ITEM_NAME, stack=bad)
        # allowed stacks (by enum and by name) work
        for s in cls.STACKS:
            assert cls(name=ITEM_NAME, stack=s).stack == s
            assert cls(name=ITEM_NAME, stack=s.name).stack == s


@pytest.mark.perf
@EFFECTS
def test_perf(effect: str) -> None:
    """Median draw time at 480×270 for defaults + every example; records ``cost_ms``."""
    budget_ms = 40.0
    cls = get_effect(effect)
    sc_4k = ctx_for(effect, big=True)
    worst = 0.0
    for params in [{}, *cls.EXAMPLES]:
        item = build_effect(sc_4k, effect, dict(params))
        r = C.check_perf(item, sc_4k, frames=12, warmup=2)
        ms = float(r.value or 0.0)
        worst = max(worst, ms)
        assert ms <= budget_ms, f"{effect}{params}: median {ms:.2f} ms > {budget_ms} ms"
    set_cost(effect, worst)
    if os.environ.get("LW_SAVE_COSTS") == "1":  # opt-in: `LW_SAVE_COSTS=1 uv run pytest -m perf`
        save_costs()


@pytest.mark.slow
@EFFECTS
def test_determinism_across_processes(effect: str) -> None:
    cls = get_effect(effect)
    spec = spec_for(effect)
    params = dict(cls.EXAMPLES[0]) if cls.EXAMPLES else {}
    src = SceneSource.from_factory(
        "tests.effects.conftest:effect_items", spec, effect=effect, params=params
    )
    r = C.check_determinism(src, frames=(0, 137, spec.n - 1), processes=2)
    assert r.passed, r.details
