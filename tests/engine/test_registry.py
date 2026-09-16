"""Effect registry base machinery (ARCHITECTURE §7.7). Uses throwaway ``_test_*`` effects because
``_REGISTRY`` is process-global."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import Field
from tests.helpers import make_spec

from loopwright.effects import (
    _REGISTRY,
    Effect,
    EffectInfo,
    EffectParamError,
    EffectParams,
    IntCycles,
    PostFx,
    RampName,
    effect_info,
    get_effect,
    list_effects,
    load_library,
    register_effect,
    set_cost,
)
from loopwright.engine import Blend, FrameCtx, SceneCtx, Stack
from loopwright.engine.scene_loader import make_scene_ctx


@register_effect(
    "_test_box",
    stacks={Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR},
    tags={"test", "box"},
    cost_ms=1.5,
    summary="Throwaway test layer.",
)
class _Box(Effect):
    class Params(EffectParams):
        cycles: IntCycles = Field(2, description="scroll cycles per loop")
        ramp: RampName = Field("star", description="color ramp")
        width: int = Field(6, gt=0, le=64, description="box width in px")
        life_frames: int = Field(48, gt=0, description="must divide N")

    EXAMPLES = [{"cycles": 1}, {"width": 12, "ramp": "led"}]

    def setup(self, sc: SceneCtx) -> None:
        self._check_ramps(sc, "ramp")
        self._check_divisor(sc, "life_frames")
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def draw(self, fc: FrameCtx) -> np.ndarray:
        return self.buf


@register_effect("_test_dim", summary="Throwaway test post effect.")
class _Dim(PostFx):
    class Params(EffectParams):
        amount: float = Field(0.1, ge=0.0, le=1.0, description="how much to darken")

    def apply(self, fc: FrameCtx, rgb: np.ndarray) -> np.ndarray:
        return rgb * (1 - self.params.amount)


def test_get_effect_returns_class_and_registers_metadata() -> None:
    assert get_effect("_test_box") is _Box
    assert get_effect("_test_dim") is _Dim
    assert (
        _Box.effect_name == "_test_box"
        and {
            Stack.EXTERIOR_MID,
            Stack.EXTERIOR_NEAR,
        }
        == _Box.STACKS
    )
    info = effect_info("_test_box")
    assert info.kind == "layer" and info.tags == {"test", "box"} and info.cost_ms == 1.5
    assert info.summary == "Throwaway test layer."
    assert effect_info("_test_dim").kind == "post" and effect_info("_test_dim").stacks == {
        Stack.POST
    }


def test_unknown_effect_lists_available() -> None:
    with pytest.raises(KeyError, match=r"unknown effect '_test_nope'.*_test_box"):
        get_effect("_test_nope")


def test_construct_with_params_and_defaults() -> None:
    ly = get_effect("_test_box")(
        name="b", stack=Stack.EXTERIOR_NEAR, cycles=3, blend="add", opacity=0.5
    )
    assert ly.name == "b" and ly.stack == Stack.EXTERIOR_NEAR
    assert ly.blend == Blend.ADD and ly.opacity == 0.5
    assert ly.params.cycles == 3 and ly.params.ramp == "star" and ly.params.width == 6
    assert isinstance(ly.params, _Box.Params)


def test_extra_param_lists_valid_params() -> None:
    with pytest.raises(
        EffectParamError, match=r"invalid params for effect '_test_box'.*speed"
    ) as ei:
        _Box("b", speed=3)
    assert "Valid params: cycles, ramp, width, life_frames" in str(ei.value)


def test_param_type_and_range_errors() -> None:
    with pytest.raises(EffectParamError, match="cycles"):
        _Box("b", cycles=-1)
    with pytest.raises(EffectParamError, match="cycles"):
        _Box("b", cycles=1.5)
    with pytest.raises(EffectParamError, match="width"):
        _Box("b", width=100)
    with pytest.raises(EffectParamError, match="amount"):
        _Dim("d", amount=2.0)


def test_params_are_frozen() -> None:
    ly = _Box("b")
    with pytest.raises((TypeError, ValueError, AttributeError)):
        ly.params.cycles = 5  # type: ignore[misc]


def test_wrong_stack_rejected() -> None:
    with pytest.raises(
        EffectParamError, match="stack INTERIOR not allowed; allowed: EXTERIOR_MID, EXTERIOR_NEAR"
    ):
        _Box("b", stack=Stack.INTERIOR)
    with pytest.raises(EffectParamError, match="not allowed"):
        _Box("b", stack="POST")


def test_default_stack_is_lowest_allowed() -> None:
    assert _Box("b").stack == Stack.EXTERIOR_MID


def test_string_stack_names_accepted() -> None:
    assert _Box("b", stack="EXTERIOR_NEAR").stack == Stack.EXTERIOR_NEAR
    assert _Box("b", stack="1").stack == Stack.EXTERIOR_MID
    assert _Box("b", stack=2).stack == Stack.EXTERIOR_NEAR


def test_postfx_is_post_stack_and_ignores_stack_arg() -> None:
    d = _Dim("d", amount=0.25)
    assert d.stack == Stack.POST and d.params.amount == 0.25
    assert _Dim("d", stack="EXTERIOR_FAR").stack == Stack.POST
    with pytest.raises(EffectParamError, match="Valid params: amount"):
        _Dim("d", strength=0.1)


def test_effect_info_to_dict_has_param_schema_with_descriptions() -> None:
    d = effect_info("_test_box").to_dict()
    assert d["name"] == "_test_box" and d["kind"] == "layer"
    assert d["stacks"] == ["EXTERIOR_MID", "EXTERIOR_NEAR"] and d["tags"] == ["box", "test"]
    assert d["cost_ms"] == 1.5 and d["examples"] == [{"cycles": 1}, {"width": 12, "ramp": "led"}]
    props = d["params"]["properties"]
    assert set(props) == {"cycles", "ramp", "width", "life_frames"}
    assert (
        props["cycles"]["description"] == "scroll cycles per loop"
        and props["cycles"]["default"] == 2
    )
    assert props["cycles"]["minimum"] == 0
    assert props["width"]["maximum"] == 64
    assert d["params"].get("additionalProperties") is False
    pd = effect_info("_test_dim").to_dict()
    assert pd["kind"] == "post" and pd["stacks"] == ["POST"] and pd["examples"] == []
    assert pd["params"]["properties"]["amount"]["description"] == "how much to darken"


def test_load_library_imports_without_error_and_lists_sorted() -> None:
    load_library()
    load_library()  # idempotent
    names = [i.name for i in list_effects()]
    assert names == sorted(names)
    assert "_test_box" in names and "_test_dim" in names
    assert all(isinstance(i, EffectInfo) for i in list_effects())


def test_register_twice_with_different_class_raises() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_effect("_test_box", stacks={Stack.EXTERIOR_FAR})
        class _Other(Effect):
            def draw(self, fc: FrameCtx) -> np.ndarray:
                return np.zeros((fc.h, fc.w, 4), dtype=np.float32)

    assert _REGISTRY["_test_box"].cls is _Box
    # re-decorating the same class is allowed (e.g. module reload)
    register_effect(
        "_test_box",
        stacks={Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR},
        tags={"test", "box"},
        cost_ms=1.5,
        summary="Throwaway test layer.",
    )(_Box)
    assert get_effect("_test_box") is _Box


def test_register_layer_without_stacks_raises() -> None:
    with pytest.raises(ValueError, match="at least one stack"):

        @register_effect("_test_nostack")
        class _NoStack(Effect):
            def draw(self, fc: FrameCtx) -> np.ndarray:
                return np.zeros((fc.h, fc.w, 4), dtype=np.float32)

    assert "_test_nostack" not in _REGISTRY


def test_register_non_effect_raises() -> None:
    with pytest.raises(TypeError, match="Effect or PostFx"):
        register_effect("_test_plain", stacks={Stack.EXTERIOR_FAR})(object)  # type: ignore[arg-type]
    assert "_test_plain" not in _REGISTRY


def test_setup_checks_ramp_and_divisor(tmp_path) -> None:
    sc = make_scene_ctx(make_spec(), tmp_path)  # N = 480
    _Box("ok", ramp="led", life_frames=48).setup(sc)
    with pytest.raises(EffectParamError, match=r"ramp 'nope'.*available: void, star"):
        _Box("b", ramp="nope").setup(sc)
    with pytest.raises(EffectParamError, match="life_frames=7 must divide N=480"):
        _Box("b", life_frames=7).setup(sc)


def test_set_cost_rounds() -> None:
    set_cost("_test_dim", 3.14159)
    assert effect_info("_test_dim").cost_ms == 3.14
    set_cost("_test_dim", 0.0)
