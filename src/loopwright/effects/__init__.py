"""Effect registry and parameter typing (ARCHITECTURE §7.7).

Library effects live in this package's modules and register themselves with
``@register_effect``. ``get_effect(name)`` returns the class, which is itself the factory::

    E("starfield")(name="stars", stack=Stack.EXTERIOR_FAR, density=0.002)
"""

from __future__ import annotations

import importlib
import json
import pkgutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, ClassVar, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from loopwright.engine.ctx import SceneCtx
from loopwright.engine.layer import Layer, PostEffect
from loopwright.engine.stacks import Blend, Stack

# ------------------------------------------------------------------------------ param types
IntCycles = Annotated[int, Field(ge=0, description="integer cycles per loop")]
DivisorFrames = Annotated[int, Field(gt=0, description="frames; must divide N (checked at setup)")]
RampName = Annotated[str, Field(min_length=1, description="palette ramp name")]
BBox = Annotated[tuple[int, int, int, int], Field(description="x0,y0,x1,y1 in base px")]
SpriteRef = Annotated[str, Field(min_length=1, description="sprite name (bank or inline)")]


class EffectParams(BaseModel):
    """Base for effect parameter models; unknown params are rejected with the valid list."""

    model_config = ConfigDict(extra="forbid", validate_assignment=False, frozen=True)


class EffectParamError(ValueError):
    pass


def _validate_params(
    cls: type[EffectParams], effect_name: str, params: dict[str, Any]
) -> EffectParams:
    try:
        return cls(**params)
    except ValidationError as e:
        valid = ", ".join(cls.model_fields) or "(none)"
        lines = [
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in e.errors()
        ]
        raise EffectParamError(
            f"invalid params for effect {effect_name!r}: "
            + "; ".join(lines)
            + f". Valid params: {valid}"
        ) from None


# ---------------------------------------------------------------------------- base classes
class EffectMixin:
    """Shared machinery for registered Layer/PostEffect classes."""

    Params: ClassVar[type[EffectParams]] = EffectParams
    EXAMPLES: ClassVar[list[dict[str, Any]]] = []
    effect_name: ClassVar[str] = ""
    params: EffectParams

    def _check_ramps(self, sc: SceneCtx, *fields: str) -> None:
        for f in fields:
            v = getattr(self.params, f, None)
            if v is not None and not sc.palette.has_ramp(v):
                raise EffectParamError(
                    f"{self.effect_name}: ramp {v!r} (param {f}) not in palette; "
                    f"available: {', '.join(sc.palette.ramp_names)}"
                )

    def sibling(self, name: str) -> Any:
        """Another item of the scene by name (valid from ``setup`` on); read-only use."""
        from loopwright.engine.compositor import sibling

        return sibling(self, name)  # type: ignore[arg-type]

    def _check_divisor(self, sc: SceneCtx, *fields: str) -> None:
        for f in fields:
            v = getattr(self.params, f, None)
            if v is not None and sc.n % int(v) != 0:
                raise EffectParamError(f"{self.effect_name}: {f}={v} must divide N={sc.n}")


class Effect(EffectMixin, Layer):
    """Registered layer effect: ``Effect(name, stack=..., blend=..., opacity=..., **params)``."""

    STACKS: ClassVar[frozenset[Stack]] = frozenset()

    def __init__(
        self,
        name: str,
        stack: Stack | str | None = None,
        blend: Blend | str = Blend.NORMAL,
        opacity: float = 1.0,
        **params: Any,
    ) -> None:
        if stack is None:
            stack = min(self.STACKS, key=int) if self.STACKS else Stack.EXTERIOR_FAR
        if isinstance(stack, str):
            stack = Stack[stack] if stack in Stack.__members__ else Stack(int(stack))
        if self.STACKS and stack not in self.STACKS:
            raise EffectParamError(
                f"{self.effect_name}: stack {Stack(stack).name} not allowed; "
                f"allowed: {', '.join(s.name for s in sorted(self.STACKS))}"
            )
        super().__init__(name=name, stack=stack, blend=blend, opacity=opacity)
        self.params = _validate_params(self.Params, self.effect_name, params)


class PostFx(EffectMixin, PostEffect):
    """Registered post effect: ``PostFx(name, **params)``."""

    STACKS: ClassVar[frozenset[Stack]] = frozenset({Stack.POST})

    def __init__(self, name: str, stack: Any = None, **params: Any) -> None:
        super().__init__(name=name)
        self.params = _validate_params(self.Params, self.effect_name, params)


# -------------------------------------------------------------------------------- registry
@dataclass
class EffectInfo:
    name: str
    cls: type[Effect] | type[PostFx]
    stacks: frozenset[Stack]
    tags: frozenset[str]
    summary: str
    cost_ms: float = 0.0
    kind: str = field(init=False)

    def __post_init__(self) -> None:
        self.kind = "post" if issubclass(self.cls, PostFx) else "layer"

    def schema(self) -> dict[str, Any]:
        return self.cls.Params.model_json_schema()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "summary": self.summary,
            "stacks": [s.name for s in sorted(self.stacks)],
            "tags": sorted(self.tags),
            "cost_ms": self.cost_ms,
            "examples": list(self.cls.EXAMPLES),
            "params": self.schema(),
        }


_REGISTRY: dict[str, EffectInfo] = {}
T = TypeVar("T", bound=type[Effect] | type[PostFx])


def register_effect(
    name: str,
    stacks: Iterable[Stack] | None = None,
    tags: Iterable[str] = (),
    cost_ms: float = 0.0,
    summary: str = "",
) -> Callable[[T], T]:
    def deco(cls: T) -> T:
        if name in _REGISTRY and _REGISTRY[name].cls is not cls:
            raise ValueError(f"effect {name!r} already registered by {_REGISTRY[name].cls}")
        if not issubclass(cls, (Effect, PostFx)):
            raise TypeError("register_effect expects an Effect or PostFx subclass")
        st = frozenset({Stack.POST}) if issubclass(cls, PostFx) else frozenset(stacks or ())
        if issubclass(cls, Effect):
            if not st:
                raise ValueError(f"effect {name!r}: layer effects need at least one stack")
            cls.STACKS = st
        cls.effect_name = name
        _REGISTRY[name] = EffectInfo(name, cls, st, frozenset(tags), summary, cost_ms)
        return cls

    return deco


_LOADED = False


COSTS_FILE = Path(__file__).with_name("_costs.json")


def load_library() -> None:
    """Import every module in this package so decorators run; apply persisted costs."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import loopwright.effects as pkg

    for m in pkgutil.iter_modules(pkg.__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"loopwright.effects.{m.name}")
    if COSTS_FILE.is_file():
        for name, ms in json.loads(COSTS_FILE.read_text()).items():
            if name in _REGISTRY:
                _REGISTRY[name].cost_ms = float(ms)


def save_costs() -> Path:
    """Persist measured ``cost_ms`` (called by the perf test; ARCHITECTURE §7.7 auto-update)."""
    load_library()
    data = {k: _REGISTRY[k].cost_ms for k in sorted(_REGISTRY)}
    COSTS_FILE.write_text(json.dumps(data, indent=2) + "\n")
    return COSTS_FILE


def get_effect(name: str) -> type[Effect] | type[PostFx]:
    load_library()
    try:
        return _REGISTRY[name].cls
    except KeyError:
        raise KeyError(
            f"unknown effect {name!r}; available: {', '.join(sorted(_REGISTRY))}"
        ) from None


def effect_info(name: str) -> EffectInfo:
    load_library()
    return _REGISTRY[name]


def list_effects() -> list[EffectInfo]:
    load_library()
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def set_cost(name: str, cost_ms: float) -> None:
    _REGISTRY[name].cost_ms = round(float(cost_ms), 2)


__all__ = [
    "BBox",
    "DivisorFrames",
    "Effect",
    "EffectInfo",
    "EffectParamError",
    "EffectParams",
    "IntCycles",
    "PostFx",
    "RampName",
    "SpriteRef",
    "effect_info",
    "get_effect",
    "list_effects",
    "load_library",
    "register_effect",
    "save_costs",
    "set_cost",
]
