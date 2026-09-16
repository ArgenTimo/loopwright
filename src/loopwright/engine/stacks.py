"""Compositing stacks and blend modes (ARCHITECTURE §7.3)."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class Stack(IntEnum):
    EXTERIOR_FAR = 0
    EXTERIOR_MID = 1
    EXTERIOR_NEAR = 2
    GLASS = 3
    INTERIOR = 4
    POST = 5


class Blend(StrEnum):
    NORMAL = "normal"
    ADD = "add"
    SCREEN = "screen"
    MULTIPLY = "multiply"
    LIGHTEN = "lighten"


#: Stacks whose output is multiplied by the aperture mask before blending.
APERTURE_CLIPPED: frozenset[Stack] = frozenset(
    {Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR, Stack.GLASS}
)
