"""INTERIOR-stack effects (ARCHITECTURE §7.7): ``interior_silhouettes``, ``indicator_leds``,
``light_spill``.

All three are unclipped (they sit in ``Stack.INTERIOR``) and paint exact palette entries.
``interior_silhouettes`` is static (buffer built in ``setup``); ``indicator_leds`` scatters a
few dozen LEDs per frame; ``light_spill`` samples a sibling exterior layer through the aperture
once (at φ=0) and lights the hull just outside it with stepped, directional rings.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from loopwright.effects import (
    BBox,
    Effect,
    EffectParamError,
    EffectParams,
    IntCycles,
    RampName,
    SpriteRef,
    register_effect,
)
from loopwright.effects.aperture import distance_outside
from loopwright.engine import periodic as P  # noqa: N812
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.layer import RGBA, Layer
from loopwright.engine.sprite import blit
from loopwright.engine.stacks import Stack

F32 = NDArray[np.float32]
BoolMask = NDArray[np.bool_]

#: Phase offsets are multiples of 1/OFFSET_STEPS so ``k·φ + offset`` is exact at φ=1 (I2).
OFFSET_STEPS = 1024
#: ``light_spill`` samples the source layer this deep inside the aperture (base px).
SAMPLE_PX = 24

Preset = Literal["console_edge", "seat_back", "shelf_edge", "plant", "sill", "custom"]


def _region(sc: SceneCtx, region: tuple[int, int, int, int] | None, effect: str) -> tuple[int, ...]:
    """Clip ``region`` to the frame; ``None`` = a band along the bottom sixth of the frame."""
    if region is None:
        return 0, sc.h - max(8, sc.h // 6), sc.w, sc.h
    x0, y0, x1, y1 = (int(v) for v in region)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(sc.w, x1), min(sc.h, y1)
    if x1 <= x0 or y1 <= y0:
        raise EffectParamError(f"{effect}: region {region} is empty inside {sc.w}x{sc.h}")
    return x0, y0, x1, y1


def _entry(sc: SceneCtx, ramp: str, index: int) -> F32:
    """Ramp entry ``index`` (negative from the light end), clamped into the ramp."""
    k = len(sc.palette.ramp(ramp))
    i = int(index)
    i = min(i, k - 1) if i >= 0 else max(i, -k)
    return sc.palette.color(ramp, i)


# =========================================================================== silhouettes
@register_effect(
    name="interior_silhouettes",
    stacks={Stack.INTERIOR},
    tags={"interior", "silhouette", "prop", "static"},
    summary="Static foreground prop silhouette (console edge, seat back, shelf, plant, sill or a "
    "sprite) filling a region, with an optional 1-px rim light along its top edge.",
)
class InteriorSilhouettes(Effect):
    """The mask is built once in ``setup`` from the preset; ``draw`` returns the same buffer."""

    class Params(EffectParams):
        preset: Preset = Field(
            "console_edge",
            description="Shape family: console_edge = stepped desk edge with 2–3 raised "
            "blocks, an angled side panel and vent slots; seat_back = rounded headrest dome; shelf_edge = flat board with "
            "object bumps (bottles, books); plant = 3–5 leaf spikes from a pot; sill = flat "
            "board with 45° chamfered corners; custom = blit ``sprite`` as a silhouette at the "
            "region's top-left.",
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box the silhouette lives in (half-open). Shapes "
            "rise from the box bottom; solid fill continues down to y1, so make y1 the frame "
            "bottom for props resting on the lower edge. None = bottom sixth of the frame.",
        )
        ramp: RampName = Field("hull", description="Palette ramp for the silhouette body.")
        color_index: int = Field(
            0,
            ge=-7,
            le=6,
            description="Ramp entry for the body (0 = darkest; negative counts from the light "
            "end). Keep it at the dark end so the prop reads as a silhouette.",
        )
        rim_ramp: RampName | None = Field(
            None,
            description="Ramp for the rim light along the top edge; None = no rim. Use the "
            "ramp of the light source outside (e.g. the planet's day ramp).",
        )
        rim_index: int = Field(
            -1, ge=-7, le=6, description="Entry of rim_ramp used for the rim (default lightest)."
        )
        rim_px: int = Field(
            1, ge=1, le=4, description="Rim thickness in base px (1 = classic pixel rim)."
        )
        sprite: SpriteRef | None = Field(
            None,
            description="Sprite name (bank or inline-registered) for preset=custom; its mask is "
            "recolored with the body color and blitted at (x0, y0) of region.",
        )
        detail: float = Field(
            0.5,
            ge=0.0,
            le=1.0,
            description="Amount of secondary shapes: 0 = bare (no buttons/objects, 3 leaves), "
            "1 = busy (many buttons/objects, 5 leaves).",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"preset": "console_edge", "region": (0, 150, 320, 180), "rim_ramp": "planet_day"},
        {"preset": "plant", "region": (230, 110, 300, 180), "detail": 0.8},
        {"preset": "custom", "sprite": "train_distant", "region": (20, 160, 320, 180)},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, InteriorSilhouettes.Params)
        self._check_ramps(sc, "ramp", "rim_ramp")
        x0, y0, x1, y1 = _region(sc, p.region, self.effect_name)
        rng = sc.rng(self.name)
        rw, rh = x1 - x0, y1 - y0
        local = np.zeros((rh, rw), dtype=np.bool_)
        det = float(p.detail)
        if p.preset == "console_edge":
            _console_edge(local, det, rng)
        elif p.preset == "seat_back":
            _seat_back(local)
        elif p.preset == "shelf_edge":
            _shelf_edge(local, det, rng)
        elif p.preset == "plant":
            _plant(local, det, rng)
        elif p.preset == "sill":
            _sill(local)
        else:  # custom
            if p.sprite is None:
                raise EffectParamError(f"{self.effect_name}: preset='custom' needs a sprite")
            try:
                spr = sc.sprites.silhouette(p.sprite)
            except KeyError as e:
                raise EffectParamError(f"{self.effect_name}: {e}") from None
            tmp = np.zeros((rh, rw, 4), dtype=np.float32)
            blit(tmp, spr, 0, 0)
            local = tmp[..., 3] > 0

        mask = np.zeros((sc.h, sc.w), dtype=np.bool_)
        mask[y0:y1, x0:x1] = local
        body = _entry(sc, p.ramp, p.color_index)
        buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        buf[mask, :3] = body
        buf[mask, 3] = 1.0
        rim = np.zeros_like(mask)
        if p.rim_ramp is not None:
            top = mask.copy()
            top[1:, :] &= ~mask[:-1, :]  # mask pixels whose upper neighbour is empty
            rim = top.copy()
            for _ in range(int(p.rim_px) - 1):
                below = np.zeros_like(rim)
                below[1:, :] = rim[:-1, :]
                rim |= below & mask
            buf[rim, :3] = _entry(sc, p.rim_ramp, p.rim_index)
        self.mask = mask
        self.rim = rim
        self.bbox = (x0, y0, x1, y1)
        self.buf = buf

    def draw(self, fc: FrameCtx) -> RGBA:
        return self.buf


def _console_edge(m: BoolMask, detail: float, rng: np.random.Generator) -> None:
    """Console silhouette: a desk mass whose top edge steps up on one half, 2–3 raised blocks of
    different heights, a small angled panel on one side (1 px rise per 2 columns toward the
    outer edge), 1-px bumps as buttons (``detail``) and a couple of 1-px vent slots."""
    rh, rw = m.shape
    desk_h = max(2, round(rh * 0.4))  # solid desk mass at the bottom
    desk_top = rh - desk_h
    head = desk_top  # rows available above the desk
    top = np.full(rw, desk_top, dtype=np.int64)
    right_side = int(rng.integers(0, 2)) == 1  # side of the angled panel / raised half

    # stepped desk edge: the half away from the panel is raised by 1–2 px
    if head >= 1 and rw >= 4:
        jitter = int(rng.integers(-(rw // 8), rw // 8 + 1)) if rw >= 16 else 0
        split = int(np.clip(rw // 2 + jitter, 1, rw - 1))
        step = min(head, 1 + int(rng.integers(0, 2)))
        if right_side:
            top[:split] -= step
        else:
            top[split:] -= step

    # angled panel on one side, rising toward the outer edge
    panel_w = int(np.clip(rw // 10, 4, max(4, rw // 3)))
    panel_w = min(panel_w, rw)
    rise = np.arange(panel_w, dtype=np.int64) // 2
    if not right_side:
        rise = rise[::-1]
    px0 = rw - panel_w if right_side else 0
    if head >= 2 and rw >= 8:
        top[px0 : px0 + panel_w] = np.maximum(top[px0 : px0 + panel_w] - rise, 0)

    # 2–3 raised blocks of distinct heights, one per slot of the width left free by the panel
    n_blocks = 2 if detail < 0.34 else 3
    frac = np.array([0.3, 0.5, 0.7])
    rng.shuffle(frac)
    heights = np.maximum(1, np.rint(frac[:n_blocks] * head)).astype(np.int64)
    free0, free1 = (1, px0 - 1) if right_side else (px0 + panel_w + 1, rw - 1)
    slot_w = (free1 - free0) // n_blocks
    blocks: list[tuple[int, int]] = []
    if head >= 2 and slot_w >= 6:
        for i in range(n_blocks):
            bw = int(rng.integers(max(3, slot_w * 2 // 5), max(4, slot_w * 7 // 10) + 1))
            bx = free0 + i * slot_w + int(rng.integers(1, max(2, slot_w - bw)))
            bx1 = min(free1, bx + bw)
            top[bx:bx1] = np.minimum(top[bx:bx1], desk_top - heights[i])
            blocks.append((bx, bx1))

    # buttons: 1-px bumps on top of blocks (more with detail)
    n_buttons = round(detail * 6)
    for k in range(n_buttons):
        if not blocks:
            break
        bx, bx1 = blocks[k % len(blocks)]
        if bx1 - bx < 5:
            continue
        x = int(rng.integers(bx + 1, bx1 - 2))
        w = int(rng.integers(1, 3))
        top[x : x + w] = np.maximum(top[x : x + w] - 1, 0)

    ys = np.arange(rh)[:, None]
    m[:] = ys >= top[None, :]

    # a couple of 1-px vent slots in the desk front (never on the bottom row)
    slot_row = desk_top + 2
    if slot_row < rh - 1 and rw >= 16:
        for _ in range(2):
            sw = int(rng.integers(6, max(7, min(16, rw // 6)) + 1))
            sx = int(rng.integers(1, rw - sw))
            m[slot_row, sx : sx + sw] = False


def _seat_back(m: BoolMask) -> None:
    """Headrest dome over the middle of the region; shoulders at 45 % height on both sides."""
    rh, rw = m.shape
    xs = np.arange(rw, dtype=np.float32)
    cx = (rw - 1) / 2.0
    half = max(rw * 0.35, 1.0)
    u = np.clip((xs - cx) / half, -1.0, 1.0)
    dome = np.floor(rh * 0.45 * (1.0 - np.sqrt(1.0 - u * u))).astype(np.int64)
    shoulder = int(rh * 0.45)
    top = np.where(np.abs(xs - cx) <= half, dome, shoulder)
    ys = np.arange(rh)[:, None]
    m[:] = ys >= top[None, :]


def _shelf_edge(m: BoolMask, detail: float, rng: np.random.Generator) -> None:
    """Board in the lower part of the region; objects of random width/height stand on it."""
    rh, rw = m.shape
    board_top = max(1, rh - max(2, rh // 4))
    m[board_top:, :] = True
    n_obj = round(detail * 6)
    if n_obj == 0 or rw < 12:
        return
    # objects spread over the board: random slot per object, random width/height inside it
    slots = np.sort(rng.choice(max(1, rw // 12), size=min(n_obj, max(1, rw // 12)), replace=False))
    for slot in slots:
        x = int(slot) * 12 + int(rng.integers(0, 4))
        ow = int(rng.integers(4, 11))
        oh = int(rng.integers(max(2, board_top // 3), max(3, board_top)))
        top = max(0, board_top - oh)
        if rng.integers(0, 2) == 1 and ow >= 4:  # bottle: narrow neck on top
            neck = max(1, ow // 3)
            m[top : top + max(1, oh // 3), x + (ow - neck) // 2 : x + (ow + neck) // 2] = True
            m[top + max(1, oh // 3) : board_top, x : x + ow] = True
        else:  # book / box
            m[top:board_top, x : x + ow] = True


def _plant(m: BoolMask, detail: float, rng: np.random.Generator) -> None:
    """A pot at the bottom and 3–5 tapered leaf spikes fanning out from its rim."""
    rh, rw = m.shape
    pot_h = max(2, rh // 5)
    pot_w = max(3, rw // 3)
    cx = rw // 2
    m[rh - pot_h :, max(0, cx - pot_w // 2) : min(rw, cx + (pot_w + 1) // 2)] = True
    n_leaves = 3 + round(detail * 2)
    base_y = rh - pot_h
    angles = np.linspace(-0.9, 0.9, n_leaves) + rng.uniform(-0.12, 0.12, n_leaves)
    lengths = (base_y * rng.uniform(0.6, 1.0, n_leaves)).astype(np.int64)
    ys = np.arange(rh)
    for ang, length in zip(angles, lengths, strict=True):
        length = max(2, int(length))
        rows = ys[(ys >= base_y - length) & (ys < base_y)]
        t = (base_y - rows) / length  # 0 at the base, 1 at the tip
        lean = np.tan(float(ang)) * length
        xc = cx + lean * t * (0.6 + 0.4 * t)  # slight outward curve
        halfw = 0.5 + 2.0 * (1.0 - t) ** 1.5  # ~5 px wide at the base, 1 px at the tip
        left = np.clip(np.rint(xc - halfw).astype(np.int64), 0, rw)
        right = np.clip(np.rint(xc + halfw).astype(np.int64) + 1, 0, rw)
        for r, a, b in zip(rows, left, right, strict=True):
            m[r, a:b] = True


def _sill(m: BoolMask) -> None:
    """Flat board with 45° chamfered top corners."""
    rh, rw = m.shape
    top = max(0, rh // 4)
    c = max(1, min(3, (rh - top) // 2, rw // 4))
    m[top:, :] = True
    for i in range(c):
        inset = c - i
        m[top + i, :inset] = False
        m[top + i, rw - inset :] = False


# ==================================================================================== LEDs
@register_effect(
    name="indicator_leds",
    stacks={Stack.INTERIOR},
    tags={"interior", "led", "lights", "micro", "blink"},
    summary="Small console LEDs blinking or breathing with integer cycle counts; optional "
    "one-ring stepped glow.",
)
class IndicatorLeds(Effect):
    """Positions, cycle assignment and phase offsets are drawn in ``setup``; ``draw`` evaluates
    one periodic value per LED and scatters exact ramp entries."""

    class Params(EffectParams):
        count: int = Field(
            6, ge=1, le=64, description="Number of LEDs (clamped to what fits in region)."
        )
        region: BBox | None = Field(
            None,
            description="x0,y0,x1,y1 base-px box the LEDs are placed in (half-open); None = "
            "bottom sixth of the frame. Put it on a console/hull surface, not over the aperture.",
        )
        blink_cycles: list[IntCycles] = Field(
            [3, 4, 6, 8],
            min_length=1,
            max_length=16,
            description="Integer cycles per loop; each LED takes one entry (round-robin, then "
            "shuffled). Small coprime values (3, 4, 6, 8) avoid a mechanical feel. 0 = that "
            "LED never changes.",
        )
        ramp: RampName = Field(
            "led",
            description="Palette ramp: entry 0 = LED off, last entry = LED on, entry 1 (or one "
            "below the current level) = glow ring.",
        )
        size: Literal[1, 2] = Field(1, description="LED side in base px (1×1 or 2×2).")
        duty: float = Field(
            0.5, ge=0.05, le=0.95, description="Blink mode: fraction of each cycle the LED is on."
        )
        glow: bool = Field(
            True, description="Draw one stepped ring (one ramp entry darker) around lit LEDs."
        )
        mode: Literal["blink", "breathe"] = Field(
            "blink",
            description="blink = hard on/off with ``duty``; breathe = steps up and down through "
            "all ramp entries with a triangle wave.",
        )
        layout: Literal["grid", "random"] = Field(
            "grid",
            description="grid = evenly spaced rows/columns filling region; random = scattered "
            "on a coarse lattice (no overlaps).",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"count": 9, "region": (60, 158, 200, 172), "blink_cycles": [3, 4, 6, 8], "ramp": "led"},
        {"count": 4, "region": (240, 160, 300, 176), "mode": "breathe", "blink_cycles": [2, 3]},
        {"count": 12, "region": (20, 150, 120, 180), "layout": "random", "size": 2, "glow": False},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, IndicatorLeds.Params)
        self._check_ramps(sc, "ramp")
        x0, y0, x1, y1 = _region(sc, p.region, self.effect_name)
        rng = sc.rng(self.name)
        size = int(p.size)
        rw, rh = x1 - x0, y1 - y0
        pitch = size + 2  # lattice pitch so glow rings never overlap another LED body
        gx = max(1, rw // pitch)
        gy = max(1, rh // pitch)
        count = min(int(p.count), gx * gy)
        if p.layout == "grid":
            cols = max(1, min(count, round(float(np.sqrt(count * rw / max(rh, 1))))))
            cols = min(cols, gx)
            rows = min(int(np.ceil(count / cols)), gy)
            count = min(count, cols * rows)
            i = np.arange(count)
            cx = x0 + ((i % cols) * 2 + 1) * rw // (2 * cols) - size // 2
            cy = y0 + ((i // cols) * 2 + 1) * rh // (2 * rows) - size // 2
        else:
            cells = rng.choice(gx * gy, size=count, replace=False)
            cx = x0 + (cells % gx) * pitch + 1
            cy = y0 + (cells // gx) * pitch + 1
        cx = np.clip(cx, x0, x1 - size).astype(np.int64)
        cy = np.clip(cy, y0, y1 - size).astype(np.int64)
        self.count = count
        self.xs, self.ys = cx, cy

        cyc = np.array([int(c) for c in p.blink_cycles], dtype=np.int64)
        k = cyc[np.arange(count) % len(cyc)]
        rng.shuffle(k)
        self.k = k
        self.offset = rng.integers(0, OFFSET_STEPS, size=count).astype(np.float64) / OFFSET_STEPS

        self.cols = sc.palette.ramp(p.ramp)
        self.kmax = len(self.cols) - 1

        # body pixels (size×size per LED) and glow ring pixels, each tagged with its LED index
        offs = np.arange(size)
        by = (cy[:, None, None] + offs[None, :, None] + 0 * offs[None, None, :]).reshape(-1)
        bx = (cx[:, None, None] + 0 * offs[None, :, None] + offs[None, None, :]).reshape(-1)
        self.body_src = np.repeat(np.arange(count), size * size)
        self.body_ys, self.body_xs = by, bx
        ring_offs = np.array(
            [(dy, dx) for dy in range(-1, size + 1) for dx in range(-1, size + 1)] + [],
            dtype=np.int64,
        )
        ring_offs = ring_offs[
            (ring_offs[:, 0] < 0)
            | (ring_offs[:, 0] >= size)
            | (ring_offs[:, 1] < 0)
            | (ring_offs[:, 1] >= size)
        ]
        ry = (cy[:, None] + ring_offs[None, :, 0]).reshape(-1)
        rx = (cx[:, None] + ring_offs[None, :, 1]).reshape(-1)
        src = np.repeat(np.arange(count), len(ring_offs))
        ok = (ry >= 0) & (ry < sc.h) & (rx >= 0) & (rx < sc.w)
        self.ring_ys, self.ring_xs, self.ring_src = ry[ok], rx[ok], src[ok]
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def levels(self, fc: FrameCtx) -> NDArray[np.intp]:
        """Ramp index per LED at ``fc`` (pure query used by tests)."""
        p = self.params
        assert isinstance(p, IndicatorLeds.Params)
        if p.mode == "blink":
            on = np.asarray(P.saw(fc.phase, self.k, self.offset), dtype=np.float64) < p.duty
            return np.where(on, self.kmax, 0).astype(np.intp)
        t = np.asarray(P.tri(fc.phase, self.k, self.offset), dtype=np.float32)
        return np.clip(np.rint((t + 1.0) * 0.5 * self.kmax), 0, self.kmax).astype(np.intp)

    def draw(self, fc: FrameCtx) -> RGBA:
        p = self.params
        assert isinstance(p, IndicatorLeds.Params)
        buf = self.buf
        buf[:] = 0.0
        idx = self.levels(fc)
        if p.glow and self.ring_ys.size:
            lvl = idx[self.ring_src]
            lit = lvl >= 1
            ys, xs = self.ring_ys[lit], self.ring_xs[lit]
            buf[ys, xs, :3] = self.cols[lvl[lit] - 1]
            buf[ys, xs, 3] = 1.0
        buf[self.body_ys, self.body_xs, :3] = self.cols[idx[self.body_src]]
        buf[self.body_ys, self.body_xs, 3] = 1.0
        return buf


# ============================================================================= light spill
@register_effect(
    name="light_spill",
    stacks={Stack.INTERIOR},
    tags={"interior", "light", "glow", "aperture"},
    summary="Directional exterior light on the hull just outside the aperture: stepped falloff "
    "rings, brighter on the side where a sibling layer is bright (sampled once at phi=0), "
    "painted as exact ramp entries at alpha 1 (NORMAL blend; never dithered).",
)
class LightSpill(Effect):
    """``setup`` precomputes the ring index map outside the aperture, splits the boundary into
    angular sectors around the aperture centre and samples the source layer **once** at frame 0
    to get one brightness per sector; ``draw`` maps ring × sector brightness to a ramp index.

    The sampling is static by design (no per-frame source draw, hence no flicker and no
    dependency on the source's motion); ``pulse_cycles`` is the only animation.
    """

    class Params(EffectParams):
        source_layer: str | None = Field(
            None,
            description="Name of an exterior layer (e.g. the planet) whose brightness inside "
            "the aperture drives the spill per angular sector, sampled once at phi=0 (static). "
            "None = uniform spill all around the opening.",
        )
        strength: float = Field(
            0.25,
            ge=0.0,
            le=1.0,
            description="Intensity of the innermost ring in the brightest sector; the ramp "
            "index is round(intensity × (len(ramp) − 1)), so 0.3 with a 4-entry ramp lights "
            "the inner rings with entry 1 and 0.85 reaches the lightest entry.",
        )
        falloff_px: int = Field(
            40, ge=1, le=200, description="Distance from the aperture edge where the spill ends."
        )
        steps: int = Field(4, ge=1, le=8, description="Number of stepped intensity rings.")
        inner_px: int = Field(
            0,
            ge=0,
            le=64,
            description="Skip this many px just outside the opening (set it to the "
            "aperture_frame thickness so the bevel keeps its rings and the spill lands on the "
            "hull wall and props behind it).",
        )
        sectors: int = Field(
            24,
            ge=4,
            le=72,
            description="Angular sectors around the aperture centre; each ring pixel takes the "
            "brightness of the source seen through the opening in its sector.",
        )
        ramp: RampName | None = Field(
            None,
            description="Ramp whose entries are painted (entry 0 = no spill, last = brightest); "
            "None = ``hull_ramp``, so the spill reads as lit hull.",
        )
        hull_ramp: RampName = Field(
            "hull", description="Ramp used when ``ramp`` is None (the hull's own ramp)."
        )
        pulse_cycles: IntCycles = Field(
            0,
            description="Slow ±20 % intensity pulse (ramp index moves at most one entry), "
            "integer cycles per loop; 0 = steady (fully static layer).",
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"strength": 0.3, "falloff_px": 40, "steps": 4},
        {"strength": 0.85, "falloff_px": 24, "steps": 3, "ramp": "city", "pulse_cycles": 2},
        {"strength": 0.6, "falloff_px": 36, "steps": 3, "sectors": 12},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, LightSpill.Params)
        self._check_ramps(sc, "ramp", "hull_ramp")
        mask = sc.aperture.mask
        fall = int(p.falloff_px)
        steps = int(p.steps)
        n_sec = int(p.sectors)
        cx, cy = sc.aperture.center
        skip = int(p.inner_px)
        dist = distance_outside(mask, fall + skip)
        band = (dist >= 1 + skip) & (dist <= fall + skip)
        self.band_ys, self.band_xs = np.nonzero(band)
        ring = ((dist[band] - 1 - skip) * steps // fall).astype(np.float32)  # 0 = innermost
        band_sec = _sector_of(self.band_ys, self.band_xs, cx, cy, n_sec)

        # sampling pixels: inside the aperture, within SAMPLE_PX of its edge, by sector
        inner = distance_outside(~mask, SAMPLE_PX)
        samp = mask & (inner >= 1) & (inner <= SAMPLE_PX)
        samp_ys, samp_xs = np.nonzero(samp)
        samp_sec = _sector_of(samp_ys, samp_xs, cx, cy, n_sec)
        self.samp_ys, self.samp_xs = samp_ys, samp_xs

        self.source: Layer | None = None
        if p.source_layer is not None:
            try:
                src = self.sibling(p.source_layer)
            except KeyError as e:
                raise EffectParamError(f"{self.effect_name}: {e}") from None
            if not isinstance(src, Layer):
                raise EffectParamError(
                    f"{self.effect_name}: source_layer {p.source_layer!r} is not a Layer"
                )
            order = list(getattr(self, "_siblings", {}))
            if order.index(p.source_layer) > order.index(self.name):
                # Sibling listed after us: its setup is deterministic and idempotent (D-017),
                # so running it early yields exactly the state setup_items will build later.
                src.setup(sc)
            self.source = src
            self.sector_brightness = self._sample(sc, src, samp_ys, samp_xs, samp_sec, n_sec)
        else:
            self.sector_brightness = np.ones(n_sec, dtype=np.float32)

        # static intensity per band pixel before strength/pulse: (1 − k/steps) · b_s
        self.base = (1.0 - ring / np.float32(steps)) * self.sector_brightness[band_sec]
        ramp_name = p.ramp if p.ramp is not None else p.hull_ramp
        self.cols = np.asarray(sc.palette.ramp(ramp_name), dtype=np.float32)
        self.kmax = len(self.cols) - 1
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)
        if int(p.pulse_cycles) == 0:
            self._paint(self.buf, self.indices(sc.frame(0)))

    @staticmethod
    def _sample(
        sc: SceneCtx,
        src: Layer,
        ys: NDArray[np.intp],
        xs: NDArray[np.intp],
        samp_sec: NDArray[np.intp],
        n_sec: int,
    ) -> NDArray[np.float32]:
        """Per-sector brightness in [0, 1]: alpha-weighted Rec.709 luma of the source at frame 0
        over the sampling pixels of each sector (transparent = dark), brightest sector = 1."""
        if ys.size == 0:
            return np.zeros(n_sec, dtype=np.float32)
        out = np.asarray(src.draw(sc.frame(0)), dtype=np.float32)
        px = out[ys, xs]
        luma = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
        flux = np.bincount(samp_sec, weights=luma * px[:, 3], minlength=n_sec)
        count = np.bincount(samp_sec, minlength=n_sec).astype(np.float64)
        b = np.divide(flux, count, out=np.zeros(n_sec), where=count > 0)
        peak = float(b.max())
        if peak <= 1e-6:
            return np.zeros(n_sec, dtype=np.float32)
        return (b / peak).astype(np.float32)

    def indices(self, fc: FrameCtx) -> NDArray[np.intp]:
        """Ramp index per band pixel at ``fc`` (pure query used by tests)."""
        p = self.params
        assert isinstance(p, LightSpill.Params)
        pulse = 1.0 + 0.2 * P.osc(fc.phase, p.pulse_cycles) if int(p.pulse_cycles) else 1.0
        inten = self.base * np.float32(float(p.strength) * pulse)
        return np.clip(np.rint(inten * self.kmax), 0, self.kmax).astype(np.intp)

    def _paint(self, buf: RGBA, idx: NDArray[np.intp]) -> None:
        lit = idx >= 1
        ys, xs = self.band_ys[lit], self.band_xs[lit]
        buf[ys, xs, :3] = self.cols[idx[lit]]
        buf[ys, xs, 3] = 1.0

    def draw(self, fc: FrameCtx) -> RGBA:
        p = self.params
        assert isinstance(p, LightSpill.Params)
        buf = self.buf
        if int(p.pulse_cycles) == 0:
            return buf  # fully static: painted once in setup
        buf[:] = 0.0
        self._paint(buf, self.indices(fc))
        return buf


def _sector_of(
    ys: NDArray[np.intp], xs: NDArray[np.intp], cx: int, cy: int, n_sec: int
) -> NDArray[np.intp]:
    """Angular sector index (0..n_sec-1) of each pixel around ``(cx, cy)``."""
    ang = np.arctan2(ys.astype(np.float64) - cy, xs.astype(np.float64) - cx)  # (-π, π]
    return (np.floor((ang + np.pi) / (2.0 * np.pi) * n_sec).astype(np.intp)) % n_sec
