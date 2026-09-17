"""INTERIOR-stack effects (ARCHITECTURE §7.7): ``interior_silhouettes``, ``indicator_leds``,
``light_spill``.

All three are unclipped (they sit in ``Stack.INTERIOR``) and paint exact palette entries.
``interior_silhouettes`` is static (buffer built in ``setup``); ``indicator_leds`` scatters a
few dozen LEDs per frame; ``light_spill`` samples a sibling exterior layer through the aperture
and tints the hull just outside it with stepped rings.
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
from loopwright.engine.palette import srgb_to_oklab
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
            description="Shape family: console_edge = stepped desk edge with a few raised "
            "button blocks; seat_back = rounded headrest dome; shelf_edge = flat board with "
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
    """Stepped desk edge: 2–4 plateaus rising toward one side, with raised button blocks."""
    rh, rw = m.shape
    xs = np.arange(rw)
    steps = 2 + round(detail * 2)
    head = min(4, rh // 4)  # headroom so buttons on the highest plateau stay inside the region
    edge_h = max(2, rh // 3)  # the edge band occupies the top third; the rest is solid desk
    rise = rng.integers(0, 2) == 1  # rising to the right or to the left
    level = np.minimum(xs * steps // max(rw, 1), steps - 1)
    if not rise:
        level = steps - 1 - level
    top = head + edge_h - (level + 1) * edge_h // steps  # row of the desk top per column
    ys = np.arange(rh)[:, None]
    m[:] = ys >= top[None, :]
    n_buttons = round(detail * 8)
    if n_buttons and rw >= 8:
        bx = np.sort(rng.choice(np.arange(2, rw - 5), size=min(n_buttons, rw - 7), replace=False))
        for x in bx:
            bw = int(rng.integers(3, 7))
            bh = int(rng.integers(2, 5))
            t = int(top[x])
            m[max(0, t - bh) : t, x : min(rw, x + bw)] = True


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
    summary="Exterior light spilling onto the hull just outside the aperture: stepped falloff "
    "rings tinted by a sibling layer's color seen through the opening (SCREEN blend).",
)
class LightSpill(Effect):
    """``setup`` precomputes the ring index map outside the aperture and the sampling pixels
    inside it; ``draw`` (optionally) samples the source layer and paints one snapped color."""

    class Params(EffectParams):
        source_layer: str | None = Field(
            None,
            description="Name of an exterior layer (e.g. the planet) whose colors inside the "
            "aperture drive the tint each frame. None = constant tint from the last entry of "
            "``ramp`` (or the brightest palette color).",
        )
        strength: float = Field(
            0.25, ge=0.0, le=1.0, description="Alpha of the innermost ring (0.15–0.35 is subtle)."
        )
        falloff_px: int = Field(
            40, ge=1, le=200, description="Distance from the aperture edge where the spill ends."
        )
        steps: int = Field(4, ge=1, le=8, description="Number of stepped alpha rings.")
        ramp: RampName | None = Field(
            None,
            description="Ramp whose nearest entry replaces the sampled source color; None = "
            "snap to the nearest palette color instead.",
        )
        pulse_cycles: IntCycles = Field(
            0, description="Slow ±20 % alpha pulse, integer cycles per loop; 0 = steady."
        )

    EXAMPLES: ClassVar[list[dict[str, Any]]] = [
        {"strength": 0.22, "falloff_px": 40, "steps": 4},
        {"strength": 0.3, "falloff_px": 24, "steps": 3, "ramp": "city", "pulse_cycles": 2},
    ]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        assert isinstance(p, LightSpill.Params)
        self._check_ramps(sc, "ramp")
        mask = sc.aperture.mask
        fall = int(p.falloff_px)
        dist = distance_outside(mask, fall)
        band = (dist >= 1) & (dist <= fall)
        ring = (dist - 1) * int(p.steps) // fall  # 0 = next to the opening
        self.band = band
        self.ring_alpha = np.zeros((sc.h, sc.w), dtype=np.float32)
        self.ring_alpha[band] = 1.0 - ring[band].astype(np.float32) / np.float32(p.steps)
        # sampling pixels: inside the aperture, within SAMPLE_PX of its edge
        inner = distance_outside(~mask, SAMPLE_PX)
        samp = mask & (inner >= 1) & (inner <= SAMPLE_PX)
        self.samp_ys, self.samp_xs = np.nonzero(samp)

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
            self.source = src

        cands = sc.palette.ramp(p.ramp) if p.ramp is not None else sc.palette.colors
        self.cands = np.asarray(cands, dtype=np.float32)
        self.cands_lab = srgb_to_oklab(self.cands)
        if p.ramp is not None:
            self.fallback = self.cands[-1]
        else:
            lum = 0.2126 * cands[:, 0] + 0.7152 * cands[:, 1] + 0.0722 * cands[:, 2]
            self.fallback = self.cands[int(np.argmax(lum))]
        self.buf = np.zeros((sc.h, sc.w, 4), dtype=np.float32)

    def snap(self, rgb: F32) -> F32:
        """Nearest candidate color (OKLab distance) — always an exact palette entry."""
        lab = srgb_to_oklab(np.asarray(rgb, dtype=np.float32))
        d = ((self.cands_lab - lab[None, :]) ** 2).sum(-1)
        out: F32 = self.cands[int(np.argmin(d))]
        return out

    def tint(self, fc: FrameCtx) -> tuple[F32, bool]:
        """``(color, lit)``: the snapped spill color and whether the source emits any light."""
        if self.source is None:
            return self.fallback, True
        out = self.source.draw(fc)
        a = out[self.samp_ys, self.samp_xs, 3]
        wsum = float(a.sum())
        if wsum <= 1e-6:
            return self.fallback, False
        c = out[self.samp_ys, self.samp_xs, :3]
        mean = (c * a[:, None]).sum(0) / np.float32(wsum)
        return self.snap(mean), True

    def draw(self, fc: FrameCtx) -> RGBA:
        p = self.params
        assert isinstance(p, LightSpill.Params)
        buf = self.buf
        buf[:] = 0.0
        color, lit = self.tint(fc)
        if not lit:
            return buf
        mod = np.float32(1.0 + 0.2 * P.osc(fc.phase, p.pulse_cycles))
        alpha = np.minimum(self.ring_alpha * (np.float32(p.strength) * mod), np.float32(1.0))
        band = self.band
        buf[band, :3] = color
        buf[band, 3] = alpha[band]
        return buf
