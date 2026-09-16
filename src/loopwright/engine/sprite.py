"""ASCII sprites and integer-coordinate blitting (ARCHITECTURE §7.6, I4)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from loopwright.engine.palette import Palette

F32 = NDArray[np.float32]
Key = Mapping[str, tuple[str, int] | None]

_KEY_LINE = re.compile(r"^\s*#\s*key\s*:\s*(.*)$")
_KEY_ITEM = re.compile(r"^\s*(\S)\s*=\s*(transparent|([A-Za-z_][\w]*)\s*:\s*(-?\d+))\s*$")


@dataclass(frozen=True)
class Sprite:
    name: str
    rgba: F32  # (h, w, 4)
    cells: NDArray[np.str_]  # (h, w) the original key characters

    @property
    def h(self) -> int:
        return int(self.rgba.shape[0])

    @property
    def w(self) -> int:
        return int(self.rgba.shape[1])

    @property
    def mask(self) -> NDArray[np.bool_]:
        return self.rgba[..., 3] > 0

    def recolor(self, color: F32, alpha: float = 1.0) -> Sprite:
        """Same silhouette, single flat color (for distant silhouettes)."""
        out = np.zeros_like(self.rgba)
        m = self.mask
        out[m, :3] = np.asarray(color, dtype=np.float32)[:3]
        out[m, 3] = float(alpha)
        return Sprite(self.name, out, self.cells)

    def flipped(self) -> Sprite:
        return Sprite(self.name, np.ascontiguousarray(self.rgba[:, ::-1]), self.cells[:, ::-1])

    @staticmethod
    def parse_key(text: str) -> tuple[dict[str, tuple[str, int] | None], list[str]]:
        key: dict[str, tuple[str, int] | None] = {".": None}
        rows: list[str] = []
        for raw in text.splitlines():
            line = raw.rstrip("\n")
            m = _KEY_LINE.match(line)
            if m:
                for item in m.group(1).split(";"):
                    if not item.strip():
                        continue
                    im = _KEY_ITEM.match(item)
                    if not im:
                        raise ValueError(f"bad sprite key item {item!r}")
                    ch = im.group(1)
                    key[ch] = (
                        None if im.group(2) == "transparent" else (im.group(3), int(im.group(4)))
                    )
                continue
            if line.strip().startswith("#") or not line.strip():
                continue
            rows.append(line.rstrip())
        if not rows:
            raise ValueError("sprite has no rows")
        return key, rows

    @classmethod
    def from_ascii(
        cls,
        text: str,
        key: Key | None = None,
        palette: Palette | None = None,
        name: str = "sprite",
        ramp_map: Mapping[str, str] | None = None,
    ) -> Sprite:
        """Build from the text format; ``key`` overrides/extends the ``# key:`` header."""
        parsed, rows = cls.parse_key(text)
        if key:
            parsed.update(key)
        w = max(len(r) for r in rows)
        h = len(rows)
        cells = np.full((h, w), ".", dtype="<U1")
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch == " ":
                    ch = "."
                cells[y, x] = ch
                if ch not in parsed:
                    raise ValueError(f"sprite {name!r}: character {ch!r} not in key")
                entry = parsed[ch]
                if entry is None:
                    continue
                ramp, idx = entry
                if ramp_map and ramp in ramp_map:
                    ramp = ramp_map[ramp]
                if palette is None:
                    raise ValueError(f"sprite {name!r} uses ramp colors but no palette was given")
                rgba[y, x, :3] = palette.color(ramp, idx)
                rgba[y, x, 3] = 1.0
        return cls(name, rgba, cells)


def blit(
    buf: F32, sprite: Sprite, x: int, y: int, flip_x: bool = False, opacity: float = 1.0
) -> None:
    """Alpha-composite ``sprite`` into ``buf`` (H,W,4) at integer top-left (x, y); clips to bounds."""
    x, y = int(x), int(y)
    src = sprite.rgba[:, ::-1] if flip_x else sprite.rgba
    H, W = buf.shape[:2]
    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    w = min(src.shape[1] - sx0, W - dx0)
    h = min(src.shape[0] - sy0, H - dy0)
    if w <= 0 or h <= 0:
        return
    s = src[sy0 : sy0 + h, sx0 : sx0 + w]
    d = buf[dy0 : dy0 + h, dx0 : dx0 + w]
    a = (s[..., 3:4] * float(opacity)).astype(np.float32)
    out_a = a + d[..., 3:4] * (1 - a)
    safe = np.where(out_a > 0, out_a, 1.0)
    d[..., :3] = (s[..., :3] * a + d[..., :3] * d[..., 3:4] * (1 - a)) / safe
    d[..., 3:4] = out_a


class SpriteBank:
    """Loads shared sprites from ``assets/sprites/<name>.txt`` and inline registrations."""

    def __init__(self, palette: Palette, directory: Path | None = None) -> None:
        self.palette = palette
        self.directory = directory
        self._cache: dict[str, Sprite] = {}
        self._inline: dict[str, str] = {}

    def register(self, name: str, text: str) -> None:
        self._inline[name] = text
        self._cache.pop(name, None)

    def names(self) -> list[str]:
        names = set(self._inline)
        if self.directory and self.directory.is_dir():
            names.update(p.stem for p in self.directory.glob("*.txt"))
        return sorted(names)

    def has(self, name: str) -> bool:
        return name in self._inline or bool(
            self.directory and (self.directory / f"{name}.txt").is_file()
        )

    def get(self, name: str, ramp_map: Mapping[str, str] | None = None) -> Sprite:
        cache_key = name if not ramp_map else f"{name}|{sorted(ramp_map.items())}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        if name in self._inline:
            text = self._inline[name]
        elif self.directory and (self.directory / f"{name}.txt").is_file():
            text = (self.directory / f"{name}.txt").read_text()
        else:
            raise KeyError(f"unknown sprite {name!r}; available: {', '.join(self.names())}")
        spr = Sprite.from_ascii(text, palette=self.palette, name=name, ramp_map=ramp_map)
        self._cache[cache_key] = spr
        return spr

    def silhouette(self, name: str) -> Sprite:
        """Shape only (mask), independent of the sprite's ramp references."""
        if name in self._inline:
            text = self._inline[name]
        elif self.directory and (self.directory / f"{name}.txt").is_file():
            text = (self.directory / f"{name}.txt").read_text()
        else:
            raise KeyError(f"unknown sprite {name!r}; available: {', '.join(self.names())}")
        parsed, rows = Sprite.parse_key(text)
        w = max(len(r) for r in rows)
        h = len(rows)
        cells = np.full((h, w), ".", dtype="<U1")
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch in (" ", "."):
                    continue
                cells[y, x] = ch
                if parsed.get(ch, "opaque") is not None:
                    rgba[y, x, 3] = 1.0
        return Sprite(name, rgba, cells)
