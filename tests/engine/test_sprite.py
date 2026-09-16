"""ASCII sprites, blitting and the sprite bank (ARCHITECTURE §7.6, I4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.helpers import RAMPS

from loopwright.engine.palette import Palette
from loopwright.engine.sprite import Sprite, SpriteBank, blit

SHIP = """\
# key: . = transparent ; a = hull:1 ; b = hull:3 ; c = led:-1
..aaaa..
.abbbba.
aabccbaa
"""


@pytest.fixture(scope="module")
def pal() -> Palette:
    return Palette(RAMPS)


# --------------------------------------------------------------------------------- parse_key
def test_parse_key_header_and_rows() -> None:
    key, rows = Sprite.parse_key(SHIP)
    assert key == {".": None, "a": ("hull", 1), "b": ("hull", 3), "c": ("led", -1)}
    assert rows == ["..aaaa..", ".abbbba.", "aabccbaa"]


def test_parse_key_ignores_comments_blank_lines_and_trailing_space() -> None:
    text = "# key: x = led:0 ; . = transparent\n\n# a comment\nx.x   \n\n.x.\n"
    key, rows = Sprite.parse_key(text)
    assert key == {".": None, "x": ("led", 0)}
    assert rows == ["x.x", ".x."]


@pytest.mark.parametrize("item", ["a = hull", "a hull:1", "ab = hull:1", "a = hull:x", "a = :1"])
def test_parse_key_bad_item_raises(item: str) -> None:
    with pytest.raises(ValueError, match="bad sprite key item"):
        Sprite.parse_key(f"# key: {item}\nxx\n")


def test_parse_key_no_rows_raises() -> None:
    with pytest.raises(ValueError, match="no rows"):
        Sprite.parse_key("# key: a = hull:1\n\n")


# -------------------------------------------------------------------------------- from_ascii
def test_from_ascii_sizes_colors_alpha(pal: Palette) -> None:
    s = Sprite.from_ascii(SHIP, palette=pal, name="ship")
    assert (s.h, s.w) == (3, 8) and s.rgba.shape == (3, 8, 4) and s.rgba.dtype == np.float32
    assert s.name == "ship"
    assert np.array_equal(s.rgba[0, 2, :3], pal.color("hull", 1)) and s.rgba[0, 2, 3] == 1.0
    assert np.array_equal(s.rgba[1, 2, :3], pal.color("hull", 3))
    assert np.array_equal(s.rgba[2, 3, :3], pal.color("led", -1))
    assert s.rgba[0, 0, 3] == 0.0 and np.all(s.rgba[0, 0] == 0)
    assert s.cells[0, 0] == "." and s.cells[2, 3] == "c"
    assert s.mask.sum() == 4 + 6 + 8
    assert s.mask.dtype == np.bool_


def test_from_ascii_ragged_rows_padded_and_spaces_transparent(pal: Palette) -> None:
    text = "# key: a = hull:0\na\naaa\n a a\n"
    s = Sprite.from_ascii(text, palette=pal)
    assert (s.h, s.w) == (3, 4)
    assert s.rgba[0, 1:, 3].tolist() == [0.0, 0.0, 0.0]
    assert s.cells[0, 3] == "." and s.cells[2, 0] == "."
    assert s.rgba[2, :, 3].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_from_ascii_unknown_character_raises(pal: Palette) -> None:
    with pytest.raises(ValueError, match="'z' not in key"):
        Sprite.from_ascii("# key: a = hull:0\naz\n", palette=pal)


def test_from_ascii_missing_palette_raises_only_when_colors_used() -> None:
    with pytest.raises(ValueError, match="no palette"):
        Sprite.from_ascii(SHIP)
    s = Sprite.from_ascii("# key: x = transparent\nx.x\n")
    assert (s.h, s.w) == (1, 3) and not s.mask.any()


def test_from_ascii_key_argument_extends_header(pal: Palette) -> None:
    s = Sprite.from_ascii("ab\n", key={"a": ("led", 0), "b": None}, palette=pal)
    assert np.array_equal(s.rgba[0, 0, :3], pal.color("led", 0)) and s.rgba[0, 1, 3] == 0.0
    # the argument overrides the header for the same character
    s2 = Sprite.from_ascii(SHIP, key={"a": ("led", 0)}, palette=pal)
    assert np.array_equal(s2.rgba[0, 2, :3], pal.color("led", 0))


def test_from_ascii_ramp_map(pal: Palette) -> None:
    s = Sprite.from_ascii(SHIP, palette=pal, ramp_map={"hull": "planet_day"})
    assert np.array_equal(s.rgba[0, 2, :3], pal.color("planet_day", 1))
    assert np.array_equal(s.rgba[1, 2, :3], pal.color("planet_day", 3))
    assert np.array_equal(s.rgba[2, 3, :3], pal.color("led", -1))  # unmapped ramp untouched
    with pytest.raises(KeyError):
        Sprite.from_ascii(SHIP, palette=pal, ramp_map={"hull": "nope"})


def test_recolor_keeps_mask(pal: Palette) -> None:
    s = Sprite.from_ascii(SHIP, palette=pal)
    r = s.recolor(pal.color("star", 0), alpha=0.5)
    assert np.array_equal(r.mask, s.mask)
    assert np.all(r.rgba[r.mask, :3] == pal.color("star", 0))
    assert np.all(r.rgba[r.mask, 3] == 0.5)
    assert np.all(r.rgba[~r.mask] == 0)
    assert r.name == s.name and np.array_equal(r.cells, s.cells)


def test_flipped(pal: Palette) -> None:
    s = Sprite.from_ascii("# key: a = hull:0 ; b = led:0\nab.\n", palette=pal)
    f = s.flipped()
    assert np.array_equal(f.rgba, s.rgba[:, ::-1])
    assert f.cells[0].tolist() == [".", "b", "a"]
    assert f.rgba.flags["C_CONTIGUOUS"]
    assert np.array_equal(f.flipped().rgba, s.rgba)


# -------------------------------------------------------------------------------------- blit
def _solid(pal: Palette, w: int = 4, h: int = 3) -> Sprite:
    text = "# key: a = star:0\n" + "\n".join(["a" * w] * h) + "\n"
    return Sprite.from_ascii(text, palette=pal)


@pytest.mark.parametrize(
    ("x", "y", "expect"),
    [
        (0, 0, 12),
        (-2, 0, 6),  # left edge clip
        (8, 0, 6),  # right edge clip (W=10)
        (0, -1, 8),  # top edge clip
        (0, 4, 8),  # bottom edge clip (H=6)
        (-2, -1, 4),  # corner
        (-4, 0, 0),  # fully outside left
        (10, 0, 0),  # fully outside right
        (0, 6, 0),  # fully outside bottom
        (100, 100, 0),
    ],
)
def test_blit_clips_at_edges(pal: Palette, x: int, y: int, expect: int) -> None:
    buf = np.zeros((6, 10, 4), dtype=np.float32)
    blit(buf, _solid(pal), x, y)
    assert int((buf[..., 3] > 0).sum()) == expect
    # what was pasted is exactly the sprite's color at the right place
    if expect:
        ys, xs = np.nonzero(buf[..., 3])
        assert ys.min() == max(0, y) and xs.min() == max(0, x)
        assert np.all(buf[ys, xs, :3] == pal.color("star", 0))


def test_blit_onto_empty_copies_sprite_and_flip(pal: Palette) -> None:
    s = Sprite.from_ascii(SHIP, palette=pal)
    buf = np.zeros((10, 20, 4), dtype=np.float32)
    blit(buf, s, 5, 4)
    assert np.array_equal(buf[4:7, 5:13], s.rgba)
    buf2 = np.zeros((10, 20, 4), dtype=np.float32)
    blit(buf2, s, 5, 4, flip_x=True)
    assert np.array_equal(buf2[4:7, 5:13], s.rgba[:, ::-1])


def test_blit_alpha_composites_over_existing_content(pal: Palette) -> None:
    s = _solid(pal, 1, 1).recolor(np.array([1.0, 0.0, 0.0], dtype=np.float32), alpha=0.5)
    buf = np.zeros((1, 1, 4), dtype=np.float32)
    buf[0, 0] = [0.0, 0.0, 1.0, 1.0]  # opaque blue
    blit(buf, s, 0, 0)
    assert np.allclose(buf[0, 0], [0.5, 0.0, 0.5, 1.0])
    # over a half-transparent green, with opacity 0.5 (effective alpha 0.25)
    buf[0, 0] = [0.0, 1.0, 0.0, 0.5]
    blit(buf, s, 0, 0, opacity=0.5)
    a, da = 0.25, 0.5
    out_a = a + da * (1 - a)
    want = (np.array([1.0, 0.0, 0.0]) * a + np.array([0.0, 1.0, 0.0]) * da * (1 - a)) / out_a
    assert np.allclose(buf[0, 0, :3], want) and buf[0, 0, 3] == pytest.approx(out_a)
    # transparent sprite pixels leave the destination untouched
    buf[0, 0] = [0.2, 0.3, 0.4, 0.7]
    blit(buf, Sprite.from_ascii("# key: x = transparent\nx\n"), 0, 0)
    assert np.allclose(buf[0, 0], [0.2, 0.3, 0.4, 0.7])


# -------------------------------------------------------------------------------- SpriteBank
def test_bank_register_get_cache_names_has(pal: Palette, tmp_path: Path) -> None:
    bank = SpriteBank(pal, tmp_path)
    assert bank.names() == [] and not bank.has("ship")
    bank.register("ship", SHIP)
    assert bank.has("ship") and bank.names() == ["ship"]
    a = bank.get("ship")
    assert a is bank.get("ship")  # cached
    assert a.name == "ship" and (a.h, a.w) == (3, 8)
    b = bank.get("ship", ramp_map={"hull": "planet_day"})
    assert b is not a and np.array_equal(b.rgba[0, 2, :3], pal.color("planet_day", 1))
    assert b is bank.get("ship", ramp_map={"hull": "planet_day"})
    assert a is bank.get("ship")  # the plain entry is still cached separately
    # re-registering invalidates the cache
    bank.register("ship", "# key: a = hull:0\naa\n")
    c = bank.get("ship")
    assert c is not a and (c.h, c.w) == (1, 2)


def test_bank_unknown_lists_available(pal: Palette, tmp_path: Path) -> None:
    bank = SpriteBank(pal, tmp_path)
    bank.register("ship", SHIP)
    bank.register("bird", "# key: a = star:0\na\n")
    with pytest.raises(KeyError, match="bird, ship"):
        bank.get("whale")
    with pytest.raises(KeyError, match="unknown sprite 'whale'"):
        bank.silhouette("whale")


def test_bank_loads_from_directory(pal: Palette, tmp_path: Path) -> None:
    (tmp_path / "ship.txt").write_text(SHIP)
    (tmp_path / "notes.md").write_text("ignored")
    bank = SpriteBank(pal, tmp_path)
    assert bank.names() == ["ship"] and bank.has("ship")
    s = bank.get("ship")
    assert (s.h, s.w) == (3, 8) and np.array_equal(s.rgba[2, 3, :3], pal.color("led", -1))
    bank.register("inline", "# key: a = star:0\na\n")
    assert bank.names() == ["inline", "ship"]
    # no directory at all
    assert SpriteBank(pal, None).names() == [] and not SpriteBank(pal, None).has("ship")


def test_bank_silhouette(pal: Palette, tmp_path: Path) -> None:
    bank = SpriteBank(pal, tmp_path)
    bank.register("ship", SHIP)
    sil = bank.silhouette("ship")
    full = bank.get("ship")
    assert np.array_equal(sil.mask, full.mask)
    assert np.all(sil.rgba[..., :3] == 0)
    # characters mapped to transparent are holes; unknown characters count as opaque shape
    bank.register("odd", "# key: t = transparent\nt?x\n")
    o = bank.silhouette("odd")
    assert o.rgba[0, :, 3].tolist() == [0.0, 1.0, 1.0]
