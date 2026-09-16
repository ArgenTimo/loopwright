"""SceneSpec schema validation (ARCHITECTURE §9)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from tests.helpers import RAMPS, make_spec, make_spec_4k, spec_dict

from loopwright.engine.stacks import Stack
from loopwright.schema.spec import (
    Aperture,
    PaletteSpec,
    RenderCfg,
    SceneSpec,
    format_errors,
    validate_spec_file,
)


def _hex(i: int) -> str:
    return f"#{i:06x}"


def test_minimal_spec_validates() -> None:
    spec = make_spec()
    assert spec.n == 480 and spec.render.n == 480
    assert spec.layers_plan[0].stack == Stack.EXTERIOR_FAR
    assert spec.publish is None and spec.weather is None
    big = make_spec_4k()
    assert big.n == 1440 and big.render.scale == 8


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError, match="extra"):
        make_spec(bogus=1)
    with pytest.raises(ValidationError, match="extra"):
        make_spec(render={"gamma": 2.2})


# ------------------------------------------------------------------------------------ render
@pytest.mark.parametrize(
    ("render", "msg"),
    [
        ({"base_w": 480, "base_h": 270, "scale": 12}, "3840x2160"),
        ({"base_w": 320, "base_h": 180, "scale": 8}, "3840x2160"),
        ({"base_w": 320, "base_h": 270, "scale": 12}, "3840x2160"),
        ({"loop_seconds": 61}, "even"),
        ({"loop_seconds": 119}, "even"),
        ({"loop_seconds": 58}, "greater than or equal"),
        ({"loop_seconds": 242}, "less than or equal"),
        ({"fps": 10}, "8, 12 or 24"),
        ({"dither_strength": 1.5}, "less than or equal"),
        ({"scale": 6}, "8 or 12"),
    ],
)
def test_render_rules(render: dict, msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        make_spec(render=render)


def test_render_defaults_and_gop_rule_hold_for_all_valid_combos() -> None:
    cfg = RenderCfg()
    assert (cfg.base_w, cfg.base_h, cfg.scale, cfg.fps, cfg.loop_seconds) == (480, 270, 8, 12, 120)
    assert cfg.dither_strength == 0.35
    for fps in (8, 12, 24):
        for loop in range(60, 241, 2):
            c = RenderCfg(fps=fps, loop_seconds=loop)
            assert c.n % (2 * fps) == 0


# ---------------------------------------------------------------------------------- aperture
def test_aperture_bbox_required_unless_none() -> None:
    with pytest.raises(ValidationError, match="requires bbox"):
        Aperture(shape="circle")
    a = Aperture(shape="none")
    assert a.bbox is None and a.corner_radius == 0
    assert make_spec(aperture={"shape": "none", "bbox": None}).aperture.shape == "none"


@pytest.mark.parametrize(
    "bbox", [(300, 12, 30, 150), (30, 150, 300, 12), (30, 12, 30, 150), (-1, 0, 10, 10)]
)
def test_aperture_bbox_ordering(bbox: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValidationError, match="x0<x1"):
        Aperture(shape="rect", bbox=bbox)


@pytest.mark.parametrize("bbox", [(0, 0, 321, 180), (0, 0, 320, 181)])
def test_aperture_bbox_must_fit_base_resolution(bbox: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValidationError, match="exceeds base resolution"):
        make_spec(aperture={"shape": "rect", "bbox": bbox})
    assert make_spec(aperture={"shape": "rect", "bbox": (0, 0, 320, 180)}).aperture.bbox == (
        0,
        0,
        320,
        180,
    )


def test_aperture_bad_shape_and_negative_radius() -> None:
    with pytest.raises(ValidationError):
        Aperture(shape="hexagon", bbox=(0, 0, 10, 10))
    with pytest.raises(ValidationError):
        Aperture(shape="rect", bbox=(0, 0, 10, 10), corner_radius=-1)


# ----------------------------------------------------------------------------------- palette
@pytest.mark.parametrize("name", ["Sky", "1abc", "sky-1", "sky name", "", "a" * 32])
def test_palette_ramp_name_pattern(name: str) -> None:
    with pytest.raises(ValidationError, match="snake_case"):
        PaletteSpec(name="p", ramps={name: ["#000000", "#808080", "#ffffff"]})


def test_palette_color_limits() -> None:
    ramps = {f"r{j}": [_hex(j * 7 + i) for i in range(7)] for j in range(5)}
    with pytest.raises(ValidationError, match="35 unique colors; max 32"):
        PaletteSpec(name="p", ramps=ramps)
    dup = {f"r{j}": [_hex(i) for i in range(7)] for j in range(5)}  # 7 unique — ok
    assert len(PaletteSpec(name="p", ramps=dup).ramps) == 5
    with pytest.raises(ValidationError, match="2 colors"):
        PaletteSpec(name="p", ramps={"r": ["#000000", "#ffffff"]})
    with pytest.raises(ValidationError, match="at least one ramp"):
        PaletteSpec(name="p", ramps={})
    with pytest.raises(ValidationError, match="pattern"):
        PaletteSpec(name="p", ramps={"r": ["#000000", "#80808", "#ffffff"]})


# ------------------------------------------------------------------------------- layers_plan
def test_layers_plan_unique_names_and_stack_from_string() -> None:
    lp = {"name": "space", "stack": "EXTERIOR_FAR", "effect": "sky_gradient", "role": "static"}
    with pytest.raises(ValidationError, match="unique"):
        make_spec(layers_plan=[lp, {**lp, "effect": "starfield"}])
    spec = make_spec(
        layers_plan=[lp, {**lp, "name": "stars", "stack": "GLASS"}, {**lp, "name": "n", "stack": 1}]
    )
    assert [lp_.stack for lp_ in spec.layers_plan] == [
        Stack.EXTERIOR_FAR,
        Stack.GLASS,
        Stack.EXTERIOR_MID,
    ]
    assert spec.layers_plan[0].note == ""
    with pytest.raises(ValidationError):
        make_spec(layers_plan=[{**lp, "stack": "SKY"}])
    with pytest.raises(ValidationError, match="at least 1"):
        make_spec(layers_plan=[])
    with pytest.raises(ValidationError):
        make_spec(layers_plan=[{**lp, "role": "hero"}])


# ------------------------------------------------------------------------------------- audio
def test_audio_needs_three_layers_and_lufs_range() -> None:
    layers = [{"name": "air", "kind": "bed"}, {"name": "hum", "kind": "texture"}]
    with pytest.raises(ValidationError, match="at least 3"):
        make_spec(audio={"target_lufs": -17.0, "layers": layers})
    with pytest.raises(ValidationError, match="target_lufs"):
        make_spec(audio={"target_lufs": -5.0})
    with pytest.raises(ValidationError):
        make_spec(audio={"layers": [*layers, {"name": "x", "kind": "melody"}]})


# ------------------------------------------------------------------------------- misc fields
@pytest.mark.parametrize(
    "text",
    [
        "purpose=focus; viewpoint=x; setting=y",
        "purpose=chill; viewpoint=x; setting=y; primary_motion=m; weather=w; time=t; soundscape=s",
        "purpose=focus; viewpoint=x; setting=y; primary_motion=m; weather=w; time=t; soundscape=",
        "",
    ],
)
def test_dedup_text_format(text: str) -> None:
    with pytest.raises(ValidationError, match="dedup_text must match"):
        make_spec(dedup_text=text)


def test_dedup_text_purpose_must_match_spec_purpose() -> None:
    with pytest.raises(ValidationError, match=r"dedup_text purpose must equal spec\.purpose"):
        make_spec(purpose="sleep")
    ok = make_spec(
        purpose="sleep",
        dedup_text=spec_dict()["dedup_text"].replace("purpose=focus", "purpose=sleep"),
    )
    assert ok.purpose == "sleep"


@pytest.mark.parametrize("slug", ["ab", "With Caps", "a" * 41, "under_score", "dots.here"])
def test_slug_pattern(slug: str) -> None:
    with pytest.raises(ValidationError, match="slug"):
        make_spec(slug=slug)


@pytest.mark.parametrize(
    "overrides",
    [
        {"mood": ["one"]},
        {"mood": ["a", "b", "c", "d", "e", "f"]},
        {"seed": -1},
        {"seed": 2**31},
        {"duration_hours": 5},
        {"purpose": "party"},
        {"concept": ""},
        {"spec_version": "2"},
        {"publish": {"title": "", "description": "", "tags": []}},
        {"publish": {"title": "t", "description": "", "tags": ["x"] * 16}},
        {"publish": {"title": "t", "description": "", "tags": [], "thumbnail_phase": 1.0}},
    ],
)
def test_other_field_rules(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        make_spec(**overrides)


def test_publish_plan_accepted() -> None:
    spec = make_spec(
        publish={"title": "Orbit", "description": "d", "tags": ["a"], "thumbnail_phase": 0.5}
    )
    assert spec.publish is not None and spec.publish.thumbnail_phase == 0.5


# ------------------------------------------------------------------------------ io / errors
def test_format_errors_reports_every_error() -> None:
    bad = spec_dict(slug="!!", seed=-1, render={"loop_seconds": 61}, mood=["x"])
    with pytest.raises(ValidationError) as ei:
        SceneSpec.model_validate(bad)
    lines = format_errors(ei.value)
    assert len(lines) >= 4
    locs = [ln.split(":")[0] for ln in lines]
    assert "slug" in locs and "seed" in locs and "mood" in locs
    assert any(loc.startswith("render") for loc in locs)
    assert all(": " in ln for ln in lines)


def test_validate_spec_file(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json")
    spec, errs = validate_spec_file(bad_json)
    assert spec is None and len(errs) == 1 and errs[0].startswith("<file>:")

    spec, errs = validate_spec_file(tmp_path / "missing.json")
    assert spec is None and errs and errs[0].startswith("<file>:")

    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(spec_dict(slug="!!", seed=-1)))
    spec, errs = validate_spec_file(invalid)
    assert spec is None and len(errs) >= 2 and any(e.startswith("slug:") for e in errs)

    good = tmp_path / "good.json"
    good.write_text(json.dumps(spec_dict()))
    spec, errs = validate_spec_file(good)
    assert errs == [] and spec == make_spec()


def test_dump_load_round_trip(tmp_path: Path) -> None:
    spec = make_spec(seed=31337, publish={"title": "T", "description": "D", "tags": ["a", "b"]})
    text = spec.dump()
    assert text.endswith("\n") and json.loads(text)["seed"] == 31337
    assert json.loads(text)["layers_plan"][0]["stack"] == 0  # IntEnum serializes as its value
    path = tmp_path / "spec.json"
    path.write_text(text)
    loaded = SceneSpec.load(path)
    assert loaded == spec
    assert loaded.dump() == text
    assert loaded.palette.ramps == RAMPS
