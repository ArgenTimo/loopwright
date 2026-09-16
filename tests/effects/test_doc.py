"""``loopwright.effects.doc``: JSON listing, text table, generated EFFECTS.md, CLI wiring."""

from __future__ import annotations

import json

from loopwright.cli import app
from loopwright.effects import list_effects
from loopwright.effects.doc import (
    HEADER,
    effects_json,
    effects_table,
    params_table,
    render_effects_md,
    schema_type,
)

MINE = ("aperture_frame", "sky_gradient", "starfield")


def test_effects_json_shape() -> None:
    data = effects_json()
    names = [d["name"] for d in data]
    assert names == sorted(names)
    assert set(MINE) <= set(names)
    for d in data:
        assert set(d) >= {
            "name",
            "kind",
            "summary",
            "stacks",
            "tags",
            "cost_ms",
            "examples",
            "params",
        }
        assert d["kind"] in ("layer", "post")
        assert d["stacks"] and d["summary"]
        props = d["params"]["properties"]
        for pname, prop in props.items():
            assert prop.get("description"), f"{d['name']}.{pname}"
        json.dumps(d)  # serializable


def test_effects_table_aligned() -> None:
    table = effects_table()
    lines = table.splitlines()
    assert lines[0].startswith("EFFECT")
    for name in MINE:
        assert any(line.startswith(name) for line in lines)
    # the KIND column starts at the same offset on every row
    col = lines[0].index("KIND")
    for line in lines[1:]:
        assert line[col:].startswith(("layer", "post"))


def test_render_effects_md_structure_and_determinism() -> None:
    md = render_effects_md()
    assert md.startswith(HEADER + "\n")
    assert md.endswith("\n") and not md.endswith("\n\n")
    assert md == render_effects_md()
    for info in list_effects():
        assert f"## `{info.name}`" in md
        assert f"[`{info.name}`](#{info.name})" in md
        for pname in info.cls.Params.model_fields:
            assert f"| `{pname}` |" in md
    # sections are in sorted order
    pos = [md.index(f"## `{n}`") for n in sorted(i.name for i in list_effects())]
    assert pos == sorted(pos)
    # examples rendered as JSON
    assert '"twinkle_cycles": 5' in md


def test_params_table_marks_required() -> None:
    schema = {
        "properties": {"a": {"type": "integer", "description": "x"}, "b": {"type": "boolean"}},
        "required": ["a"],
    }
    table = params_table(schema)
    assert "| `a` | int | *required* | x |" in table
    assert "| `b` | bool | `null` |  |" in table
    assert params_table({"properties": {}}) == "_no parameters_"


def test_schema_type_rendering() -> None:
    assert schema_type({"type": "integer", "minimum": 0, "maximum": 64}) == "int (0 ≤ x ≤ 64)"
    assert schema_type({"type": "number", "exclusiveMinimum": 0, "maximum": 0.05}) == (
        "float (0 < x ≤ 0.05)"
    )
    assert schema_type({"type": "string", "minLength": 1}) == "str"
    assert schema_type({"enum": ["drift", "rise"]}) == '"drift" | "rise"'
    assert schema_type({"anyOf": [{"type": "integer"}, {"type": "null"}]}) == "int | None"
    assert (
        schema_type({"type": "array", "prefixItems": [{"type": "integer"}] * 4, "minItems": 4})
        == "tuple[int, int, int, int]"
    )
    assert schema_type({"type": "array", "items": {"type": "number"}, "minItems": 2}) == (
        "list[float] (len 2..∞)"
    )
    assert schema_type({"$ref": "#/$defs/Kind"}, {"Kind": {"enum": ["a"]}}) == '"a"'
    assert schema_type({"type": ["integer", "null"]}) == "int | None"


def test_cli_effects_list(cli_runner) -> None:
    r = cli_runner.invoke(app, ["effects", "list"])
    assert r.exit_code == 0, r.output
    for name in MINE:
        assert name in r.output
    r = cli_runner.invoke(app, ["effects", "list", "--json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    by_name = {d["name"]: d for d in data}
    assert by_name["starfield"]["params"]["properties"]["density"]["maximum"] == 0.05
    assert "EXTERIOR_FAR" in by_name["sky_gradient"]["stacks"]


def test_cli_effects_doc_writes_and_checks(cli_runner, lw_root) -> None:
    docs = lw_root / "docs"
    r = cli_runner.invoke(app, ["effects", "doc", "--check"])
    assert r.exit_code == 1  # missing → stale
    r = cli_runner.invoke(app, ["effects", "doc"])
    assert r.exit_code == 0, r.output
    assert (docs / "EFFECTS.md").read_text() == render_effects_md()
    r = cli_runner.invoke(app, ["effects", "doc", "--check"])
    assert r.exit_code == 0, r.output
    (docs / "EFFECTS.md").write_text("stale")
    r = cli_runner.invoke(app, ["effects", "doc", "--check"])
    assert r.exit_code == 1
