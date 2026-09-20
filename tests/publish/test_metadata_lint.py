"""Metadata lint M1–M7 (ARCHITECTURE §14.2) — one passing and one failing case per id."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.helpers import make_spec, spec_dict

from loopwright.config import Config
from loopwright.publish.metadata import (
    LINT_IDS,
    MAX_DESCRIPTION,
    build_payload,
    lint_metadata,
    retitle_for_hours,
)
from loopwright.schema.spec import PublishPlan, SceneSpec

GOOD_DESC = (
    "Eight hours of a quiet orbital observatory: slow starfield drift, a warm console glow "
    "and a low hull hum.\n\n" + Config().publish.production_note
)


def spec_for(purpose: str, plan: dict[str, object]):
    """``make_spec`` with the dedup_text purpose kept in step (a spec-level cross-check)."""
    d = spec_dict(purpose=purpose, publish=plan)
    d["dedup_text"] = d["dedup_text"].replace("purpose=focus", f"purpose={purpose}")
    return SceneSpec.model_validate(d)


def spec_with(**publish: object):
    plan = {
        "title": "Orbital Observatory — 8 Hours of Deep Focus Ambience",
        "description": GOOD_DESC,
        "tags": ["pixel art", "ambience", "focus", "study"],
        "thumbnail_phase": 0.0,
    }
    plan.update(publish)
    return spec_for("focus", plan)


def raw_spec_with(**publish: object):
    """A spec whose ``publish`` plan skipped pydantic validation.

    ``PublishPlan`` already caps title/tags/description, so M1/M4/M6 can only fire on a plan that
    did not come through the schema — a hand-edited ``spec.json``, a job from an older schema, or
    a future relaxation. The lint must catch those on its own, so that is what these cases feed it.
    """
    spec = spec_with()
    assert spec.publish is not None
    plan = PublishPlan.model_construct(**{**spec.publish.model_dump(), **publish})
    return spec.model_copy(update={"publish": plan})


def ids(report) -> dict[str, object]:
    return {c.id: c for c in report.checks}


@pytest.fixture
def cfg() -> Config:
    return Config()


def test_every_id_is_reported_and_a_good_plan_passes(cfg: Config) -> None:
    rep = lint_metadata(spec_with(), cfg, rendered_hours=8)
    assert [c.id for c in rep.checks] == LINT_IDS
    assert rep.passed, rep.summary
    assert rep.kind == "visual"


# ----------------------------------------------------------------------------------- M1 title
def test_m1_fails_above_90_chars_and_warns_above_70(cfg: Config) -> None:
    long_title = "Rain on the Greenhouse Roof — 8 Hours of Relaxing Pixel Art Ambience " + "x" * 30
    rep = lint_metadata(raw_spec_with(title=long_title), cfg, rendered_hours=8)
    assert not ids(rep)["M1"].passed and ids(rep)["M1"].value == len(long_title)

    warn_title = "Orbital Observatory — 8 Hours of Deep Focus Ambience for Study and Work Nights"
    rep2 = lint_metadata(spec_with(title=warn_title), cfg, rendered_hours=8)
    assert ids(rep2)["M1"].passed and ids(rep2)["M1"].warning
    assert 70 < len(warn_title) <= 90


# --------------------------------------------------------------------------------- M2 contents
@pytest.mark.parametrize(
    ("title", "hours", "ok"),
    [
        ("Orbital Observatory — 8 Hours of Deep Focus Ambience", 8, True),
        ("Orbital Observatory — 8 Hour Focus Ambience", 8, True),
        ("Orbital Observatory 8H Focus Ambience", 8, True),
        ("Orbital Observatory — 8-Hour Study Ambience", 8, True),
        ("Orbital Observatory — 8 Hours of Pixel Art Ambience", 8, False),  # no purpose keyword
        ("Orbital Observatory — Deep Focus Ambience", 8, False),  # no duration
        ("Orbital Observatory — 8 Hours of Deep Focus Ambience", 3, False),  # wrong duration
        ("Orbital Observatory — 80 Hours of Focus", 8, False),  # 80 is not 8
    ],
)
def test_m2_needs_a_purpose_keyword_and_the_rendered_duration(
    cfg: Config, title: str, hours: int, ok: bool
) -> None:
    rep = lint_metadata(spec_with(title=title), cfg, rendered_hours=hours)
    assert ids(rep)["M2"].passed is ok, ids(rep)["M2"].value


def test_m2_uses_the_rendered_hours_not_the_spec_hours(cfg: Config) -> None:
    """D-003: a 1 h render of an 8 h spec must be titled "1 Hour"."""
    spec = spec_with(title="Orbital Observatory — 1 Hour of Deep Focus Ambience")
    assert spec.duration_hours != 1
    assert ids(lint_metadata(spec, cfg, rendered_hours=1))["M2"].passed
    assert not ids(lint_metadata(spec, cfg, rendered_hours=8))["M2"].passed


# ----------------------------------------------------------------------------- M3 banned claims
@pytest.mark.parametrize(
    "text",
    [
        "Orbital Observatory — 8 Hours of Focus Ambience that will cure you",
        "Orbital Observatory — 8 Hours of Focus, the #1 ambience",
        "Orbital Observatory — 8 Hours of Focus, guaranteed",
        "Orbital Observatory — 8 Hours of Focus, no ads",
        "Orbital Observatory — 8 Hours of Focus therapy",
        "Orbital Observatory — 8 Hours of Focus, best in the world",
    ],
)
def test_m3_rejects_banned_claims_in_the_title(cfg: Config, text: str) -> None:
    rep = lint_metadata(spec_with(title=text), cfg, rendered_hours=8)
    assert not ids(rep)["M3"].passed
    assert not rep.passed


def test_m3_finds_claims_in_the_description_and_tags(cfg: Config) -> None:
    rep = lint_metadata(
        spec_with(description=GOOD_DESC + "\nInsomnia treatment."), cfg, rendered_hours=8
    )
    assert not ids(rep)["M3"].passed
    assert ids(rep)["M3"].details["hits"][0]["field"] == "description"

    rep2 = lint_metadata(spec_with(tags=["healing", "heal"]), cfg, rendered_hours=8)
    hits = ids(rep2)["M3"].details["hits"]
    assert [h["term"] for h in hits] == ["heal"], "word boundaries: 'healing' is not 'heal'"


def test_m3_honours_cfg_lint_banned_terms(cfg: Config) -> None:
    assert ids(lint_metadata(spec_with(), cfg, rendered_hours=8))["M3"].passed
    cfg.lint.banned_terms = ["Observatory"]
    rep = lint_metadata(spec_with(), cfg, rendered_hours=8)
    assert not ids(rep)["M3"].passed
    assert ids(rep)["M3"].details["hits"][0]["term"] == "Observatory"


def test_m3_does_not_trip_on_substrings(cfg: Config) -> None:
    desc = GOOD_DESC + "\nA treatise on treetops; the #10 lamp; healing is not mentioned."
    assert ids(lint_metadata(spec_with(description=desc), cfg, rendered_hours=8))["M3"].passed


# ------------------------------------------------------------------------------------ M4 tags
def test_m4_limits_count_and_total_length(cfg: Config) -> None:
    assert ids(lint_metadata(spec_with(tags=["a"] * 15), cfg, rendered_hours=8))["M4"].passed
    assert not ids(lint_metadata(raw_spec_with(tags=["a"] * 16), cfg, rendered_hours=8))[
        "M4"
    ].passed
    long_tags = ["x" * 60] * 9  # 9*60 + 8 separators = 548 chars > 500
    assert not ids(lint_metadata(raw_spec_with(tags=long_tags), cfg, rendered_hours=8))["M4"].passed


# -------------------------------------------------------------------------- M5 production note
def test_m5_requires_the_configured_production_note(cfg: Config) -> None:
    assert ids(lint_metadata(spec_with(), cfg, rendered_hours=8))["M5"].passed
    bare = ids(lint_metadata(spec_with(description="Just a scene."), cfg, rendered_hours=8))
    assert not bare["M5"].passed

    cfg.lint.banned_terms = []
    cfg.publish.production_note = "Made with code."
    assert not ids(lint_metadata(spec_with(), cfg, rendered_hours=8))["M5"].passed
    ok = lint_metadata(spec_with(description="Scene.\n\nMade with code."), cfg, rendered_hours=8)
    assert ids(ok)["M5"].passed


# ------------------------------------------------------------------------------ M6 description
def test_m6_rejects_empty_and_overlong_descriptions(cfg: Config) -> None:
    assert not ids(lint_metadata(spec_with(description=""), cfg, rendered_hours=8))["M6"].passed
    huge = Config().publish.production_note + "\n" + "x" * MAX_DESCRIPTION
    rep = lint_metadata(raw_spec_with(description=huge), cfg, rendered_hours=8)
    assert not ids(rep)["M6"].passed and ids(rep)["M6"].value == len(huge)


# ------------------------------------------------------------------------------ M7 no links
@pytest.mark.parametrize(
    "title",
    [
        "8 Hours of Focus — https://example.com",
        "8 Hours of Focus — www.example.com",
        "8 Hours of Focus — example.com",
    ],
)
def test_m7_rejects_urls_in_the_title(cfg: Config, title: str) -> None:
    assert not ids(lint_metadata(spec_with(title=title), cfg, rendered_hours=8))["M7"].passed


def test_m7_allows_a_link_in_the_description(cfg: Config) -> None:
    desc = GOOD_DESC + "\nMore scenes: https://example.com/channel"
    rep = lint_metadata(spec_with(description=desc), cfg, rendered_hours=8)
    assert ids(rep)["M7"].passed and rep.passed


# --------------------------------------------------------------------------------- the payload
def test_payload_carries_the_policy_fields(cfg: Config) -> None:
    cfg.publish.contains_synthetic_media = True
    cfg.publish.category_id = "24"
    spec = spec_with()
    assert spec.publish is not None

    body = build_payload(spec.publish, cfg, publish_at="2026-10-01T14:00:00Z")

    assert body["status"] == {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": True,
        "publishAt": "2026-10-01T14:00:00Z",
    }
    assert body["snippet"]["categoryId"] == "24"
    assert body["snippet"]["defaultLanguage"] == "en"
    assert body["snippet"]["tags"] == list(spec.publish.tags)


def test_payload_without_a_slot_has_no_publish_at(cfg: Config) -> None:
    spec = spec_with()
    assert spec.publish is not None
    assert "publishAt" not in build_payload(spec.publish, cfg, publish_at=None)["status"]


def test_lint_without_a_publish_plan_is_an_error(cfg: Config) -> None:
    with pytest.raises(ValueError, match=r"spec\.publish"):
        lint_metadata(make_spec(), cfg, rendered_hours=8)


# ------------------------------------------------------- the documented examples must pass M1–M7
def prompt_example() -> dict[str, object]:
    """The ``PublishPlan`` example the metadata_writer prompt shows the model."""
    text = (Path(__file__).resolve().parents[2] / "prompts" / "metadata_writer.md.j2").read_text()
    block = text.split("```json", 1)[1].split("```", 1)[0]
    return json.loads(block)


def test_the_metadata_writer_prompt_example_passes_the_lint(cfg: Config) -> None:
    """If the example the model copies cannot pass the lint, the role is set up to fail."""
    example = prompt_example()
    spec = spec_for("sleep", example)

    rep = lint_metadata(spec, cfg, rendered_hours=8)

    assert rep.passed, f"{rep.summary}: {[c.fix_hint for c in rep.checks if not c.passed]}"


@pytest.mark.parametrize(
    ("title", "purpose"),
    [
        # docs/SCENE_AUTHORING.md §12 pattern and example
        ("Orbital Observatory Night Shift · 8 Hours Deep Focus Ambience (Pixel Art)", "focus"),
        ("Harbour Fog at Dawn · 8 Hours Sleep Ambience (Pixel Art Ambience)", "sleep"),
        ("Greenhouse Rain · 8 Hours Relaxing Ambience (Pixel Art)", "relax"),
    ],
)
def test_the_documented_title_pattern_passes_m2(cfg: Config, title: str, purpose: str) -> None:
    spec = spec_for(purpose, {**prompt_example(), "title": title})
    rep = lint_metadata(spec, cfg, rendered_hours=8)
    assert ids(rep)["M2"].passed and ids(rep)["M1"].passed


class TestRetitleForHours:
    """A render may be shorter than the concept's planned duration (Save video → 1 h). The title
    then states hours the file does not have — the one M2 mismatch we can fix mechanically."""

    @pytest.mark.parametrize(
        ("title", "hours", "expected"),
        [
            (
                "Ring Plane Observatory · 8 Hours Deep Focus Ambience",
                1,
                "Ring Plane Observatory · 1 Hour Deep Focus Ambience",
            ),
            (
                "Rain on Glass · 10 Hours Sleep Ambience",
                3,
                "Rain on Glass · 3 Hours Sleep Ambience",
            ),
            (
                "Quiet Harbour · 3-hour Relaxing Ambience",
                8,
                "Quiet Harbour · 8 Hours Relaxing Ambience",
            ),
            ("Deep Sea · 8H Study Ambience", 1, "Deep Sea · 1 Hour Study Ambience"),
            ("Ring Plane Observatory · 8 Hours Focus", 8, "Ring Plane Observatory · 8 Hours Focus"),
        ],
    )
    def test_the_duration_phrase_follows_the_render(self, title, hours, expected) -> None:
        assert retitle_for_hours(title, hours) == expected

    def test_a_title_without_a_duration_is_left_alone_so_m2_still_fails(self) -> None:
        assert retitle_for_hours("Ring Plane Observatory Focus Ambience", 1) == (
            "Ring Plane Observatory Focus Ambience"
        )

    def test_only_the_first_duration_is_rewritten(self) -> None:
        assert retitle_for_hours("8 Hours of calm · 8 Hours Sleep", 3) == (
            "3 Hours of calm · 8 Hours Sleep"
        )

    def test_the_result_passes_the_lint_that_the_original_failed(self, cfg: Config) -> None:
        spec = spec_with(title="Ring Plane Observatory · 8 Hours Deep Focus Ambience (Pixel Art)")
        assert not lint_metadata(spec, cfg, rendered_hours=1).passed
        fixed = spec.model_copy(
            update={
                "publish": spec.publish.model_copy(
                    update={"title": retitle_for_hours(spec.publish.title, 1)}
                )
            }
        )
        assert lint_metadata(fixed, cfg, rendered_hours=1).passed
