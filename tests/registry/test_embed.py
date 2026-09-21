"""HashingEmbedder: determinism, normalisation, field weighting; embedder selection."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from tests.registry.conftest import GOLDEN_TEXT, dedup

from loopwright.config import Config
from loopwright.registry.embed import (
    FIELD_WEIGHTS,
    FIELDS,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    get_embedder,
    normalise_text,
    parse_fields,
    sentence_transformers_available,
)

FREE_TEXT = "night shift in an orbital observatory"


def cos(e: HashingEmbedder, a: str, b: str) -> float:
    v = e.encode([a, b])
    return float(v[0] @ v[1])


def test_shape_dtype_and_unit_norm(embedder: HashingEmbedder) -> None:
    v = embedder.encode([GOLDEN_TEXT, FREE_TEXT, "x"])
    assert v.shape == (3, embedder.dim) and v.dtype == np.float32
    assert embedder.dim == embedder.block_dim * len(FIELDS)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert embedder.encode([]).shape == (0, embedder.dim)


def test_empty_text_is_finite(embedder: HashingEmbedder) -> None:
    v = embedder.encode([""])
    assert np.isfinite(v).all() and float(np.abs(v).sum()) == 0.0


def test_deterministic_across_instances_and_processes(embedder: HashingEmbedder) -> None:
    a = embedder.encode([GOLDEN_TEXT, FREE_TEXT])
    b = HashingEmbedder().encode([GOLDEN_TEXT, FREE_TEXT])
    np.testing.assert_array_equal(a, b)
    code = (
        "import sys, json, hashlib\n"
        "from loopwright.registry.embed import HashingEmbedder\n"
        "v = HashingEmbedder().encode(json.loads(sys.argv[1]))\n"
        "print(hashlib.sha256(v.tobytes()).hexdigest())\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, json.dumps([GOLDEN_TEXT, FREE_TEXT])],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    import hashlib

    assert out == hashlib.sha256(a.tobytes()).hexdigest()


def test_normalisation_ignores_case_punctuation_and_stopwords() -> None:
    assert normalise_text("The Viewport of an Orbital-Station!") == [
        "viewport",
        "orbital",
        "station",
    ]
    e = HashingEmbedder()
    loud = dedup(
        viewpoint="ORBITAL, Station -- Viewport",
        setting="Low Planetary Orbit.",
        sound="Life-Support Hum and rare RELAY clicks",
    )
    assert cos(e, GOLDEN_TEXT, loud) > 0.99


def test_parse_fields_and_free_text() -> None:
    f = parse_fields(GOLDEN_TEXT)
    assert f is not None and f["viewpoint"] == "orbital station viewport" and f["weather"] == "none"
    assert parse_fields(FREE_TEXT) is None
    assert parse_fields("purpose=focus; viewpoint=a; setting=b") is None


def test_identical_scores_one_and_unrelated_near_zero(embedder: HashingEmbedder) -> None:
    assert cos(embedder, GOLDEN_TEXT, GOLDEN_TEXT) == pytest.approx(1.0, abs=1e-6)
    other = dedup(
        "sleep",
        "train compartment window",
        "rainy countryside",
        "passing fields",
        "steady rain",
        "night",
        "wheels on rails",
    )
    assert abs(cos(embedder, GOLDEN_TEXT, other)) < 0.15


def test_field_weighting_viewpoint_and_setting_dominate(embedder: HashingEmbedder) -> None:
    """Sharing viewpoint+setting (weights 3+3) must score far above sharing weather+time (1+1),
    and the score for 'only field X differs' must order by the field weights."""
    same_vp_setting = dedup(
        "sleep", motion="aurora ripple", weather="snow", time="dawn", sound="wind and chimes"
    )
    same_weather_time = dedup(
        "sleep",
        viewpoint="cabin porch",
        setting="pine forest",
        motion="swaying branches",
        sound="wind and chimes",
    )
    s_heavy = cos(embedder, GOLDEN_TEXT, same_vp_setting)
    s_light = cos(embedder, GOLDEN_TEXT, same_weather_time)
    total = sum(FIELD_WEIGHTS.values())
    assert s_heavy == pytest.approx(6.0 / total, abs=0.03)
    assert s_light == pytest.approx(2.0 / total, abs=0.03)
    assert s_heavy > 2.5 * s_light

    def only(field: str) -> float:
        kw = {
            "viewpoint": {"viewpoint": "cupola porthole"},
            "setting": {"setting": "asteroid belt"},
            "primary_motion": {"motion": "tumbling rocks"},
            "weather": {"weather": "dust"},
            "time": {"time": "noon"},
            "soundscape": {"sound": "wind chimes"},
            "purpose": {"purpose": "sleep"},
        }[field]
        return cos(embedder, GOLDEN_TEXT, dedup(**kw))

    scores = {f: only(f) for f in FIELDS}
    for f in FIELDS:
        assert scores[f] == pytest.approx(1.0 - FIELD_WEIGHTS[f] / total, abs=0.03), f
    assert scores["purpose"] > scores["weather"] == pytest.approx(scores["time"], abs=0.03)
    assert scores["time"] > scores["soundscape"] > scores["viewpoint"]


def test_rewording_keeps_high_similarity(embedder: HashingEmbedder) -> None:
    reworded = dedup(
        viewpoint="viewport of an orbital station", sound="life-support hum, relay clicks"
    )
    assert cos(embedder, GOLDEN_TEXT, reworded) > 0.9


def test_free_text_ranks_related_entries_first(embedder: HashingEmbedder) -> None:
    train = dedup(
        "sleep",
        "train compartment window",
        "rainy countryside",
        "passing fields",
        "steady rain",
        "night",
        "wheels on rails",
    )
    # Field-aware space: the ranking is right but the absolute scores are small.
    assert cos(embedder, FREE_TEXT, GOLDEN_TEXT) > cos(embedder, FREE_TEXT, train)
    # Flat space (what Registry.similar uses for free text): a clear gap.
    q, g, t = embedder.encode_flat([FREE_TEXT, GOLDEN_TEXT, train])
    np.testing.assert_allclose(np.linalg.norm([q, g, t], axis=1), 1.0, atol=1e-5)
    assert float(q @ g) > 1.5 * float(q @ t)


def test_get_embedder_falls_back_to_hashing_when_package_missing() -> None:
    cfg = Config()
    emb = get_embedder(cfg)
    if sentence_transformers_available():
        assert isinstance(emb, SentenceTransformerEmbedder | HashingEmbedder)
    else:
        assert isinstance(emb, HashingEmbedder) and emb.name == "hashing-v1"
    cfg.dedup.model = "hashing"
    assert isinstance(get_embedder(cfg), HashingEmbedder)


def test_custom_block_dim_gets_its_own_name() -> None:
    e = HashingEmbedder(dim=128)
    assert e.name == "hashing-v1-128" and e.dim == 128 * len(FIELDS)
    with pytest.raises(ValueError, match=">= 16"):
        HashingEmbedder(dim=4)


@pytest.mark.external
@pytest.mark.skipif(not sentence_transformers_available(), reason="needs `uv sync --extra dedup`")
def test_sentence_transformer_embedder_real_model() -> None:
    emb = SentenceTransformerEmbedder(Config().dedup.model)
    v = emb.encode([GOLDEN_TEXT, FREE_TEXT])
    assert v.shape == (2, emb.dim) and v.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert emb.name.startswith("st:")


@pytest.mark.skipif(not sentence_transformers_available(), reason="needs `uv sync --extra dedup`")
class TestSentenceTransformerPath:
    """The documented default embedder (§13). Skipped when the optional extra is absent.

    These assertions are what the hashing fallback cannot do: judge *meaning*. On the live
    acceptance runs the fallback scored two genuinely identical concepts at 0.597 and would have
    let the duplicate through; MiniLM scores them 0.930 and rejects (D-042).
    """

    HUT = (
        "purpose=sleep; viewpoint=mountain hut window; setting=small hut on a forested mountain "
        "slope; primary_motion=slow moonlight break drifting over the ridge; weather=steady rain; "
        "time=deep night; soundscape=rain wash on the roof, drips on glass, low wind"
    )
    SAME_IDEA_OTHER_WORDS = (
        "purpose=sleep; viewpoint=timber cabin window; setting=wooden cabin high on a pine ridge; "
        "primary_motion=slow cloud drifting through the valley; weather=steady rain; "
        "time=deep night; soundscape=rain on the roof, wind in the conifers, stove crackle"
    )
    UNRELATED = (
        "purpose=focus; viewpoint=orbital station viewport; setting=low planetary orbit; "
        "primary_motion=slow planet rotation; weather=none; time=station night; "
        "soundscape=life support hum"
    )

    @pytest.fixture(scope="class")
    def st(self):
        from loopwright.registry.embed import SentenceTransformerEmbedder

        emb = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
        emb.load()
        return emb

    def test_meaning_beats_wording(self, st) -> None:
        cfg = Config()
        v = st.encode([self.HUT, self.SAME_IDEA_OTHER_WORDS, self.UNRELATED])
        same = float(v[0] @ v[1])
        other = float(v[0] @ v[2])
        assert same >= cfg.dedup.reject, f"a reworded duplicate must be rejected, got {same:.3f}"
        assert other < cfg.dedup.review, f"an unrelated concept must pass, got {other:.3f}"
        # and the fallback genuinely cannot do this — the reason the extra is worth installing
        hashed = HashingEmbedder().encode([self.HUT, self.SAME_IDEA_OTHER_WORDS])
        assert float(hashed[0] @ hashed[1]) < same

    def test_rows_are_unit_length_and_deterministic(self, st) -> None:
        a = st.encode([self.HUT, self.UNRELATED])
        b = st.encode([self.HUT, self.UNRELATED])
        assert a.dtype == np.float32 and a.shape == (2, st.dim)
        assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
        assert np.array_equal(a, b)
