"""Registry store: round trip, statuses, embedder-name migration, tuple keys, validation."""

from __future__ import annotations

import numpy as np
import pytest
from tests.registry.conftest import GOLDEN_TEXT, dedup

from loopwright.pipeline.jobs import create_job
from loopwright.pipeline.states import JobState
from loopwright.registry.embed import HashingEmbedder
from loopwright.registry.store import (
    InvalidDedupText,
    Registry,
    slug_from_text,
    tuple_key,
    validate_dedup_text,
)

TRAIN = dedup(
    "sleep",
    "train compartment window",
    "rainy countryside",
    "passing fields and telegraph poles",
    "steady rain",
    "night",
    "wheels on rails and rain on glass",
)


def test_round_trip_and_similar_order(registry: Registry) -> None:
    assert registry.similar(GOLDEN_TEXT) == []
    assert registry.add("golden", GOLDEN_TEXT, status="published") == "golden"
    assert registry.add("train", TRAIN, job_id="job-t") == "train"
    near = registry.similar(GOLDEN_TEXT, k=10)
    assert [n.slug for n in near] == ["golden", "train"]
    assert near[0].score == pytest.approx(1.0, abs=1e-5) and near[0].status == "published"
    assert near[1].job_id == "job-t" and near[1].score < 0.2
    assert registry.similar(GOLDEN_TEXT, k=1)[0].slug == "golden"
    row = registry.db.registry_get("golden")
    assert row is not None and row.embedder == registry.embedder.name
    stored = np.frombuffer(row.embedding, dtype=np.float32)
    np.testing.assert_array_equal(stored, registry.embedder.encode([GOLDEN_TEXT])[0])
    assert registry.texts() == [GOLDEN_TEXT, TRAIN]


def test_rejected_entries_hidden_unless_asked(registry: Registry) -> None:
    registry.add("golden", GOLDEN_TEXT, status="rejected")
    assert registry.similar(GOLDEN_TEXT) == []
    assert registry.exists_tuple(tuple_key(GOLDEN_TEXT)) is None
    assert [n.slug for n in registry.similar(GOLDEN_TEXT, include_rejected=True)] == ["golden"]
    assert registry.update_status("golden", "published", video_id="v1") is True
    assert registry.update_status("nope", "published") is False
    assert [n.status for n in registry.similar(GOLDEN_TEXT)] == ["published"]
    assert registry.db.registry_get("golden").video_id == "v1"
    with pytest.raises(ValueError, match="status"):
        registry.add("x", TRAIN, status="bogus")  # type: ignore[arg-type]


def test_candidate_of_rejected_job_stops_blocking(registry: Registry, lw_root) -> None:
    """Safety net: even without ``mark_job`` a candidate whose job is REJECTED does not count."""
    job = create_job(registry.db, "an orbital scene")
    registry.add("golden", GOLDEN_TEXT, job_id=job.id)
    assert [n.slug for n in registry.similar(GOLDEN_TEXT)] == ["golden"]
    registry.db.transition(job.id, JobState.REJECTED)
    assert registry.similar(GOLDEN_TEXT) == []
    assert registry.update_job_status(job.id, "rejected") == 1
    assert registry.db.registry_get("golden").status == "rejected"


def test_same_job_replaces_its_entry_other_job_gets_suffix(registry: Registry) -> None:
    assert registry.add("station", GOLDEN_TEXT, job_id="A") == "station"
    assert registry.add("station", TRAIN, job_id="B") == "station-2"
    assert registry.add("station-new", GOLDEN_TEXT, job_id="A") == "station-new"
    assert sorted(r.slug for r in registry.db.registry_rows()) == ["station-2", "station-new"]
    assert registry.db.registry_get("station-2").job_id == "B"


def test_vectors_from_another_embedder_are_reencoded_lazily(registry: Registry, db) -> None:
    other = HashingEmbedder(dim=128)
    Registry(db, other).add("golden", GOLDEN_TEXT, status="external")
    db.registry_upsert(
        "train",
        TRAIN,
        embedding=b"\x00" * 12,
        embedder="st:some-old-model",
        status="external",
        tuple_key=tuple_key(TRAIN),
    )
    db.registry_upsert(
        "novec",
        dedup(time="noon"),
        embedding=None,
        embedder=None,
        status="external",
        tuple_key=None,
    )
    assert db.registry_get("golden").embedder == other.name
    near = registry.similar(GOLDEN_TEXT, k=3)
    assert [n.slug for n in near] == ["golden", "novec", "train"]
    assert near[0].score == pytest.approx(1.0, abs=1e-5)
    for slug in ("golden", "train", "novec"):
        row = db.registry_get(slug)
        assert row.embedder == registry.embedder.name
        assert np.frombuffer(row.embedding, dtype=np.float32).shape == (registry.embedder.dim,)


def test_tuple_key_normalises_and_matches(registry: Registry) -> None:
    key = tuple_key(GOLDEN_TEXT)
    assert key == "orbital station viewport|low planetary orbit|none|station night"
    shouty = dedup(
        "sleep",
        viewpoint="Orbital  Station Viewport!",
        setting="LOW planetary-orbit",
        motion="different",
        sound="different",
    )
    assert tuple_key(shouty) == key
    assert tuple_key(dedup(time="station dawn")) != key
    registry.add("golden", GOLDEN_TEXT, job_id="A")
    assert registry.exists_tuple(key) == "golden"
    assert registry.exists_tuple(key, exclude_job_id="A") is None
    assert registry.exists_tuple(tuple_key(TRAIN)) is None


def test_validation_and_slug() -> None:
    assert validate_dedup_text(f"  {GOLDEN_TEXT}  ") == GOLDEN_TEXT
    for bad in (
        "orbital station at night",
        "purpose=calm; viewpoint=a; setting=b; primary_motion=c; weather=d; time=e; soundscape=f",
        "purpose=focus; viewpoint=a; setting=b; primary_motion=c; weather=d; time=e",
        "purpose=focus;viewpoint=a; setting=b; primary_motion=c; weather=d; time=e; soundscape=f",
    ):
        with pytest.raises(InvalidDedupText):
            validate_dedup_text(bad)
    assert InvalidDedupText.exit_code == 2
    assert slug_from_text(GOLDEN_TEXT) == "orbital-station-viewport-low-planetary-orbit"
    assert slug_from_text(TRAIN, prefix="ext-") == "ext-train-compartment-window-rainy-countryside"
