"""``check_candidate`` decision table (ARCHITECTURE §13) against a real DB and the fake CLI."""

from __future__ import annotations

import json

import pytest
from tests.registry.conftest import GOLDEN_TEXT, dedup, write_spec

from loopwright.pipeline.states import JobState
from loopwright.registry.dedup import (
    DedupDecision,
    check_candidate,
    mark_job,
    nearest_for_prompt,
    open_registry,
)
from loopwright.registry.store import THRESHOLDS, thresholds_for
from loopwright.schema.spec import SceneSpec

NEAR_DUP = dedup(viewpoint="viewport of an orbital station", motion="slow rotation of a red planet")
REVIEW_BAND = dedup(time="orbital sunrise", sound="soft synth pad and distant docking thumps")
TUPLE_TWIN = dedup(motion="docking shuttle lights drifting", sound="muffled radio chatter")
TRAIN = dedup(
    "focus",
    "train compartment window",
    "rainy countryside",
    "passing fields and telegraph poles",
    "steady rain",
    "dusk",
    "wheels on rails and rain on glass",
)


@pytest.fixture
def seeded(pipe):
    """Registry with the golden concept published (no job behind it)."""
    reg = open_registry(pipe.db, pipe.cfg)
    reg.add("orbital-observatory-night-shift", GOLDEN_TEXT, status="published")
    return reg


def candidate(pipe, text: str, slug: str = "cand") -> tuple[str, SceneSpec]:
    job_id = pipe.new_job(f"candidate {slug}")
    raw = write_spec(pipe.job_dir(job_id), slug=slug, dedup_text=text)
    return job_id, SceneSpec.model_validate(raw)


def test_scores_used_in_this_table_sit_where_the_table_assumes(embedder) -> None:
    reject, review = thresholds_for(embedder.name)
    v = embedder.encode([GOLDEN_TEXT, NEAR_DUP, REVIEW_BAND, TUPLE_TWIN, TRAIN])
    s = v @ v[0]
    assert s[1] >= reject, s[1]
    assert review <= s[2] < reject, s[2]
    assert s[3] < reject, s[3]  # the tuple rule fires on its own, whatever the score
    assert s[4] < review, s[4]


def test_reject_by_score_without_calling_the_judge(pipe, seeded) -> None:
    job_id, spec = candidate(pipe, NEAR_DUP)
    d = check_candidate(pipe.ctx(job_id), spec)
    assert isinstance(d, DedupDecision)
    assert d.rejected and d.rule == "score" and not d.judged
    assert d.nearest_slug == "orbital-observatory-night-shift"
    assert d.score is not None and d.score >= THRESHOLDS["hashing-v1"][0]
    assert "orbital-observatory-night-shift" in d.reason and f"{d.score:.3f}" in d.reason
    assert d.neighbours[0].slug == d.nearest_slug and d.embedder == "hashing-v1"
    assert pipe.roles_called() == []
    assert [r.slug for r in pipe.db.registry_rows()] == ["orbital-observatory-night-shift"]


def test_tuple_match_rejects_before_the_judge(pipe, seeded) -> None:
    job_id, spec = candidate(pipe, TUPLE_TWIN)
    d = check_candidate(pipe.ctx(job_id), spec)
    assert d.rejected and d.rule == "tuple" and not d.judged
    assert d.nearest_slug == "orbital-observatory-night-shift"
    assert "viewpoint, setting, weather, time" in d.reason
    assert pipe.roles_called() == []


def test_review_band_judged_duplicate(pipe, seeded) -> None:
    pipe.claude.scenario("judge_duplicate")
    job_id, spec = candidate(pipe, REVIEW_BAND)
    d = check_candidate(pipe.ctx(job_id), spec)
    assert d.rejected and d.judged and d.rule == "judge"
    assert d.nearest_slug == "orbital-observatory-night-shift"
    assert "dedup_judge" in d.reason and "orbital-observatory-night-shift" in d.reason
    calls = pipe.claude.calls()
    assert [c["role"] for c in calls] == ["dedup_judge"]
    prompt = calls[0]["prompt"]
    assert REVIEW_BAND in prompt and GOLDEN_TEXT in prompt
    assert "--tools" in calls[0]["argv"]  # no tools for the judge
    assert len(pipe.db.registry_rows()) == 1  # a rejected candidate is not registered


def test_review_band_judged_distinct_registers_candidate(pipe, seeded) -> None:
    job_id, spec = candidate(pipe, REVIEW_BAND, slug="station-sunrise")
    d = check_candidate(pipe.ctx(job_id), spec)
    assert not d.rejected and d.judged and d.rule == "pass"
    assert d.registered_slug == "station-sunrise"
    assert pipe.roles_called() == ["dedup_judge"]
    rows = {r.slug: r for r in pipe.db.registry_rows()}
    assert (
        rows["station-sunrise"].job_id == job_id and rows["station-sunrise"].status == "candidate"
    )


def test_distinct_passes_silently_and_registers(pipe, seeded) -> None:
    job_id, spec = candidate(pipe, TRAIN, slug="rainy-train")
    d = check_candidate(pipe.ctx(job_id), spec)
    assert not d.rejected and not d.judged and d.registered_slug == "rainy-train"
    assert d.nearest_slug == "orbital-observatory-night-shift" and d.score is not None
    assert d.score < THRESHOLDS["hashing-v1"][1]
    assert pipe.roles_called() == []
    # A later candidate now sees the train entry too.
    job2, spec2 = candidate(pipe, TRAIN, slug="rainy-train-again")
    d2 = check_candidate(pipe.ctx(job2), spec2)
    assert d2.rejected and d2.nearest_slug == "rainy-train"


def test_rerun_does_not_match_itself(pipe, seeded) -> None:
    job_id, spec = candidate(pipe, TRAIN, slug="rainy-train")
    ctx = pipe.ctx(job_id)
    assert not check_candidate(ctx, spec).rejected
    again = check_candidate(ctx, spec)  # resumed DEDUP after a crash
    assert not again.rejected and again.registered_slug == "rainy-train"
    assert again.nearest_slug == "orbital-observatory-night-shift"
    assert [r.slug for r in pipe.db.registry_rows() if r.job_id == job_id] == ["rainy-train"]


def test_empty_registry_passes_first_candidate(pipe) -> None:
    job_id, spec = candidate(pipe, GOLDEN_TEXT, slug="first")
    d = check_candidate(pipe.ctx(job_id), spec)
    assert not d.rejected and d.nearest_slug is None and d.score is None and d.neighbours == []
    assert json.loads(d.model_dump_json())["registered_slug"] == "first"


def test_mark_job_and_rejected_job_stops_blocking(pipe, seeded) -> None:
    job_id, spec = candidate(pipe, TRAIN, slug="rainy-train")
    check_candidate(pipe.ctx(job_id), spec)
    twin_id, twin = candidate(pipe, TRAIN, slug="rainy-train-2")
    assert check_candidate(pipe.ctx(twin_id), twin).rejected
    assert mark_job(pipe.ctx(job_id), job_id, "rejected") == 1
    assert pipe.db.registry_get("rainy-train").status == "rejected"
    assert not check_candidate(pipe.ctx(twin_id), twin).rejected
    assert mark_job(pipe.db, "no-such-job", "approved") == 0
    with pytest.raises(ValueError, match="status"):
        mark_job(pipe.db, job_id, "bogus")  # type: ignore[arg-type]
    # The safety net for a job the runner rejected without calling mark_job.
    pipe.db.transition(twin_id, JobState.REJECTED)
    third_id, third = candidate(pipe, TRAIN, slug="rainy-train-3")
    assert not check_candidate(pipe.ctx(third_id), third).rejected


def test_nearest_for_prompt_ranks_and_excludes_own_job(pipe, seeded) -> None:
    job_id, spec = candidate(pipe, TRAIN, slug="rainy-train")
    check_candidate(pipe.ctx(job_id), spec)
    near = nearest_for_prompt(pipe.ctx(job_id), "night shift in an orbital observatory")
    assert [n["slug"] for n in near] == ["orbital-observatory-night-shift"]
    assert set(near[0]) == {"slug", "dedup_text", "score"}
    other = pipe.new_job("rain on a train window")
    near = nearest_for_prompt(pipe.ctx(other), "rain streaking a train window at dusk")
    assert [n["slug"] for n in near] == ["rainy-train", "orbital-observatory-night-shift"]
