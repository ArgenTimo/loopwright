"""M5 definition of done at pipeline level: three jobs through the real runner with the fake CLI.

A: first concept passes DEDUP and is registered. B: the same scene reworded is REJECTED at DEDUP
with the nearest slug in the reason. C: a distinct concept passes. Then the SPEC stage feeds the
registry's nearest entries to the spec_writer."""

from __future__ import annotations

import json

from tests.fakes.fake_claude import NEAR_DUPLICATE_DEDUP, RAINY_TRAIN_DEDUP

from loopwright.pipeline.runner import run_job
from loopwright.pipeline.states import JobState


def test_three_jobs_pass_reject_pass(pipe, fast_heavy) -> None:
    a = pipe.new_job("night shift in an orbital observatory")
    assert run_job(a, ctx=pipe.ctx(a))["state"] == "AWAITING_APPROVAL"
    assert "DEDUP" in pipe.states(a) and "REJECTED" not in pipe.states(a)
    a_slug = pipe.db.get_job(a).slug
    rows = pipe.db.registry_rows()
    assert [(r.job_id, r.status) for r in rows] == [(a, "candidate")]
    assert rows[0].slug == a_slug and rows[0].embedder == "hashing-v1"
    a_report = json.loads((pipe.job_dir(a) / "reports" / "dedup.json").read_text())
    assert a_report["rejected"] is False and a_report["registered_slug"] == a_slug

    # B: same station, different planet colour, reworded viewpoint → duplicate of A.
    pipe.claude.scenario("spec_near_duplicate")
    b = pipe.new_job("an orbital station at night with a red planet")
    res = run_job(b, ctx=pipe.ctx(b))
    assert res["state"] == "REJECTED", res
    assert pipe.states(b)[-2:] == ["DEDUP", "REJECTED"]
    job_b = pipe.db.get_job(b)
    assert job_b.state is JobState.REJECTED and a_slug in (job_b.error or "")
    b_report = json.loads((pipe.job_dir(b) / "reports" / "dedup.json").read_text())
    assert b_report["rejected"] is True and b_report["nearest_slug"] == a_slug
    assert b_report["rule"] == "score" and b_report["judged"] is False
    assert b_report["score"] >= b_report["reject_threshold"]
    assert a_slug in b_report["reason"]
    assert json.loads((pipe.job_dir(b) / "spec.json").read_text())["dedup_text"] == (
        NEAR_DUPLICATE_DEDUP
    )
    assert "dedup_judge" not in pipe.roles_called()
    assert "scene_author" not in pipe.roles_called()[-3:]  # B never reached AUTHOR
    assert [r.job_id for r in pipe.db.registry_rows()] == [a]  # B not registered
    last_event = pipe.db.events(b, kinds={"state"})[-1]
    assert last_event.detail["by"] == "dedup" and last_event.detail["nearest_slug"] == a_slug

    # C: rainy train window — different on every axis → passes, registered.
    pipe.claude.scenario("spec_rainy_train")
    c = pipe.new_job("rain on a night train window")
    assert run_job(c, ctx=pipe.ctx(c))["state"] == "AWAITING_APPROVAL"
    c_report = json.loads((pipe.job_dir(c) / "reports" / "dedup.json").read_text())
    assert c_report["rejected"] is False and c_report["nearest_slug"] == a_slug
    assert c_report["score"] < c_report["review_threshold"] and c_report["judged"] is False
    assert json.loads((pipe.job_dir(c) / "spec.json").read_text())["dedup_text"] == (
        RAINY_TRAIN_DEDUP
    )
    assert sorted(r.job_id for r in pipe.db.registry_rows()) == sorted([a, c])

    # D: the spec_writer of a later job is told about the nearest entries (SPEC → neighbours).
    pipe.claude.scenario("spec_rainy_train")
    d = pipe.new_job("rain on a train window at dusk")
    run_job(d, ctx=pipe.ctx(d), until="spec")
    spec_prompt = [c_ for c_ in pipe.claude.calls() if c_["role"] == "spec_writer"][-1]["prompt"]
    assert RAINY_TRAIN_DEDUP in spec_prompt and "Nearest existing concepts" in spec_prompt
    assert spec_prompt.index(RAINY_TRAIN_DEDUP) < spec_prompt.index(
        json.loads((pipe.job_dir(a) / "spec.json").read_text())["dedup_text"]
    )


def test_review_band_candidate_goes_to_the_judge(pipe, fast_heavy) -> None:
    a = pipe.new_job("night shift in an orbital observatory")
    assert run_job(a, ctx=pipe.ctx(a))["state"] == "AWAITING_APPROVAL"
    a_slug = pipe.db.get_job(a).slug

    pipe.claude.scenario("spec_review_band,judge_duplicate")
    b = pipe.new_job("orbital station at sunrise")
    assert run_job(b, ctx=pipe.ctx(b))["state"] == "REJECTED"
    report = json.loads((pipe.job_dir(b) / "reports" / "dedup.json").read_text())
    assert report["rule"] == "judge" and report["judged"] is True
    assert report["nearest_slug"] == a_slug and a_slug in report["reason"]
    assert pipe.roles_called()[-1] == "dedup_judge"

    pipe.claude.scenario("spec_review_band")  # the default judge says: distinct
    c = pipe.new_job("orbital station at sunrise, take two")
    assert run_job(c, ctx=pipe.ctx(c))["state"] == "AWAITING_APPROVAL"
    report = json.loads((pipe.job_dir(c) / "reports" / "dedup.json").read_text())
    assert report["rejected"] is False and report["judged"] is True
    assert sorted(r.job_id for r in pipe.db.registry_rows()) == sorted([a, c])
