"""`lw registry similar|add-external` and `lw ideas` against the real DB and the fake CLI."""

from __future__ import annotations

import json

from tests.fakes.fake_claude import NEAR_DUPLICATE_DEDUP
from tests.registry.conftest import GOLDEN_TEXT, dedup

from loopwright.cli import app
from loopwright.pipeline.states import JobState
from loopwright.registry.dedup import open_registry
from loopwright.registry.ideas import season_hint

TRAIN = dedup(
    "sleep",
    "train compartment window",
    "rainy countryside",
    "passing fields and telegraph poles",
    "steady rain",
    "night",
    "wheels on rails and rain on glass",
)


# ------------------------------------------------------------------------------ registry
def test_registry_add_external_then_similar(db, cli_runner) -> None:
    empty = cli_runner.invoke(app, ["registry", "similar", "anything"])
    assert empty.exit_code == 0 and "no entries" in empty.output

    bad = cli_runner.invoke(app, ["registry", "add-external", "orbital station at night"])
    assert bad.exit_code == 2 and "dedup_text must match" in bad.output

    added = cli_runner.invoke(app, ["registry", "add-external", GOLDEN_TEXT])
    assert added.exit_code == 0
    assert (
        added.output.strip() == "added ext-orbital-station-viewport-low-planetary-orbit [external]"
    )
    again = cli_runner.invoke(app, ["registry", "add-external", GOLDEN_TEXT])
    assert again.exit_code == 0 and again.output == added.output  # idempotent
    sibling = cli_runner.invoke(app, ["registry", "add-external", dedup(time="station dawn")])
    assert sibling.exit_code == 0 and "-2 [external]" in sibling.output  # same slug, new text
    assert cli_runner.invoke(app, ["registry", "add-external", TRAIN]).exit_code == 0
    rows = db.registry_rows()
    assert [r.status for r in rows] == ["external"] * 3 and all(r.job_id is None for r in rows)

    near = cli_runner.invoke(app, ["registry", "similar", NEAR_DUPLICATE_DEDUP])
    assert near.exit_code == 0, near.output
    lines = near.output.splitlines()
    assert lines[0].startswith("embedder hashing-v1: reject >= 0.92, review >= 0.70")
    assert "REJECT" in lines[1] and "ext-orbital-station-viewport-low-planetary-orbit" in lines[1]
    assert lines[-2].split()[0] < "0.30" and "ext-train" in lines[-2]

    as_json = cli_runner.invoke(app, ["registry", "similar", "rain on a train window", "--json"])
    data = json.loads(as_json.output)
    assert data["embedder"] == "hashing-v1" and (data["reject"], data["review"]) == (0.92, 0.7)
    assert data["neighbours"][0]["slug"] == "ext-train-compartment-window-rainy-countryside"
    assert set(data["neighbours"][0]) == {"slug", "dedup_text", "score", "status", "job_id"}
    assert len(data["neighbours"]) == 3
    assert data["neighbours"][1]["score"] < data["neighbours"][0]["score"]

    assert cli_runner.invoke(app, ["registry", "similar", "  "]).exit_code == 2


def test_registry_similar_caps_at_ten(db, cli_runner) -> None:
    reg = open_registry(db, __import__("loopwright.config", fromlist=["Config"]).Config())
    for i in range(12):
        reg.add(f"e{i}", dedup(time=f"hour {i}"), status="published")
    out = cli_runner.invoke(app, ["registry", "similar", GOLDEN_TEXT, "--json"])
    assert len(json.loads(out.output)["neighbours"]) == 10


# --------------------------------------------------------------------------------- ideas
def test_ideas_filters_and_prints(pipe, cli_runner) -> None:
    reg = open_registry(pipe.db, pipe.cfg)
    reg.add("orbital-observatory-night-shift", GOLDEN_TEXT, status="published")
    pipe.claude.scenario("ideas_mixed")

    out = cli_runner.invoke(app, ["ideas", "--n", "4"])
    assert out.exit_code == 0, out.output
    text = out.output
    assert text.startswith("2 idea(s) kept, 2 dropped (embedder hashing-v1, drop at >= 0.70)")
    assert "1. [sleep] Rain on the window of a mountain hut" in text
    assert "2. [focus] Lighthouse lamp room" in text
    assert "dropped: too close to 'orbital-observatory-night-shift'" in text
    assert "dropped: dedup_text is not in the canonical format" in text
    assert "lw run" not in text

    call = pipe.claude.calls()[-1]
    assert call["role"] == "ideator" and call["cwd"] == str(pipe.root)
    assert GOLDEN_TEXT in call["prompt"] and "Ideas wanted: 4" in call["prompt"]
    assert season_hint() in call["prompt"]
    assert "--allowedTools" in call["argv"] and "Read" in call["argv"]
    assert call["env"]["LW_RUNTIME"] == "1"
    assert pipe.db.list_jobs() == []  # no --create: nothing made
    assert [r.slug for r in pipe.db.registry_rows()] == ["orbital-observatory-night-shift"]


def test_ideas_json_and_create(pipe, cli_runner) -> None:
    pipe.claude.scenario("ideas_mixed")
    out = cli_runner.invoke(app, ["ideas", "--create", "--json"])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert data["requested"] == 10 and data["review_threshold"] == 0.7
    assert [i["purpose"] for i in data["kept"]] == ["sleep", "focus", "focus"]  # registry empty
    assert [i["drop_reason"] for i in data["dropped"]] == [
        "dedup_text is not in the canonical format"
    ]
    jobs = {j.id: j for j in pipe.db.list_jobs()}
    assert len(jobs) == 3
    for item in data["kept"]:
        job = jobs[item["job_id"]]
        assert job.state is JobState.CREATED and job.prompt == item["prompt"]
        assert job.purpose == item["purpose"]
        inp = json.loads((pipe.job_dir(job.id) / "input.json").read_text())
        assert inp["source"] == "ideator" and inp["idea_dedup_text"] == item["dedup_text"]
    assert pipe.db.registry_rows() == []  # ideas are not registered until their DEDUP stage


def test_ideas_purpose_hint_and_batch_dedup(pipe, cli_runner) -> None:
    pipe.claude.scenario("ideas_mixed")
    out = cli_runner.invoke(app, ["ideas", "--purpose", "focus", "--json"])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert {i["purpose"] for i in data["kept"]} == {"focus"}
    assert "Purpose hint: focus" in pipe.claude.calls()[-1]["prompt"]
    assert cli_runner.invoke(app, ["ideas", "--purpose", "calm"]).exit_code == 2
    assert cli_runner.invoke(app, ["ideas", "--n", "0"]).exit_code == 2


def test_ideas_batch_near_duplicates_dropped(registry, db) -> None:
    from loopwright.llm.contracts import Idea
    from loopwright.registry.ideas import filter_ideas

    ideas = [
        Idea(prompt="a train at night in the rain", purpose="sleep", dedup_text=TRAIN),
        Idea(
            prompt="the same train, late evening",
            purpose="sleep",
            dedup_text=dedup(
                "sleep",
                "train compartment window",
                "rainy countryside",
                "passing fields and telegraph poles",
                "steady rain",
                "late evening",
                "wheels on rails and rain on glass",
            ),
        ),
        Idea(
            prompt="purpose mismatch", purpose="focus", dedup_text=TRAIN.replace("sleep", "relax")
        ),
    ]
    rep = filter_ideas(registry, ideas, review=0.70)
    assert [i.kept for i in rep.kept + rep.dropped] == [True, False, False]
    assert rep.dropped[0].drop_reason == "too close to another idea in this batch"
    assert rep.dropped[1].drop_reason == "dedup_text purpose differs from the idea's purpose"


def test_ideas_empty_and_quota(pipe, cli_runner) -> None:
    pipe.claude.scenario("ideas_empty")
    out = cli_runner.invoke(app, ["ideas"])
    assert out.exit_code == 0 and out.output.startswith("0 idea(s) kept, 0 dropped")
    pipe.claude.scenario("usage_limit")
    out = cli_runner.invoke(app, ["ideas"])
    assert out.exit_code == 4 and "error:" in out.output
