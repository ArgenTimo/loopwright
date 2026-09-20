"""RENDERING stage end to end with real ffmpeg (ARCHITECTURE §7.8, §8.4, §14).

These are `slow`: they render a genuine 4K H.264 file and a genuine FLAC soundscape and then let
`ffprobe` judge them. R1–R7 are asserted against that real probe, not against the report the
stage wrote about itself.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from tests.publish.conftest import JobFixture, publish_plan

from loopwright.engine.export import ffprobe_info
from loopwright.errors import JobCancelled
from loopwright.pipeline import runner
from loopwright.pipeline.stages import package, render
from loopwright.pipeline.stages.common import StageError, load_spec
from loopwright.pipeline.states import JobState

pytestmark = pytest.mark.slow

RENDER_SECONDS = 60.0


def fast_encode(job: JobFixture, seconds: float = RENDER_SECONDS) -> None:
    """Keep the test under a couple of minutes: the x264 preset does not change R1–R7."""
    job.db.set_flags(job.id, render_seconds=seconds, render_preset="ultrafast", render_crf=28)


@pytest.fixture
def rendering(render_job: JobFixture) -> JobFixture:
    render_job.db.transition(render_job.id, JobState.RENDERING, {"by": "test"})
    render_job.db.update_job(render_job.id, publish_at="2099-01-01T14:00:00Z")
    fast_encode(render_job)
    return render_job


# ------------------------------------------------------------------------------ the happy path
def test_rendering_produces_a_real_4k_file_that_passes_r1_r7(rendering: JobFixture) -> None:
    t0 = time.perf_counter()
    outcome = render.run(rendering.ctx())
    wall = time.perf_counter() - t0

    assert outcome.next is JobState.PACKAGED
    final = rendering.dir / "render" / "final.mp4"
    info = ffprobe_info(final)
    print(
        f"\nM6 render: {info['width']}x{info['height']} {info['codec_name']}/{info['pix_fmt']} "
        f"{info['color_space']}/{info['color_primaries']}/{info['color_transfer']} "
        f"{info['duration']:.2f}s audio={info['audio_codec']} {info['sample_rate']}Hz "
        f"{info['channels']}ch {int(info['bit_rate']) // 1000}kbps "
        f"size={final.stat().st_size / 1e6:.1f}MB wall={wall:.0f}s"
    )

    # R1–R3: the container is what §7.8 promises
    assert (info["width"], info["height"]) == (3840, 2160)
    assert info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p"
    assert (info["color_space"], info["color_primaries"], info["color_transfer"]) == (
        "bt709",
        "bt709",
        "bt709",
    )
    # R4: the requested duration, not the loop length
    assert abs(info["duration"] - RENDER_SECONDS) <= 1.0
    # R5: AAC 48 kHz stereo ≥ 192 kbps
    assert info["audio_codec"] == "aac"
    assert int(info["sample_rate"]) == 48000 and int(info["channels"]) == 2
    assert int(info["bit_rate"]) >= 192_000
    # R6/R7
    assert final.stat().st_size > 1_000_000 * (RENDER_SECONDS / 3600)
    ok, moov, mdat = render.faststart(final)
    assert ok, f"moov@{moov} mdat@{mdat}"

    report = rendering.read("reports/render_qc.json")
    assert [c["id"] for c in report["checks"]] == ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]
    assert report["passed"], report["summary"]
    assert report["kind"] == "visual"

    # the audio was rendered for the full duration and QC'd on the whole file (§8.5, final=True)
    audio = rendering.dir / "render" / "audio.flac"
    assert abs(ffprobe_info(audio)["duration"] - RENDER_SECONDS) <= 1.0
    qc = rendering.read("reports/audio_qc.json")
    assert qc["passed"], qc["summary"]
    assert {c["id"] for c in qc["checks"]} >= {"A1", "A2", "A10"}

    # packaging ran as the tail of RENDERING
    assert (rendering.dir / "render" / "thumbnail.jpg").is_file()
    assert rendering.read("reports/metadata_lint.json")["passed"]
    payload = rendering.read("publish/metadata.json")
    assert payload["status"]["privacyStatus"] == "private"
    assert payload["status"]["publishAt"] == "2099-01-01T14:00:00Z"
    assert payload["snippet"]["title"] == publish_plan(rendering.cfg)["title"]

    phases = {e["phase"] for e in rendering.events("render_progress")}
    assert phases == {"frames", "audio", "mux"}, "the UI needs all three phases (§21.3)"


def test_a_second_run_reuses_the_loop_and_audio_renders(rendering: JobFixture) -> None:
    render.run(rendering.ctx())
    loop = rendering.dir / "render" / "loop.mp4"
    audio = rendering.dir / "render" / "audio.flac"
    before = (loop.stat().st_mtime_ns, audio.stat().st_mtime_ns)

    t0 = time.perf_counter()
    outcome = render.run(rendering.ctx())
    again = time.perf_counter() - t0

    assert outcome.next is JobState.PACKAGED
    assert (loop.stat().st_mtime_ns, audio.stat().st_mtime_ns) == before
    assert (rendering.dir / "render" / "final.mp4").is_file()
    print(f"M6 render: re-render (cached loop+audio) in {again:.1f}s")


def test_changing_the_scene_invalidates_the_cached_loop(rendering: JobFixture) -> None:
    render.run(rendering.ctx())
    loop = rendering.dir / "render" / "loop.mp4"
    before = loop.stat().st_mtime_ns
    src = rendering.dir / "scene" / "scene.py"
    src.write_text(src.read_text().replace("density=0.003", "density=0.006"))

    render.run(rendering.ctx())

    assert loop.stat().st_mtime_ns != before, "a changed scene must be re-encoded"


# -------------------------------------------------------------------------------- cancellation
def test_cancel_during_the_frame_render_leaves_no_partial_output(rendering: JobFixture) -> None:
    """§21.4: the aborted stage's partial outputs are deleted, the workspace is kept."""
    cancel = threading.Event()
    ctx = rendering.ctx(cancel)
    render_dir = rendering.dir / "render"
    stale = render_dir / "final.mp4"
    stale.write_bytes(b"a previous render")  # cleanup must drop it too

    def cancel_once_encoding() -> None:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if list(render_dir.glob("*.part")):
                cancel.set()
                return
            time.sleep(0.05)
        cancel.set()  # never block the test

    watcher = threading.Thread(target=cancel_once_encoding, daemon=True)
    watcher.start()
    with pytest.raises(JobCancelled):
        render.run(ctx)
    watcher.join(timeout=5)
    render.cleanup(ctx)  # what the runner does on JobCancelled

    assert not stale.exists(), "a cancelled render must not leave the old final.mp4"
    assert not list(render_dir.glob("*.part")) and not list(render_dir.glob("*.part.*"))
    assert not (render_dir / "loop.mp4").exists(), "an interrupted encode leaves no loop.mp4"
    assert (rendering.dir / "spec.json").is_file(), "the workspace itself is kept"


def test_the_runner_cancels_rendering_and_can_resume(rendering: JobFixture) -> None:
    cancel = threading.Event()
    ctx = rendering.ctx(cancel)
    cancel.set()

    result = runner.run_job(rendering.id, until="render", ctx=ctx)

    assert result["state"] == JobState.CANCELLED
    assert result["flags"]["cancelled_in"] == JobState.RENDERING
    assert not (rendering.dir / "render" / "final.mp4").exists()

    resumed = runner.run_job(rendering.id, until="render", ctx=rendering.ctx())
    assert resumed["state"] == JobState.PACKAGED, resumed.get("error")
    assert (rendering.dir / "render" / "final.mp4").is_file()


# ------------------------------------------------------------------------------------ failures
def test_a_pending_asset_blocks_the_final_render_and_names_it(
    rendering: JobFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A10 only warns during AUDIO_QC; at the final render it fails (D-026)."""
    render.run(rendering.ctx())  # fills the caches so the retry is quick
    qc = rendering.dir / "reports" / "audio_qc.json"
    doc = rendering.read("reports/audio_qc.json")
    for check in doc["checks"]:
        if check["id"] == "A10":
            check.update(
                passed=False,
                warning=False,
                value=1,
                details={"used": 1, "non_cc0": [], "pending": ["fs-12345"], "final": True},
            )
    doc["passed"] = False
    qc.write_text(json.dumps(doc))
    # invalidate the audio cache so the stage re-reads the QC report
    (rendering.dir / "render" / "audio.json").unlink()
    (rendering.dir / "render" / "audio.flac").unlink()

    from loopwright.pipeline.audio_render import render_job_audio as real_render

    def keep_report(job_dir: Path, *a: object, **kw: object) -> dict[str, object]:
        """Render the audio but leave the doctored QC report in place."""
        saved = (Path(job_dir) / "reports" / "audio_qc.json").read_text()
        try:
            return real_render(job_dir, *a, **kw)  # type: ignore[arg-type]
        finally:
            (Path(job_dir) / "reports" / "audio_qc.json").write_text(saved)

    monkeypatch.setattr(render, "render_job_audio", keep_report)
    with pytest.raises(StageError) as exc:
        render.run(rendering.ctx())

    message = str(exc.value)
    assert "fs-12345" in message and "lw assets approve fs-12345" in message


def test_a_failing_metadata_lint_fails_the_stage(rendering: JobFixture) -> None:
    spec_path = rendering.dir / "spec.json"
    doc = json.loads(spec_path.read_text())
    doc["publish"]["title"] = "Test Observatory — Ambience"  # no purpose keyword, no duration
    spec_path.write_text(json.dumps(doc))

    with pytest.raises(StageError) as exc:
        render.run(rendering.ctx())

    assert "M2" in str(exc.value)
    assert rendering.read("reports/metadata_lint.json")["passed"] is False
    assert (rendering.dir / "render" / "final.mp4").is_file(), "the render itself succeeded"


# --------------------------------------------------------------------------------- render_hours
@pytest.mark.parametrize("hours", [1, 3, 8, 10])
def test_render_hours_flag_overrides_the_spec(rendering: JobFixture, hours: int) -> None:
    rendering.db.set_flags(rendering.id, render_hours=hours)
    ctx = rendering.ctx()
    spec = load_spec(ctx)
    assert render.render_hours(ctx, spec) == hours
    # the seconds override still wins for the test render itself
    assert render.render_seconds(ctx, spec) == RENDER_SECONDS


def test_an_invalid_render_hours_flag_falls_back_to_the_spec(rendering: JobFixture) -> None:
    rendering.db.set_flags(rendering.id, render_hours=7)
    ctx = rendering.ctx()
    spec = load_spec(ctx)
    assert render.render_hours(ctx, spec) == spec.duration_hours == 3


def test_packaging_alone_can_be_re_run(rendering: JobFixture) -> None:
    render.run(rendering.ctx())
    (rendering.dir / "render" / "thumbnail.jpg").unlink()

    outcome = package.run(rendering.ctx())

    assert outcome.next is JobState.PACKAGED
    assert (rendering.dir / "render" / "thumbnail.jpg").is_file()


def test_a_cached_render_still_reports_every_phase(rendering: JobFixture) -> None:
    """The UI phase bar must complete even when nothing had to be re-rendered (§21.3)."""
    render.run(rendering.ctx())
    before = len(rendering.events("render_progress"))

    render.run(rendering.ctx())

    phases = {e["phase"] for e in rendering.events("render_progress")[before:]}
    assert phases == {"frames", "audio", "mux"}
