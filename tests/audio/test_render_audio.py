"""Streaming render: FLAC output contract, cancel, progress, whole-pipeline block-size
invariance, cross-process determinism, memory ceiling (slow) and realtime budget (perf).

Named ``test_render_audio.py`` because ``tests/engine/test_render.py`` already owns the
``test_render`` module basename (pytest prepend import mode, no ``__init__.py``).
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import threading
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf

from loopwright.audio.base import Mix
from loopwright.audio.bed import Bed
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.filters import HighPass, LowPass, Reverb, SlowLFO
from loopwright.audio.master import MasterChain, calibrate_gain
from loopwright.audio.render import RenderInfo, render_audio, render_to_array
from loopwright.audio.sources import SynthDrone, SynthImpulses, SynthNoise
from loopwright.errors import JobCancelled

SR = 48000


def ac(duration_s: float = 60.0, seed: int = 1234) -> AudioCtx:
    return AudioCtx(SR, duration_s, seed, "focus", cast(Any, None))


def reference_mix() -> Mix:
    """The brief's reference: Bed(pink + LowPass + SlowLFO) + SynthDrone, plus an impulse bed
    with a reverb so every component of this agent is exercised."""
    return Mix(
        -17.0,
        [
            Bed(
                "air",
                SynthNoise("pink"),
                filters=[HighPass(30.0), LowPass(900.0)],
                gain_db=-6.0,
                lfo=SlowLFO((40.0, 90.0), 1.5),
                width=0.8,
            ),
            Bed("drone", SynthDrone(55.0), gain_db=-12.0, width=0.5),
            Bed(
                "ticks",
                SynthImpulses(0.8, decay_ms=20, color="click", jitter=0.7),
                filters=[Reverb(mix=0.3, size=0.6)],
                gain_db=-24.0,
                width=0.6,
                pan=0.2,
            ),
        ],
    )


def test_render_audio_writes_flac_atomically(tmp_path: Path) -> None:
    out = tmp_path / "audio" / "audio.flac"
    ctx = ac(5.0)
    seen: list[tuple[int, int]] = []
    master = MasterChain.from_mix(reference_mix(), SR, gain_db=3.0)
    info = render_audio(
        reference_mix(),
        ctx,
        out,
        block_s=2.0,
        master=master,
        progress=lambda i, n: seen.append((i, n)),
    )
    assert isinstance(info, RenderInfo)
    assert out.is_file() and not out.with_name("audio.flac.part").exists()
    meta = sf.info(str(out))
    assert (meta.samplerate, meta.channels, meta.format, meta.subtype) == (SR, 2, "FLAC", "PCM_24")
    assert meta.frames == ctx.total_samples == info.samples == 5 * SR
    assert info.blocks == 3 and seen == [(1, 3), (2, 3), (3, 3)]
    assert info.seconds == 5.0 and 0.0 < info.peak <= 1.0 and 0.0 < info.rms < info.peak
    assert info.wall_s > 0 and info.realtime_factor > 1
    d = info.as_dict()
    assert d["realtime_factor"] == info.realtime_factor and d["samples"] == 5 * SR


def test_file_matches_in_memory_render_to_24_bit(tmp_path: Path) -> None:
    out = tmp_path / "a.flac"
    ctx = ac(3.0)
    render_audio(
        reference_mix(), ctx, out, block_s=1.0, master=MasterChain.from_mix(reference_mix(), SR)
    )
    mem = render_to_array(
        reference_mix(), ctx, 3.0, 1.0, master=MasterChain.from_mix(reference_mix(), SR)
    )
    disk, sr = sf.read(str(out), dtype="float32")
    assert sr == SR and disk.shape == mem.shape
    assert np.abs(disk.astype(np.float64) - mem).max() < 2.0**-22  # 24-bit quantisation


def test_cancel_deletes_partial_output(tmp_path: Path) -> None:
    out = tmp_path / "c.flac"
    cancel = threading.Event()

    def progress(i: int, n: int) -> None:
        if i == 2:
            cancel.set()

    with pytest.raises(JobCancelled):
        render_audio(reference_mix(), ac(6.0), out, block_s=1.0, progress=progress, cancel=cancel)
    assert not out.exists() and not out.with_name("c.flac.part").exists()


def test_render_error_removes_partial_output(tmp_path: Path) -> None:
    class Boom(Mix):
        def render(self, n: int) -> np.ndarray:
            raise RuntimeError("boom")

    out = tmp_path / "e.flac"
    with pytest.raises(RuntimeError):
        render_audio(Boom(-17.0, [Bed("a", SynthNoise("white"))]), ac(2.0), out)
    assert not out.exists() and not out.with_name("e.flac.part").exists()


def test_whole_pipeline_block_size_invariance_60s() -> None:
    ctx = ac(60.0)

    def run(block_s: float) -> np.ndarray:
        master = MasterChain.from_mix(reference_mix(), SR, gain_db=4.0)
        return render_to_array(reference_mix(), ctx, 60.0, block_s, master=master)

    ref = run(10.0)
    assert ref.shape == (60 * SR, 2) and ref.dtype == np.float32
    for block_s in (7.0, 1.3):
        assert np.array_equal(ref, run(block_s)), block_s


def test_render_to_array_caps_at_duration_and_handles_empty() -> None:
    assert render_to_array(reference_mix(), ac(1.0), 5.0, 0.5).shape == (SR, 2)
    assert render_to_array(reference_mix(), ac(0.0), 5.0).shape == (0, 2)


def _hash_render(seed: int) -> str:
    ctx = AudioCtx(SR, 4.0, seed, "focus", cast(Any, None))
    master = MasterChain.from_mix(reference_mix(), SR, gain_db=4.0)
    y = render_to_array(reference_mix(), ctx, 4.0, 1.5, master=master)
    return hashlib.sha256(y.tobytes()).hexdigest()


def _child(seed: int, q: Any) -> None:
    q.put(_hash_render(seed))


def test_cross_process_determinism() -> None:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_child, args=(77, q)) for _ in range(2)]
    for p in procs:
        p.start()
    hashes = [q.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(timeout=120)
    assert hashes[0] == hashes[1] == _hash_render(77)
    assert _hash_render(78) != hashes[0]


# --------------------------------------------------------------------------- slow / perf


def _memory_child(q: Any) -> None:
    import tempfile

    import psutil

    proc = psutil.Process()
    peak = [proc.memory_info().rss]

    def progress(i: int, n: int) -> None:
        peak[0] = max(peak[0], proc.memory_info().rss)

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "long.flac"
        ctx = AudioCtx(SR, 20 * 60.0, 5, "sleep", cast(Any, None))
        master = MasterChain.from_mix(reference_mix(), SR, gain_db=4.0)
        info = render_audio(reference_mix(), ctx, out, master=master, progress=progress)
        q.put((peak[0], info.realtime_factor, out.stat().st_size))


@pytest.mark.slow
def test_20_minute_render_stays_under_300mb_rss() -> None:
    """Streaming keeps memory flat: the 1 h / 8 h renders use the same per-block working set,
    so the 20-minute ceiling is the expectation for any duration."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_memory_child, args=(q,))
    p.start()
    rss, rt, size = q.get(timeout=600)
    p.join(timeout=600)
    print(
        f"\n20-min render: peak RSS {rss / 1e6:.0f} MB, {rt:.1f}x realtime, {size / 1e6:.0f} MB FLAC"
    )
    assert rss < 300 * 1024 * 1024, rss
    assert size > 10e6


@pytest.mark.perf
@pytest.mark.slow
def test_reference_mix_realtime_factor(tmp_path: Path) -> None:
    """ARCHITECTURE §8 budget: ≥ 40× realtime for the golden mix; this agent's reference mix is
    asserted at 40/1.5 (testing-policy margin) and the real number is printed."""
    ctx = ac(120.0)
    gain = calibrate_gain(reference_mix, ctx, seconds=30.0)
    master = MasterChain.from_mix(reference_mix(), SR, gain_db=gain)
    runs = []
    for k in range(3):
        info = render_audio(reference_mix(), ctx, tmp_path / f"p{k}.flac", master=master)
        master = MasterChain.from_mix(reference_mix(), SR, gain_db=gain)
        runs.append(info.realtime_factor)
    median = float(np.median(runs))
    print(
        f"\nreference mix realtime factor: median {median:.1f}x (runs {[round(r, 1) for r in runs]})"
    )
    assert median >= 40.0 / 1.5, runs
