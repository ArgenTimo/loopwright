"""Mastering: chain invariance, limiter ceiling, compressor curve, loudness measurement and
calibration, ffmpeg verification."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyloudnorm as pyln
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from loopwright.audio.base import Mix
from loopwright.audio.bed import Bed
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.master import (
    MasterChain,
    StreamingLoudness,
    TruePeakEstimator,
    calibrate_gain,
    measure_loudness,
    verify_file_loudness,
)
from loopwright.audio.render import render_audio, render_to_array
from loopwright.audio.sources import SynthNoise
from loopwright.errors import LoopwrightError

SR = 48000


def ac(duration_s: float = 60.0, seed: int = 1234) -> AudioCtx:
    return AudioCtx(SR, duration_s, seed, "focus", cast(Any, None))


def hot_signal(seconds: float = 4.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((round(seconds * SR), 2)) * 0.3).astype(np.float32)
    x[SR] = 1.5
    x[100000:100010] = 1.2
    x[150000, 0] = -1.4
    return x


def run_chain(x: np.ndarray, block_s: float, **kw: Any) -> np.ndarray:
    m = MasterChain(SR, -17.0, **kw)
    block = round(block_s * SR)
    return np.concatenate([m.process(x[i : i + block]) for i in range(0, x.shape[0], block)])


def stereo_sine(hz: float, amp: float, seconds: float = 3.0) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    s = (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    return np.stack([s, s], axis=1)


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2))))


def test_master_chain_block_size_invariance() -> None:
    x = hot_signal(6.0)
    ref = run_chain(x, 10.0, gain_db=6.0)
    assert ref.dtype == np.float32 and ref.shape == x.shape
    for block_s in (0.7, 0.13):
        assert np.array_equal(ref, run_chain(x, block_s, gain_db=6.0)), block_s


def test_limiter_holds_true_peak_at_ceiling() -> None:
    for ceiling in (-1.5, -3.0):
        y = run_chain(hot_signal(), 1.0, true_peak_dbtp=ceiling, gain_db=6.0)
        _, tp = measure_loudness(y, SR)
        assert tp <= ceiling + 0.05, (ceiling, tp)
        assert tp > ceiling - 0.6, "limiter engaged far below the ceiling"


def test_quiet_signal_is_not_limited_or_compressed() -> None:
    x = stereo_sine(1000.0, 0.03)  # −33 dBFS RMS
    m = MasterChain(SR, -17.0)
    y = m.process(x)
    assert m.max_limiting_db == 0.0 and m.max_compression_db == 0.0
    lat = m.latency_samples
    assert abs(rms_db(y[SR:]) - rms_db(x[SR - lat : -lat])) < 0.05


def test_compressor_ratio_above_threshold() -> None:
    x = stereo_sine(1000.0, 10 ** (-10 / 20) * np.sqrt(2), 4.0)  # −10 dBFS RMS: 8 dB over
    m = MasterChain(SR, -17.0)
    y = m.process(x)
    reduction = rms_db(x[2 * SR :]) - rms_db(y[2 * SR :])
    assert 2.2 < reduction < 3.1, reduction  # 8 dB · (1 − 1/1.5) ≈ 2.67 dB
    assert 2.2 < m.max_compression_db < 3.1


def test_lowcut_and_high_shelf() -> None:
    m = MasterChain(SR, -17.0, lowcut_hz=25.0, highshelf=(10000.0, -3.0))
    y = m.process(stereo_sine(10.0, 0.05, 4.0))
    assert rms_db(y[2 * SR :]) < rms_db(stereo_sine(10.0, 0.05)) - 12
    m2 = MasterChain(SR, -17.0)
    y2 = m2.process(stereo_sine(20000.0, 0.05, 2.0))
    assert -3.6 < rms_db(y2[SR:]) - rms_db(stereo_sine(20000.0, 0.05)) < -2.4


def test_latency_is_reported() -> None:
    x = np.zeros((SR, 2), np.float32)
    x[1000] = 0.2
    m = MasterChain(SR, -17.0)
    y = m.process(x)
    assert np.argmax(np.abs(y[:, 0])) == 1000 + m.latency_samples
    assert m.describe()["latency_samples"] == m.latency_samples


def test_from_mix_and_shape_validation() -> None:
    mix = Mix(-21.0, [Bed("a", SynthNoise("pink"))], true_peak_dbtp=-2.0, lowcut_hz=30.0)
    m = MasterChain.from_mix(mix, SR, gain_db=1.5)
    assert (m.target_lufs, m.true_peak_dbtp, m.lowcut_hz, m.gain_db) == (-21.0, -2.0, 30.0, 1.5)
    with pytest.raises(ValueError):
        m.process(np.zeros(100, np.float32))


# --------------------------------------------------------------------------- true peak


def test_true_peak_estimator_sees_intersample_peaks() -> None:
    t = np.arange(SR) / SR
    # SR/4 with a π/4 phase: every sample is ±0.9·sin(π/4) = ±0.636, true peak 0.9 between them
    x = (0.9 * np.sin(2 * np.pi * (SR / 4) * t + np.pi / 4))[:, None]
    est = TruePeakEstimator().process(x, 0.0).max()
    assert np.abs(x).max() < 0.65
    assert abs(est - 0.9) < 0.01
    _, tp = measure_loudness(x, SR)
    assert abs(tp - 20 * np.log10(0.9)) < 0.1


def test_true_peak_gate_matches_full_computation_where_it_matters() -> None:
    x = hot_signal().astype(np.float64)
    ceiling = 10 ** (-1.5 / 20)
    full = TruePeakEstimator().process(x, 0.0)
    gated = TruePeakEstimator().process(x, ceiling)
    hot = full >= ceiling
    assert hot.sum() > 100
    assert np.array_equal(full[hot], gated[hot])
    assert (gated[~hot] < ceiling).all()


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    level=st.floats(0.2, 1.5),
    spike=st.floats(0.8, 4.0),
    ceiling_db=st.floats(-6.0, -0.5),
)
def test_limiter_never_exceeds_ceiling(
    seed: int, level: float, spike: float, ceiling_db: float
) -> None:
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((SR // 2, 2)) * level).astype(np.float32)
    for _ in range(3):
        x[int(rng.integers(0, SR // 2)), int(rng.integers(0, 2))] = spike
    y = MasterChain(SR, -17.0, true_peak_dbtp=ceiling_db).process(x)
    tp = 20 * np.log10(max(TruePeakEstimator().process(y, 0.0).max(), 1e-9))
    assert tp <= ceiling_db + 0.1, (tp, ceiling_db)


# --------------------------------------------------------------------------- loudness


def test_streaming_loudness_matches_pyloudnorm() -> None:
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((20 * SR, 2)) * 0.05).astype(np.float32)
    x[5 * SR : 8 * SR] *= 0.02  # a quiet stretch to exercise the gates
    ref = pyln.Meter(SR).integrated_loudness(x.astype(np.float64))
    for block in (7001, 48000, 20 * SR):
        m = StreamingLoudness(SR)
        for i in range(0, x.shape[0], block):
            m.feed(x[i : i + block])
        assert abs(m.integrated_lufs() - ref) < 0.01, block
    empty = StreamingLoudness(SR)
    empty.feed(np.zeros((SR, 2), np.float32))
    assert empty.integrated_lufs() == float("-inf")


def test_measure_loudness_sine_reference() -> None:
    x = stereo_sine(1000.0, 0.1, 5.0)
    lufs, tp = measure_loudness(x, SR)
    assert abs(lufs - pyln.Meter(SR).integrated_loudness(x.astype(np.float64))) < 1e-6
    assert abs(tp - 20 * np.log10(0.1)) < 0.05


def two_bed_mix() -> Mix:
    return Mix(
        -17.0,
        [
            Bed("air", SynthNoise("pink"), gain_db=-6.0, width=0.8),
            Bed("floor", SynthNoise("brown"), gain_db=-14.0, width=0.6),
        ],
    )


def test_calibrate_gain_hits_target_with_fresh_mix() -> None:
    calls = 0

    def factory() -> Mix:
        nonlocal calls
        calls += 1
        return two_bed_mix()

    ctx = ac(60.0)
    g = calibrate_gain(factory, ctx, seconds=12.0, block_s=5.0)
    assert calls == 1 and np.isfinite(g)
    master = MasterChain.from_mix(two_bed_mix(), SR, gain_db=g)
    y = render_to_array(two_bed_mix(), ctx, 12.0, block_s=5.0, master=master)
    lufs, tp = measure_loudness(y, SR)
    assert abs(lufs - (-17.0)) < 0.5, (lufs, g)
    assert tp <= -1.5 + 0.05
    # the calibration pass must not consume the stream of the mix it was given
    assert np.array_equal(
        render_to_array(two_bed_mix(), ctx, 2.0), render_to_array(factory(), ctx, 2.0)
    )


def test_calibrate_gain_rejects_silence() -> None:
    silent = lambda: Mix(-17.0, [Bed("z", SynthNoise("white", gain_db=-200.0))])  # noqa: E731
    with pytest.raises(LoopwrightError):
        calibrate_gain(silent, ac(10.0), seconds=3.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_verify_file_loudness_agrees_with_in_memory_measurement(tmp_path: Path) -> None:
    ctx = ac(12.0)
    g = calibrate_gain(two_bed_mix, ctx, seconds=12.0, block_s=4.0)
    master = MasterChain.from_mix(two_bed_mix(), SR, gain_db=g)
    out = tmp_path / "m.flac"
    render_audio(two_bed_mix(), ctx, out, block_s=4.0, master=master)
    rep = verify_file_loudness(out)
    assert rep["path"] == str(out)
    lufs, tp = measure_loudness(
        render_to_array(
            two_bed_mix(), ctx, 12.0, 4.0, master=MasterChain.from_mix(two_bed_mix(), SR, g)
        ),
        SR,
    )
    assert abs(float(rep["integrated_lufs"]) - lufs) < 0.5
    assert abs(float(rep["true_peak_dbtp"]) - tp) < 0.3
    assert abs(float(rep["integrated_lufs"]) + 17.0) < 1.0
    with pytest.raises(LoopwrightError):
        verify_file_loudness(tmp_path / "missing.flac")
    with pytest.raises(LoopwrightError):
        verify_file_loudness(out, ffmpeg="definitely-not-ffmpeg-binary")
