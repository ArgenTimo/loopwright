"""Sources: block-size invariance, determinism, spectral colour, impulse statistics."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from scipy import signal

from loopwright.audio.base import Source
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.sources import SynthDrone, SynthImpulses, SynthNoise

SR = 48000


def ac(duration_s: float = 60.0, seed: int = 1234) -> AudioCtx:
    return AudioCtx(SR, duration_s, seed, "focus", cast(Any, None))


def render_blocks(src: Source, seconds: float, block_s: float, seed: int = 1234) -> np.ndarray:
    src.setup(ac(seconds, seed), "t")
    total = round(seconds * SR)
    block = round(block_s * SR)
    parts = [src.render(min(block, total - i)) for i in range(0, total, block)]
    return np.concatenate(parts)


SOURCES: dict[str, Callable[[], Source]] = {
    "white": lambda: SynthNoise("white"),
    "pink": lambda: SynthNoise("pink"),
    "brown": lambda: SynthNoise("brown", gain_db=-3),
    "drone": lambda: SynthDrone(110.0, [(1, 0), (2, -12), (3, -18)], detune_cents=3.0),
    "click": lambda: SynthImpulses(20.0, decay_ms=30, color="click"),
    "drip": lambda: SynthImpulses(4.0, decay_ms=40, color="drip", jitter=1.0),
    "crackle": lambda: SynthImpulses(12.0, decay_ms=25, color="crackle", jitter=0.0),
}


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_block_size_invariance_60s(name: str) -> None:
    ref = render_blocks(SOURCES[name](), 60.0, 10.0)
    assert ref.dtype == np.float32 and ref.shape == (60 * SR,)
    for block_s in (7.0, 1.3):
        other = render_blocks(SOURCES[name](), 60.0, block_s)
        assert np.array_equal(ref, other), f"{name}: block {block_s}s differs"


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_deterministic_hash_and_seed_sensitivity(name: str) -> None:
    a = render_blocks(SOURCES[name](), 60.0, 10.0, seed=1)
    b = render_blocks(SOURCES[name](), 60.0, 10.0, seed=1)
    c = render_blocks(SOURCES[name](), 60.0, 10.0, seed=2)
    ha, hb, hc = (hashlib.sha256(x.tobytes()).hexdigest() for x in (a, b, c))
    assert ha == hb
    assert ha != hc, "different seed must change the samples"
    assert np.isfinite(a).all()


def test_rng_name_isolation() -> None:
    a = SynthNoise("white")
    b = SynthNoise("white")
    a.setup(ac(), "bed.source")
    b.setup(ac(), "other.source")
    assert not np.array_equal(a.render(4096), b.render(4096))


def test_render_before_setup_raises() -> None:
    with pytest.raises(RuntimeError):
        SynthNoise("pink").render(10)
    with pytest.raises(RuntimeError):
        SynthDrone(100.0).render(10)
    with pytest.raises(RuntimeError):
        SynthImpulses(1.0).render(10)


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        SynthNoise(cast(Any, "blue"))
    with pytest.raises(ValueError):
        SynthImpulses(0.0)
    with pytest.raises(ValueError):
        SynthImpulses(1.0, color=cast(Any, "pop"))
    with pytest.raises(ValueError):
        SynthDrone(0.0)


# --------------------------------------------------------------------------- noise colours


def octave_band_db(x: np.ndarray, centers: list[int]) -> list[float]:
    f, p = signal.welch(x.astype(np.float64), SR, nperseg=8192)
    out = []
    for lo in centers:
        m = (f >= lo) & (f < 2 * lo)
        out.append(float(10 * np.log10(p[m].sum())))
    return out


@pytest.mark.parametrize("color", ["white", "pink", "brown"])
def test_noise_rms_near_quarter(color: str) -> None:
    x = render_blocks(SynthNoise(cast(Any, color)), 10.0, 10.0)
    rms = float(np.sqrt(np.mean(x[SR:] ** 2)))  # skip the filter warm-up
    assert 0.2 < rms < 0.3, rms


def test_noise_gain_db_scales_rms() -> None:
    a = render_blocks(SynthNoise("white"), 2.0, 2.0)
    b = render_blocks(SynthNoise("white", gain_db=-6.0), 2.0, 2.0)
    ratio = float(np.sqrt(np.mean(b**2)) / np.sqrt(np.mean(a**2)))
    assert abs(20 * np.log10(ratio) + 6.0) < 0.05


def test_pink_is_flat_per_octave_and_white_rises_3db_per_octave() -> None:
    bands = [125, 250, 500, 1000, 2000, 4000, 8000]
    pink = octave_band_db(render_blocks(SynthNoise("pink"), 20.0, 10.0)[SR:], bands)
    assert max(pink) - min(pink) < 1.5, pink
    white = octave_band_db(render_blocks(SynthNoise("white"), 20.0, 10.0), bands)
    slopes = np.diff(white)
    assert np.all((slopes > 2.0) & (slopes < 4.0)), white


def test_brown_falls_6db_per_octave_in_psd() -> None:
    """PSD −6 dB/oct ⇒ octave *band* power (band width doubles) falls 3 dB per octave."""
    bands = [250, 500, 1000, 2000]
    brown = octave_band_db(render_blocks(SynthNoise("brown"), 20.0, 10.0)[SR:], bands)
    slopes = np.diff(brown)
    assert np.all((slopes < -2.0) & (slopes > -4.5)), brown


# --------------------------------------------------------------------------- drone


def test_drone_partials_and_level() -> None:
    src = SynthDrone(110.0, [(1, 0), (2, -12)], detune_cents=3.0)
    x = render_blocks(src, 8.0, 8.0).astype(np.float64)
    f, p = signal.welch(x, SR, nperseg=1 << 16)
    peak_idx = np.argsort(p)[::-1][:8]
    peaks = sorted({round(float(f[i]) / 5) * 5 for i in peak_idx})
    assert 110 in peaks, peaks
    assert 220 in peaks, peaks
    assert np.abs(x).max() <= 0.25 * (1 + 10 ** (-12 / 20)) + 1e-3
    assert abs(x.mean()) < 1e-3
    # the detuned pair beats: the amplitude envelope of the fundamental is not constant
    env = np.abs(signal.hilbert(x[: 4 * SR]))
    assert env.max() / max(env.min(), 1e-6) > 1.5


def test_drone_frequency_accuracy_without_detune() -> None:
    src = SynthDrone(200.0, [(1, 0)], detune_cents=0.0, drift_period_s=(1.0, 1.5))
    x = render_blocks(src, 6.0, 6.0).astype(np.float64)
    zc = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    hz = SR / np.diff(zc)
    assert abs(hz.mean() - 200.0) < 0.05
    # detune 0 ⇒ the pair is one sine and the drift amplitude (detune/2) is zero
    assert hz.std() < 0.05


def test_drone_drifts_by_half_detune_non_periodically() -> None:
    """±20 cents of drift around 200 Hz is ±2.3 Hz; 0.2 s zero-crossing windows track it."""
    src = SynthDrone(200.0, [(1, 0)], detune_cents=40.0, drift_period_s=(1.0, 1.0))
    x = render_blocks(src, 6.0, 6.0).astype(np.float64)
    win = SR // 5
    est = []
    for i in range(0, x.shape[0] - win, win):
        seg = x[i : i + win]
        zc = np.flatnonzero((seg[:-1] < 0) & (seg[1:] >= 0))
        est.append(float(np.median(SR / np.diff(zc))))
    hz = np.asarray(est)
    assert abs(hz.mean() - 200.0) < 0.6
    assert 3.0 < hz.max() - hz.min() < 5.5, hz


# --------------------------------------------------------------------------- impulses


def onsets(x: np.ndarray, thresh: float = 0.05, refractory: int = 200) -> np.ndarray:
    hot = np.flatnonzero(np.abs(x) > thresh)
    if hot.size == 0:
        return hot
    keep = [hot[0]]
    for i in hot[1:]:
        if i - keep[-1] > refractory:
            keep.append(i)
    return np.asarray(keep)


def test_impulse_rate_matches_poisson_expectation() -> None:
    x = render_blocks(SynthImpulses(5.0, decay_ms=5, color="click", jitter=1.0), 60.0, 10.0)
    n = onsets(x, refractory=SR // 40).size
    assert 220 <= n <= 380, n  # 300 ± ~4.6σ


def test_impulse_jitter_zero_is_regular() -> None:
    x = render_blocks(SynthImpulses(4.0, decay_ms=5, color="click", jitter=0.0), 5.0, 5.0)
    idx = onsets(x, refractory=SR // 40)
    gaps = np.diff(idx)
    assert gaps.size >= 15
    assert gaps.max() - gaps.min() <= 2, gaps


def test_impulse_gain_varies_and_tail_carries_across_block_edge() -> None:
    src = SynthImpulses(50.0, decay_ms=60, color="drip", jitter=0.5)
    x = render_blocks(src, 4.0, 4.0)
    idx = onsets(x, refractory=SR // 100)
    peaks = np.array([np.abs(x[i : i + SR // 100]).max() for i in idx])
    assert peaks.std() / peaks.mean() > 0.05
    # a one-shot straddling the boundary between blocks is identical to the unsplit render
    y = render_blocks(SynthImpulses(50.0, decay_ms=60, color="drip", jitter=0.5), 4.0, 0.01)
    assert np.array_equal(x, y)
