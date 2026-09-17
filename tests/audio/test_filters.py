"""Filters / modulators: block-size invariance, frequency response, LFO non-periodicity, reverb."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from loopwright.audio.base import Filter
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.filters import (
    BandPass,
    HighPass,
    LowPass,
    Reverb,
    Shelf,
    SlowLFO,
    SosCascade,
    WanderSine,
    sliding_min,
)

SR = 48000


def ac(duration_s: float = 60.0, seed: int = 1234) -> AudioCtx:
    return AudioCtx(SR, duration_s, seed, "focus", cast(Any, None))


def noise(seconds: float, channels: int = 1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = (round(seconds * SR), channels) if channels > 1 else (round(seconds * SR),)
    x = (rng.standard_normal(shape) * 0.1).astype(np.float32)
    x[100] = 0.9  # a sharp transient so delay lines carry real content
    return x


def run_filter(f: Filter, x: np.ndarray, block_s: float) -> np.ndarray:
    f.setup(SR)
    block = round(block_s * SR)
    return np.concatenate([f.process(x[i : i + block]) for i in range(0, x.shape[0], block)])


FILTERS: dict[str, Callable[[], Filter]] = {
    "lowpass": lambda: LowPass(800.0),
    "lowpass4": lambda: LowPass(2000.0, order=4),
    "highpass": lambda: HighPass(120.0),
    "bandpass": lambda: BandPass(200.0, 2000.0),
    "shelf_high": lambda: Shelf(10000.0, -3.0, "high"),
    "shelf_low": lambda: Shelf(150.0, 4.0, "low"),
    "cascade": lambda: SosCascade([HighPass(25.0), Shelf(10000.0, -3.0, "high")]),
    "reverb": lambda: Reverb(mix=0.3, size=0.6, damp=0.4),
}


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("name", sorted(FILTERS))
def test_block_size_invariance(name: str, channels: int) -> None:
    x = noise(6.0, channels)
    ref = run_filter(FILTERS[name](), x, 10.0)
    assert ref.dtype == np.float32 and ref.shape == x.shape
    for block_s in (0.7, 0.13):
        other = run_filter(FILTERS[name](), x, block_s)
        assert np.array_equal(ref, other), f"{name}/{channels}ch: block {block_s}s differs"


def test_process_before_setup_raises() -> None:
    with pytest.raises(RuntimeError):
        LowPass(100.0).process(np.zeros(8, np.float32))
    with pytest.raises(RuntimeError):
        Reverb().process(np.zeros(8, np.float32))


def sine(hz: float, seconds: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def gain_db(f: Filter, hz: float) -> float:
    y = run_filter(f, sine(hz, 2.0), 2.0)[SR:]  # steady state
    return float(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) / (0.5 / np.sqrt(2))))


def test_lowpass_highpass_bandpass_response() -> None:
    assert abs(gain_db(LowPass(1000.0), 100.0)) < 0.2
    assert gain_db(LowPass(1000.0), 8000.0) < -30
    assert abs(gain_db(HighPass(1000.0), 10000.0)) < 0.2
    assert gain_db(HighPass(1000.0), 100.0) < -35
    assert abs(gain_db(BandPass(300.0, 3000.0), 1000.0)) < 0.5
    assert gain_db(BandPass(300.0, 3000.0), 30.0) < -30
    assert gain_db(BandPass(300.0, 3000.0), 20000.0) < -25
    assert gain_db(LowPass(1000.0, order=4), 4000.0) < gain_db(LowPass(1000.0, order=2), 4000.0)


def test_shelf_response() -> None:
    hi = Shelf(10000.0, -3.0, "high")
    assert abs(gain_db(hi, 200.0)) < 0.2
    assert -3.6 < gain_db(hi, 20000.0) < -2.4
    lo = Shelf(150.0, 4.0, "low")
    assert 3.4 < gain_db(lo, 20.0) < 4.6
    assert abs(gain_db(lo, 5000.0)) < 0.2
    with pytest.raises(ValueError):
        Shelf(100.0, 1.0, cast(Any, "mid"))
    with pytest.raises(ValueError):
        BandPass(500.0, 100.0)


# --------------------------------------------------------------------------- SlowLFO


def lfo_render(lfo: SlowLFO, seconds: float, block_s: float, seed: int = 1234) -> np.ndarray:
    lfo.setup(ac(seconds, seed), "lfo")
    total, block = round(seconds * SR), round(block_s * SR)
    return np.concatenate([lfo.render(min(block, total - i)) for i in range(0, total, block)])


def test_slowlfo_block_size_invariance_and_range() -> None:
    ref = lfo_render(SlowLFO((0.5, 2.0), 3.0), 60.0, 10.0)
    for block_s in (7.0, 1.3):
        assert np.array_equal(ref, lfo_render(SlowLFO((0.5, 2.0), 3.0), 60.0, block_s))
    g = 20 * np.log10(ref.astype(np.float64))
    assert g.min() > -3.0 - 1e-3 and g.max() < 3.0 + 1e-3
    assert abs(g.mean()) < 0.2
    assert g.min() < -2.9 and g.max() > 2.9  # full depth is reached


def test_slowlfo_periods_are_redrawn_within_range() -> None:
    g = np.log(lfo_render(SlowLFO((0.5, 2.0), 3.0), 60.0, 60.0).astype(np.float64))
    rising = np.flatnonzero((g[:-1] < 0) & (g[1:] >= 0))  # cycle starts
    periods = np.diff(rising) / SR
    assert periods.size >= 20
    assert periods.min() >= 0.5 - 1e-3 and periods.max() <= 2.0 + 1e-3
    assert periods.std() > 0.1, "periods must vary (non-periodic LFO)"
    # continuity: no jumps larger than the per-sample slope of a 0.5 s cycle
    assert np.abs(np.diff(g)).max() < 3.0 * 2 * np.pi / (0.5 * SR) * 1.5


def test_wander_sine_matches_true_sine_closely() -> None:
    w = WanderSine((1.0, 1.0))
    w.setup(np.random.default_rng(0), SR)
    v = np.concatenate([w.render(997) for _ in range(49)])[:SR]
    assert np.abs(v - np.sin(2 * np.pi * np.arange(SR) / SR)).max() < 1e-5
    with pytest.raises(ValueError):
        WanderSine((2.0, 1.0))


# --------------------------------------------------------------------------- Reverb


def test_reverb_tail_decays_and_mix_zero_is_dry() -> None:
    imp = np.zeros(4 * SR, np.float32)
    imp[0] = 1.0
    y = run_filter(Reverb(mix=1.0, size=0.5, damp=0.4), imp, 4.0).astype(np.float64)
    e = [float(np.sum(y[i * SR : (i + 1) * SR] ** 2)) for i in range(4)]
    assert e[0] > e[1] > e[2] > e[3] > 0
    assert 10 * np.log10(e[3] / e[0]) < -30
    dry = run_filter(Reverb(mix=0.0), imp, 4.0)
    assert np.array_equal(dry, imp)


def test_reverb_stereo_channels_differ_and_mono_shape() -> None:
    x = noise(2.0, 2)
    y = run_filter(Reverb(mix=0.5), x, 2.0)
    assert y.shape == x.shape and not np.array_equal(y[:, 0], y[:, 1])
    m = run_filter(Reverb(mix=0.5), x[:, 0].copy(), 2.0)
    assert m.shape == (x.shape[0],)
    with pytest.raises(ValueError):
        Reverb(mix=1.5)


def test_reverb_size_controls_decay() -> None:
    imp = np.zeros(3 * SR, np.float32)
    imp[0] = 1.0
    small = run_filter(Reverb(mix=1.0, size=0.1), imp, 3.0).astype(np.float64)
    large = run_filter(Reverb(mix=1.0, size=0.9), imp, 3.0).astype(np.float64)
    tail = slice(2 * SR, 3 * SR)
    assert np.sum(large[tail] ** 2) > 10 * np.sum(small[tail] ** 2)


# --------------------------------------------------------------------------- sliding_min


@settings(max_examples=60, deadline=None)
@given(
    behind=st.integers(0, 6),
    ahead=st.integers(0, 6),
    new=st.lists(st.floats(0.0, 1.0), min_size=1, max_size=40),
    carry_seed=st.integers(0, 1000),
)
def test_sliding_min_matches_brute_force(
    behind: int, ahead: int, new: list[float], carry_seed: int
) -> None:
    rng = np.random.default_rng(carry_seed)
    carry = rng.random(behind + ahead)
    arr = np.asarray(new)
    mins, new_carry = sliding_min(carry, arr, behind, ahead)
    full = np.concatenate([carry, arr])
    w = behind + ahead + 1
    expected = np.array([full[i : i + w].min() for i in range(arr.shape[0])])
    assert np.array_equal(mins, expected)
    if behind + ahead:
        assert np.array_equal(new_carry, full[-(behind + ahead) :])
