"""Bed track: stereo widening semantics, gain/LFO application, block-size invariance."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from loopwright.audio.base import Mix, Track
from loopwright.audio.bed import Bed, Widener
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.filters import HighPass, LowPass, SlowLFO
from loopwright.audio.sources import SynthDrone, SynthNoise

SR = 48000


def ac(duration_s: float = 60.0, seed: int = 1234) -> AudioCtx:
    return AudioCtx(SR, duration_s, seed, "focus", cast(Any, None))


def render_track(t: Track, seconds: float, block_s: float, seed: int = 1234) -> np.ndarray:
    t.setup(ac(seconds, seed))
    total, block = round(seconds * SR), round(block_s * SR)
    return np.concatenate([t.render(min(block, total - i)) for i in range(0, total, block)])


def reference_bed() -> Bed:
    return Bed(
        "air",
        SynthNoise("pink"),
        filters=[HighPass(30.0), LowPass(900.0)],
        gain_db=-6.0,
        lfo=SlowLFO((1.0, 3.0), 1.5),
        width=0.8,
        pan=0.1,
    )


def test_block_size_invariance_60s() -> None:
    ref = render_track(reference_bed(), 60.0, 10.0)
    assert ref.dtype == np.float32 and ref.shape == (60 * SR, 2)
    for block_s in (7.0, 1.3):
        assert np.array_equal(ref, render_track(reference_bed(), 60.0, block_s))


def test_describe() -> None:
    d = reference_bed().describe()
    assert d["kind"] == "Bed" and d["name"] == "air"
    assert d["gain_db"] == -6.0 and d["source"] == "SynthNoise"
    assert d["filters"] == ["HighPass", "LowPass"] and d["lfo"] == "SlowLFO"
    assert d["width"] == 0.8 and d["pan"] == 0.1
    assert Mix(-17.0, [reference_bed()]).describe()[0]["kind"] == "Bed"


def test_from_track_base_setup_order_is_reproducible() -> None:
    a = render_track(reference_bed(), 3.0, 1.0, seed=7)
    b = render_track(reference_bed(), 3.0, 1.0, seed=7)
    c = render_track(reference_bed(), 3.0, 1.0, seed=8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def corr(x: np.ndarray) -> float:
    return float(np.corrcoef(x[:, 0].astype(np.float64), x[:, 1].astype(np.float64))[0, 1])


def test_width_zero_is_dual_mono_and_width_one_decorrelates() -> None:
    mono = render_track(Bed("b", SynthNoise("white"), width=0.0), 2.0, 2.0)
    assert np.array_equal(mono[:, 0], mono[:, 1])
    wide = render_track(Bed("b", SynthNoise("white"), width=1.0), 2.0, 2.0)
    assert abs(corr(wide)) < 0.05
    mid = render_track(Bed("b", SynthNoise("white"), width=0.8), 2.0, 2.0)
    assert 0.2 < corr(mid) < 0.42  # cos(2·0.8·π/4) ≈ 0.31


def test_mono_sum_is_never_comb_filtered() -> None:
    """L+R must equal a scaled copy of the source (no delayed component)."""
    src = SynthNoise("white")
    src.setup(ac(), "b.source")
    m = src.render(SR).astype(np.float64)
    bed = Bed("b", SynthNoise("white"), width=0.9)
    y = render_track(bed, 1.0, 1.0).astype(np.float64)
    s = y[:, 0] + y[:, 1]
    theta = 0.9 * np.pi / 4
    expected = 2 * np.cos(theta) * np.cos(np.pi / 4) * m
    assert np.abs(s - expected).max() < 1e-5


def test_pan_moves_energy() -> None:
    left = render_track(Bed("b", SynthNoise("white"), width=0.5, pan=-1.0), 1.0, 1.0)
    assert np.abs(left[:, 1]).max() < 1e-6 and np.abs(left[:, 0]).max() > 0.1
    right = render_track(Bed("b", SynthNoise("white"), width=0.5, pan=1.0), 1.0, 1.0)
    assert np.abs(right[:, 0]).max() < 1e-6


def test_gain_db_scales_output() -> None:
    a = render_track(Bed("b", SynthNoise("white"), width=0.5), 1.0, 1.0)
    b = render_track(Bed("b", SynthNoise("white"), width=0.5, gain_db=-12.0), 1.0, 1.0)
    ratio = np.sqrt(np.mean(b**2)) / np.sqrt(np.mean(a**2))
    assert abs(20 * np.log10(ratio) + 12.0) < 0.05


def test_lfo_modulates_level() -> None:
    bed = Bed("b", SynthNoise("white"), lfo=SlowLFO((1.0, 1.0), 6.0), width=0.0)
    y = render_track(bed, 2.0, 2.0)[:, 0].astype(np.float64)
    env = np.sqrt(np.mean(y.reshape(-1, SR // 20) ** 2, axis=1))  # 50 ms RMS
    spread_db = 20 * np.log10(env.max() / env.min())
    assert 10.0 < spread_db < 13.5, spread_db  # ±6 dB → ~12 dB swing
    flat = render_track(Bed("b", SynthNoise("white"), width=0.0), 2.0, 2.0)[:, 0]
    env2 = np.sqrt(np.mean(flat.astype(np.float64).reshape(-1, SR // 20) ** 2, axis=1))
    assert 20 * np.log10(env2.max() / env2.min()) < 2.0


def test_filters_are_applied_in_order() -> None:
    lp = render_track(Bed("b", SynthNoise("white"), filters=[LowPass(300.0)], width=0.0), 2.0, 2.0)
    raw = render_track(Bed("b", SynthNoise("white"), width=0.0), 2.0, 2.0)
    from scipy import signal

    f, p_lp = signal.welch(lp[:, 0].astype(np.float64), SR, nperseg=4096)
    _, p_raw = signal.welch(raw[:, 0].astype(np.float64), SR, nperseg=4096)
    hi = f > 4000
    assert 10 * np.log10(p_lp[hi].sum() / p_raw[hi].sum()) < -40


def test_widener_carries_delay_state() -> None:
    m = np.random.default_rng(0).standard_normal(SR).astype(np.float32)
    w1 = Widener(0.8)
    whole = w1.process(m)
    w2 = Widener(0.8)
    split = np.concatenate([w2.process(m[:1000]), w2.process(m[1000:])])
    assert np.array_equal(whole, split)


def test_drone_bed_is_stereo_and_stable() -> None:
    y = render_track(Bed("d", SynthDrone(55.0), gain_db=-10.0, width=0.5), 2.0, 0.5)
    assert y.shape == (2 * SR, 2) and np.isfinite(y).all()
    assert 0.0 < np.abs(y).max() < 0.2


def test_mix_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError):
        Mix(-17.0, [Bed("a", SynthNoise("white")), Bed("a", SynthNoise("pink"))])
