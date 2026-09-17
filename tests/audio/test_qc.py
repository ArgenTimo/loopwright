"""Audio QC metrics A1–A10 (ARCHITECTURE §8.5) on synthetic signals with known properties.

Every row of the §8.5 table has a failing and a passing signal; the streaming analyzer is
proven block-split invariant and its integrated loudness is checked against pyloudnorm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import signal

from loopwright.audio import qc
from loopwright.schema.reports import CheckItem, CheckReport

SR = 48000
LOW_SR = 12000  # long signals (repetition / density) at a lower rate keep the fast tier fast


# ------------------------------------------------------------------------------- signals
def noise(seconds: float, sr: int = SR, seed: int = 1, corr: float = 0.9) -> np.ndarray:
    """Stereo brown-ish noise (low-passed white) with L/R correlation ~``corr``."""
    rng = np.random.default_rng(seed)
    n = round(seconds * sr)
    common = rng.standard_normal(n)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    w = np.sqrt(1.0 - corr**2)
    x = np.stack([corr * common + w * a, corr * common + w * b], axis=1)
    sos = signal.butter(2, 800.0 / (sr / 2), output="sos")
    x = signal.sosfilt(sos, x, axis=0)
    x -= x.mean(axis=0)  # DC-free like mastered audio (the master chain low-cuts at 25 Hz)
    return (x / np.abs(x).max() * 0.25).astype(np.float32)


def at_lufs(x: np.ndarray, target: float, sr: int = SR) -> np.ndarray:
    """Scale with pyloudnorm (independent reference) to ``target`` LUFS."""
    m = pyln.Meter(sr).integrated_loudness(x.astype(np.float64))
    return pyln.normalize.loudness(x.astype(np.float64), m, target).astype(np.float32)


def items_for(x: np.ndarray, sr: int = SR, purpose: str = "sleep", **kw) -> dict[str, CheckItem]:
    kw.setdefault("declared_events", [])
    kw.setdefault("used_assets", [])
    kw.setdefault("target_lufs", -21.0)
    return {c.id: c for c in qc.audio_qc_metrics(x, sr, purpose=purpose, **kw)}


def stats_dict(s: qc.QcStats) -> dict[str, object]:
    return {
        k: getattr(s, k)
        for k in (
            "samples",
            "integrated_lufs",
            "true_peak_dbtp",
            "dc_offset",
            "stereo_corr",
            "longest_silence_s",
            "silent_windows",
            "hf_share_mean",
            "hf_share_max",
            "hf_windows",
            "max_rise_lu",
            "max_rise_at_s",
            "st_windows",
            "autocorr_peak",
            "autocorr_lag_s",
            "onsets",
        )
    }


# ------------------------------------------------------------------------------- contract
def test_ids_and_names_cover_the_table() -> None:
    assert [f"A{i}" for i in range(1, 11)] == qc.QC_IDS
    x = at_lufs(noise(12), -21.0)
    items = qc.audio_qc_metrics(
        x, SR, declared_events=[], used_assets=[], purpose="sleep", target_lufs=-21.0
    )
    assert [c.id for c in items] == qc.QC_IDS
    assert all(c.name == qc.CHECK_NAMES[c.id] for c in items)
    # every item is JSON-serializable through the report model
    rep = CheckReport.build("audio", items)
    assert '"A1"' in rep.model_dump_json()
    for c in items:
        assert c.threshold is not None or c.value == qc.DID_NOT_RUN, c


def test_unknown_purpose_rejected() -> None:
    with pytest.raises(ValueError, match="purpose"):
        items_for(noise(5), purpose="party")


# ------------------------------------------------------------------------------- A1 / A2
def test_a1_loudness_passes_at_target_and_matches_pyloudnorm() -> None:
    x = at_lufs(noise(20), -21.0)
    s = qc.analyze(x, SR)
    ref = pyln.Meter(SR).integrated_loudness(x.astype(np.float64))
    assert abs(s.integrated_lufs - ref) < 0.05, (s.integrated_lufs, ref)
    it = items_for(x)
    assert it["A1"].passed and not it["A1"].warning
    assert abs(float(it["A1"].value) + 21.0) <= 1.0


@pytest.mark.parametrize("delta", [-2.5, 2.5])
def test_a1_loudness_fails_off_target(delta: float) -> None:
    x = at_lufs(noise(12), -21.0 + delta)
    it = items_for(x)
    assert not it["A1"].passed
    assert it["A1"].fix_hint and "LU" in it["A1"].fix_hint
    assert abs(float(it["A1"].details["delta_lu"]) - delta) < 0.3


def test_a1_digital_silence_reports_floor_not_inf() -> None:
    it = items_for(np.zeros((5 * SR, 2), np.float32))
    assert it["A1"].value == qc.LOUDNESS_FLOOR and not it["A1"].passed


def test_a2_true_peak_catches_intersample_peak() -> None:
    # sine at fs/4 sampled at 45°: sample peak = A·cos(45°) = -3 dB below the true peak
    n = 5 * SR
    t = np.arange(n)
    a = 0.95
    mono = a * np.cos(np.pi / 2 * t + np.pi / 4)
    fade = np.ones(n)  # 100 ms raised-cosine edges: an abrupt onset would add Gibbs overshoot
    f = SR // 10
    fade[:f] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, f))
    fade[-f:] = fade[:f][::-1]
    mono *= fade
    x = np.stack([mono, mono], axis=1).astype(np.float32)
    sample_peak_db = 20 * np.log10(np.abs(x).max())
    assert sample_peak_db < -2.5  # the samples alone look safe …
    it = items_for(x)
    assert not it["A2"].passed  # … but the true peak is above -1 dBTP
    assert abs(float(it["A2"].value) - 20 * np.log10(a)) < 0.1


def test_a2_true_peak_passes_for_quiet_noise() -> None:
    it = items_for(noise(5) * 0.3)
    assert it["A2"].passed and float(it["A2"].value) < -1.0


# ------------------------------------------------------------------------------- A3
def test_a3_silence_gap_fails_and_reports_length() -> None:
    x = at_lufs(noise(20), -21.0)
    x[5 * SR : 9 * SR] = 0.0  # 4 s hole
    it = items_for(x)
    assert not it["A3"].passed
    assert abs(float(it["A3"].value) - 4.0) < 0.15
    assert it["A3"].details["silent_windows"] > 0


def test_a3_short_gap_passes() -> None:
    x = at_lufs(noise(20), -21.0)
    x[5 * SR : 7 * SR] = 0.0  # 2 s < 3 s window
    it = items_for(x)
    assert it["A3"].passed and float(it["A3"].value) == 0.0


def test_a3_did_not_run_for_tiny_sample() -> None:
    it = items_for(noise(2))
    assert it["A3"].value == qc.DID_NOT_RUN and it["A3"].passed and it["A3"].warning


@settings(max_examples=25, deadline=None)
@given(
    gap_tenths=st.integers(min_value=5, max_value=60),
    start_tenths=st.integers(min_value=0, max_value=80),
)
def test_a3_gap_property(gap_tenths: int, start_tenths: int) -> None:
    """A gap of L seconds (bucket aligned) fails iff L ≥ 3 s, wherever it sits."""
    sr = 8000
    x = noise(15, sr=sr, seed=3)
    s0 = start_tenths * sr // 10
    x[s0 : s0 + gap_tenths * sr // 10] = 0.0
    s = qc.analyze(x, sr)
    assert s.longest_silence_s is not None
    assert (s.longest_silence_s >= 3.0) == (gap_tenths >= 30), (gap_tenths, s.longest_silence_s)


# ------------------------------------------------------------------------------- A4
def test_a4_harshness_fails_for_bright_noise_in_sleep() -> None:
    rng = np.random.default_rng(7)
    white = rng.standard_normal((12 * SR, 2))
    sos = signal.butter(4, 10000.0 / (SR / 2), btype="high", output="sos")
    bright = signal.sosfilt(sos, white, axis=0)
    bright = (bright / np.abs(bright).max() * 0.3).astype(np.float32)
    it_sleep = items_for(bright, purpose="sleep")
    assert not it_sleep["A4"].passed
    assert float(it_sleep["A4"].value) > 0.5 and it_sleep["A4"].threshold == 0.06
    it_focus = items_for(bright, purpose="focus")
    assert it_focus["A4"].threshold == 0.10 and not it_focus["A4"].passed


def test_a4_harshness_passes_for_dark_noise() -> None:
    it = items_for(noise(12))
    assert it["A4"].passed and float(it["A4"].value) < 0.01
    assert it["A4"].details["windows"] == 1  # 12 s → one 2 s window at 0 s


def test_a4_windows_every_30s() -> None:
    s = qc.analyze(noise(75, sr=LOW_SR), LOW_SR)
    assert s.hf_windows == 3  # 0, 30, 60 s (62 s ≤ 75 s)


# ------------------------------------------------------------------------------- A5
def test_a5_loud_burst_fails_sleep_and_focus_thresholds_differ() -> None:
    x = at_lufs(noise(20), -21.0)
    x[10 * SR : 14 * SR] *= 10.0 ** (12.0 / 20.0)  # +12 dB for 4 s
    it = items_for(x, purpose="sleep")
    assert not it["A5"].passed and it["A5"].threshold == 4.0
    assert float(it["A5"].value) > 8.0
    assert 9.0 <= float(it["A5"].details["at_s"]) <= 13.0
    it_relax = items_for(x, purpose="relax")
    assert it_relax["A5"].threshold == 6.0 and not it_relax["A5"].passed


def test_a5_gentle_swell_passes() -> None:
    x = at_lufs(noise(20), -21.0)
    t = np.linspace(0, 1, x.shape[0], dtype=np.float32)[:, None]
    x = x * (1.0 + 0.3 * np.sin(2 * np.pi * t))  # -3.1 … +2.3 dB over 20 s, ≤ 0.8 dB/s
    it = items_for(x, purpose="sleep")
    assert it["A5"].passed and float(it["A5"].value) < 2.0


def test_a5_rise_from_silence_is_not_a_jump() -> None:
    x = at_lufs(noise(10), -21.0)
    x[: 4 * SR] = 0.0
    s = qc.analyze(x, SR)
    # ungated the rise would be ~79 LU (from the -100 floor); only the partial-window ramp remains
    assert s.max_rise_lu is not None and s.max_rise_lu < 10.0


# ------------------------------------------------------------------------------- A6
def test_a6_repeated_segment_fails_with_its_period() -> None:
    sr = LOW_SR
    seg = noise(30, sr=sr, seed=5)
    env = 0.4 + 0.6 * np.abs(np.sin(np.linspace(0, 7 * np.pi, seg.shape[0])))[:, None]
    seg = (seg * env).astype(np.float32)
    x = np.concatenate([seg] * 4, axis=0)  # 120 s, exact 30 s period
    it = items_for(x, sr=sr)
    assert not it["A6"].passed
    assert float(it["A6"].value) > 0.9
    assert abs(float(it["A6"].details["lag_s"]) - 30.0) < 0.5


def test_a6_random_envelope_passes() -> None:
    sr = LOW_SR
    rng = np.random.default_rng(11)
    x = noise(120, sr=sr, seed=6)
    env = rng.uniform(0.5, 1.0, size=1200)  # a new random gain every 100 ms
    x = (x * np.repeat(env, sr // 10)[:, None]).astype(np.float32)
    it = items_for(x, sr=sr)
    assert it["A6"].passed and float(it["A6"].value) < 0.3


def test_a6_did_not_run_below_twenty_seconds() -> None:
    it = items_for(noise(15))
    assert it["A6"].value == qc.DID_NOT_RUN


# ------------------------------------------------------------------------------- A7 / A8
def test_a7_inverted_channels_fail_and_correlated_pass() -> None:
    x = noise(5, corr=0.9)
    it = items_for(x)
    assert it["A7"].passed and float(it["A7"].value) > 0.5
    inv = x.copy()
    inv[:, 1] *= -1.0
    it = items_for(inv)
    assert not it["A7"].passed and float(it["A7"].value) < -0.5


def test_a7_uncorrelated_channels_fail() -> None:
    it = items_for(noise(5, corr=0.0))
    assert not it["A7"].passed


def test_a8_dc_offset_fails() -> None:
    x = noise(5)
    x[:, 0] += 0.01
    it = items_for(x)
    assert not it["A8"].passed and float(it["A8"].value) > 5e-3
    assert items_for(noise(5))["A8"].passed


# ------------------------------------------------------------------------------- A9
def clicks(seconds: float, per_min: float, sr: int = LOW_SR, seed: int = 9) -> np.ndarray:
    x = noise(seconds, sr=sr, seed=seed) * 0.03
    rng = np.random.default_rng(seed)
    n_ev = round(seconds / 60.0 * per_min)
    starts = np.sort(rng.choice(np.arange(sr, x.shape[0] - sr, sr // 2), n_ev, replace=False))
    burst = rng.standard_normal(round(0.02 * sr)) * 0.5
    for s in starts:
        x[s : s + burst.shape[0]] += burst[:, None].astype(np.float32)
    return x


def test_a9_density_matches_declared_and_warns_when_off() -> None:
    x = clicks(150, per_min=6.0)
    ok = items_for(x, sr=LOW_SR, declared_events=[{"name": "e", "rate_per_min": 6.0}])["A9"]
    assert ok.passed and not ok.warning
    assert abs(float(ok.value) - 6.0) < 1.5
    off = items_for(x, sr=LOW_SR, declared_events=[{"name": "e", "rate_per_min": 30.0}])["A9"]
    assert off.passed and off.warning  # advisory only
    assert off.fix_hint and "onsets/min" in off.fix_hint


def test_a9_did_not_run_without_declared_or_short() -> None:
    x = clicks(150, per_min=6.0)
    assert items_for(x, sr=LOW_SR, declared_events=[{"name": "bed"}])["A9"].value == qc.DID_NOT_RUN
    short = clicks(60, per_min=6.0)
    it = items_for(short, sr=LOW_SR, declared_events=[{"rate_per_min": 6.0}])["A9"]
    assert it.value == qc.DID_NOT_RUN and it.warning and it.passed


def test_declared_rate_sums_only_numbers() -> None:
    d = [{"rate_per_min": 0.6}, {"rate_per_min": 1}, {"rate_per_min": "x"}, {"rate_per_min": True}]
    assert qc.declared_rate_per_min(d) == 1.6


# ------------------------------------------------------------------------------- A10
class _Asset:
    def __init__(self, id: str, license: str = "CC0", status: str = "approved") -> None:
        self.id, self.license, self.status = id, license, status


def test_a10_license_rules() -> None:
    x = noise(3)
    good = [_Asset("a"), {"id": "b", "license": "CC0", "status": "approved"}]
    assert items_for(x, used_assets=good)["A10"].passed
    bad = items_for(x, used_assets=[_Asset("a"), _Asset("c", license="CC BY 4.0")])["A10"]
    assert not bad.passed and bad.details["non_cc0"][0]["id"] == "c"
    pend = items_for(x, used_assets=[_Asset("p", status="pending")])["A10"]
    assert pend.passed and pend.warning and pend.details["pending"] == ["p"]
    pend_final = items_for(x, used_assets=[_Asset("p", status="pending")], final=True)["A10"]
    assert not pend_final.passed
    assert items_for(x, used_assets=[])["A10"].value == qc.DID_NOT_RUN


# ------------------------------------------------------------------------------- streaming
@pytest.mark.parametrize("blocks", [(10.0, 7.0), (10.0, 1.3), (7.0, 0.37)])
def test_block_split_invariance(blocks: tuple[float, float]) -> None:
    x = at_lufs(noise(20), -21.0)
    x[3 * SR : 4 * SR] *= 3.0  # give A5/A9 something to find
    x[15 * SR : 16 * SR] *= 0.2
    out = []
    for b in blocks:
        an = qc.QcAnalyzer(SR)
        n = round(b * SR)
        for s in range(0, x.shape[0], n):
            an.feed(x[s : s + n])
        out.append(stats_dict(an.finish()))
    a, b = out
    for k, va in a.items():
        vb = b[k]
        if isinstance(va, float):
            assert abs(va - vb) < 1e-9, (k, va, vb)
        else:
            assert va == vb, (k, va, vb)


def test_file_and_array_agree_and_mono_is_duplicated(tmp_path: Path) -> None:
    x = at_lufs(noise(12), -21.0)
    path = tmp_path / "a.flac"
    sf.write(path, x, SR, subtype="PCM_24")
    from_file = qc.analyze(path, SR)
    from_arr = qc.analyze(x, SR)
    assert abs(from_file.integrated_lufs - from_arr.integrated_lufs) < 0.01
    assert abs(from_file.true_peak_dbtp - from_arr.true_peak_dbtp) < 0.01
    assert abs(from_file.stereo_corr - from_arr.stereo_corr) < 1e-3
    mono = tmp_path / "m.wav"
    sf.write(mono, x[:, 0], 22050)  # file sr wins over the sr argument
    s = qc.analyze(mono, SR)
    assert s.sr == 22050 and s.channels == 2 and s.stereo_corr == pytest.approx(1.0)


def test_sample_seconds_truncates() -> None:
    x = at_lufs(noise(12), -21.0)
    x[8 * SR :] = 0.0
    full = qc.analyze(x, SR)
    head = qc.analyze(x, SR, sample_seconds=6.0)
    assert head.samples == 6 * SR
    assert full.longest_silence_s and full.longest_silence_s >= 3.0
    assert head.longest_silence_s == 0.0


def test_analyze_speed_is_far_above_realtime() -> None:
    """A 10-minute sample must be analysable in seconds (QC runs on every job)."""
    import time

    x = noise(30)
    t0 = time.perf_counter()
    qc.analyze(x, SR)
    dt = time.perf_counter() - t0
    assert 30.0 / dt > 40.0, f"analysis only {30.0 / dt:.0f}× realtime"
