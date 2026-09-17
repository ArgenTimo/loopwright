"""Built-in procedural assets: deterministic, normalised, well-formed."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from loopwright.audio import procedural as P

IDS = list(P.PROCEDURAL_IDS)


def _rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2))))


def test_registry_is_complete_and_has_no_recognisable_voices() -> None:
    assert set(IDS) == {
        "proc:click_soft",
        "proc:click_relay",
        "proc:drip",
        "proc:bubble",
        "proc:creak",
        "proc:hum_60hz",
        "proc:wind_gust",
        "proc:water_lap",
        "proc:rain_wash",
        "proc:crackle",
    }
    banned = {"owl", "voice", "speech", "bird", "dog", "animal"}
    for spec in P.PROCEDURAL:
        assert spec.tags, spec.name
        assert not (set(spec.tags) & banned), spec.name
        assert spec.asset_id == f"proc:{spec.name}"


@pytest.mark.parametrize("asset_id", IDS)
def test_render_well_formed(asset_id: str) -> None:
    spec = P.PROCEDURAL_BY_ID[asset_id]
    x = P.render_procedural(asset_id)
    assert x.dtype == np.float32 and x.ndim == 1
    assert x.shape[0] == pytest.approx(spec.duration_s * P.PROC_SR, abs=2)
    assert np.all(np.isfinite(x))
    assert float(np.max(np.abs(x))) <= P.PEAK_CEILING + 1e-6
    assert abs(float(np.mean(x))) < 1e-4  # no DC
    # RMS proxy for −23 LUFS; a peak-limited one-shot may land lower but never higher
    assert _rms_db(x) <= P.TARGET_RMS_DBFS + 0.05
    assert _rms_db(x) >= P.TARGET_RMS_DBFS - 6.0
    assert not x.flags.writeable  # cached buffer is shared: must be read-only


def test_textures_are_long_enough_for_granular_use() -> None:
    for spec in P.PROCEDURAL:
        if spec.kind == "texture":
            assert 10.0 <= spec.duration_s <= 30.0, spec.name
        else:
            assert spec.duration_s <= 2.0, spec.name


@pytest.mark.parametrize("asset_id", ["proc:click_relay", "proc:rain_wash"])
def test_deterministic_across_fresh_renders(asset_id: str) -> None:
    P.clear_cache()
    a = hashlib.blake2b(P.render_procedural(asset_id).tobytes()).hexdigest()
    P.clear_cache()
    b = hashlib.blake2b(P.render_procedural(asset_id).tobytes()).hexdigest()
    assert a == b


def test_cache_returns_same_object() -> None:
    a = P.render_procedural("proc:drip")
    b = P.render_procedural("proc:drip")
    assert a is b


def test_resampled_rate() -> None:
    x = P.render_procedural("proc:drip", 8000)
    assert x.shape[0] == pytest.approx(0.35 * 8000, abs=2)
    assert _rms_db(x) == pytest.approx(P.TARGET_RMS_DBFS, abs=0.5)


def test_unknown_id_raises() -> None:
    with pytest.raises(KeyError):
        P.render_procedural("proc:owl")


def test_assets_differ_from_each_other() -> None:
    hashes = {hashlib.blake2b(P.render_procedural(i).tobytes()).hexdigest() for i in IDS}
    assert len(hashes) == len(IDS)
