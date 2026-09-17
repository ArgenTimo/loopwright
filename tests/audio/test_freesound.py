"""Freesound client against the fake transport + recorded-shape fixtures (no network)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from tests.fakes.fake_freesound import FakeFreesoundHttp, synth_wav

from loopwright.audio.assets import AssetLibrary
from loopwright.audio.freesound import (
    CC0_FILTER,
    SEARCH_URL,
    FreesoundClient,
    FsResult,
    convert_to_flac,
    fetch_into_library,
    is_cc0,
    normalize_flac,
)
from loopwright.errors import ContractError, CredentialInvalid, RateLimited, UpstreamError

PREVIEWS = "https://cdn.example.invalid/previews/"


class _Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _client(
    http: FakeFreesoundHttp, tmp_path: Path, key: str | None = "k", clock: _Clock | None = None
) -> tuple[FreesoundClient, list[float]]:
    sleeps: list[float] = []
    c = FreesoundClient(
        key, http=http, cache_dir=tmp_path / "cache", sleep=sleeps.append, clock=clock or _Clock()
    )
    return c, sleeps


def _soundfile_convert(src: Path, dst: Path) -> None:
    """Stand-in for ffmpeg: WAV → mono 48 kHz FLAC via soundfile + resample_poly."""
    from scipy.signal import resample_poly

    data, sr = sf.read(src, dtype="float64", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 48000:
        from math import gcd

        g = gcd(48000, sr)
        mono = resample_poly(mono, 48000 // g, sr // g)
    sf.write(dst, mono, 48000, format="FLAC", subtype="PCM_24")


# --------------------------------------------------------------------------------- search
def test_search_filters_cc0_and_rechecks_each_result(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.ok_json("search_ok.json"))
    c, _ = _client(http, tmp_path)
    res = c.search("relay click", tags=["click", "Relay"], limit=10)
    assert [r.id for r in res] == [900001, 900003]  # 900002 is CC-BY → dropped
    assert all(r.is_cc0 for r in res)
    url, params, headers = http.calls[0]
    assert url == SEARCH_URL
    assert params is not None and params["filter"] == f"{CC0_FILTER} tag:click tag:relay"
    assert params["page_size"] == "10" and params["query"] == "relay click"
    assert set(params["fields"].split(",")) >= {"id", "license", "previews", "duration"}
    assert headers == {"Authorization": "Token k"}
    assert res[0].preview_url().endswith("900001_hq.ogg")
    assert res[1].preview_url().endswith("900003_hq.mp3")  # no ogg → mp3 fallback
    assert res[0].tags == ("click", "relay", "mechanical", "switch", "field-recording")


def test_search_limit_truncates(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.ok_json("search_ok.json"))
    c, _ = _client(http, tmp_path)
    assert [r.id for r in c.search("x", limit=1)] == [900001]


def test_search_empty_is_empty_not_error(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.ok_json("search_empty.json"))
    c, _ = _client(http, tmp_path)
    assert c.search("nothing") == []


def test_missing_api_key_is_credential_invalid(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    c, _ = _client(http, tmp_path, key=None)
    with pytest.raises(CredentialInvalid):
        c.search("x")
    assert http.calls == []  # never asked


@pytest.mark.parametrize("code", [401, 403])
def test_auth_rejection_never_retried(tmp_path: Path, code: int) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.status(code), http.ok_json("search_ok.json"))
    c, sleeps = _client(http, tmp_path)
    with pytest.raises(CredentialInvalid):
        c.search("x")
    assert len(http.calls) == 1 and sleeps == []


def test_rate_limited_carries_retry_after(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.status(429, retry_after=17))
    c, sleeps = _client(http, tmp_path)
    with pytest.raises(RateLimited) as ei:
        c.search("x")
    assert ei.value.retry_after == 17.0 and ei.value.retry_after_s == 17.0
    assert len(http.calls) == 1 and sleeps == []


def test_5xx_retried_three_times_then_upstream_error(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.status(500), http.status(502), http.status(503))
    c, sleeps = _client(http, tmp_path)
    with pytest.raises(UpstreamError):
        c.search("x")
    assert len(http.calls) == 3
    assert sleeps == [0.5, 1.0]  # backoff between attempts, none after the last


def test_5xx_then_success_recovers(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.status(500), http.ok_json("search_ok.json"))
    c, sleeps = _client(http, tmp_path)
    assert len(c.search("x")) == 2
    assert len(http.calls) == 2 and sleeps == [0.5]


def test_transport_errors_count_against_the_retry_budget(tmp_path: Path) -> None:
    class Flaky:
        n = 0

        def get(self, url, params, headers):
            self.n += 1
            raise UpstreamError("boom")

    c = FreesoundClient("k", http=Flaky(), sleep=lambda s: None)
    with pytest.raises(UpstreamError):
        c.search("x")
    assert c.http.n == 3  # type: ignore[attr-defined]


def test_malformed_response_is_contract_error(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.ok_json("search_malformed.json"))
    c, _ = _client(http, tmp_path)
    with pytest.raises(ContractError):
        c.search("x")
    http2 = FakeFreesoundHttp()
    http2.queue(SEARCH_URL, (200, {}, b"<html>not json</html>"))
    c2, _ = _client(http2, tmp_path / "b")
    with pytest.raises(ContractError):
        c2.search("x")
    http3 = FakeFreesoundHttp()
    http3.queue(SEARCH_URL, http3.ok_json_obj({"results": [{"id": 1, "name": "no license"}]}))
    c3, _ = _client(http3, tmp_path / "c")
    with pytest.raises(ContractError):
        c3.search("x")


def test_search_cache_for_24h(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.ok_json("search_ok.json"), http.ok_json("search_empty.json"))
    clock = _Clock()
    c, _ = _client(http, tmp_path, clock=clock)
    assert len(c.search("relay", ["click"])) == 2
    assert len(c.search("relay", ["click"])) == 2  # served from cache
    assert len(http.calls) == 1
    assert len(c.search("relay", ["click"], limit=5)) == 0  # different params → new request
    assert len(http.calls) == 2
    clock.t += 24 * 3600 + 1
    http.queue(SEARCH_URL, http.ok_json("search_empty.json"))
    assert c.search("relay", ["click"]) == []  # expired → refetched
    assert len(http.calls) == 3
    assert list((tmp_path / "cache").glob("search_*.json"))
    for f in (tmp_path / "cache").glob("search_*.json"):
        assert "k" not in json.loads(f.read_text()).get("headers", {})  # no credentials cached


def test_is_cc0_variants() -> None:
    assert is_cc0("http://creativecommons.org/publicdomain/zero/1.0/")
    assert is_cc0("https://creativecommons.org/publicdomain/zero/1.0/")
    assert is_cc0("Creative Commons 0")
    assert not is_cc0("http://creativecommons.org/licenses/by/4.0/")
    assert not is_cc0("Attribution")


# ------------------------------------------------------------------------------- download
def test_download_preview_writes_file_without_leaking_token(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(PREVIEWS, http.preview(0.5))
    c, _ = _client(http, tmp_path)
    res = FsResult(1, "x", (), "cc0", 0.5, {"preview-hq-ogg": PREVIEWS + "1.ogg"})
    out = c.download_preview(res, tmp_path / "dl" / "1.ogg")
    assert out.is_file() and out.stat().st_size > 44
    assert http.calls[-1][2] is None  # no Authorization header to the CDN
    assert not list((tmp_path / "dl").glob("*.part"))


def test_download_empty_body_is_contract_error(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(PREVIEWS, (200, {}, b""))
    c, _ = _client(http, tmp_path)
    res = FsResult(1, "x", (), "cc0", 0.5, {"preview-lq-mp3": PREVIEWS + "1.mp3"})
    with pytest.raises(ContractError):
        c.download_preview(res, tmp_path / "1.mp3")
    with pytest.raises(ContractError):
        FsResult(2, "y", (), "cc0", 0.5, {}).preview_url()


# --------------------------------------------------------------------------------- fetch
def test_fetch_into_library_appends_pending_rows(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.ok_json("search_ok.json"))
    http.queue(PREVIEWS + "900001", http.preview(1.0, seed=1))
    http.queue(PREVIEWS + "900003", http.preview(2.0, seed=3))
    lib = AssetLibrary(tmp_path / "audio")
    c, _ = _client(http, tmp_path)
    added = fetch_into_library(
        lib, "relay click", ["relay", "extra"], 10, client=c, convert=_soundfile_convert
    )
    assert [a.id for a in added] == ["fs:900001", "fs:900003"]
    a = added[0]
    assert a.status == "pending" and a.license == "CC0" and a.source == "freesound"
    assert a.freesound_id == 900001 and a.author == "fixture_author_one"
    assert a.source_url.endswith("/sounds/900001/")
    assert "extra" in a.tags and "relay" in a.tags and "mechanical" in a.tags
    assert a.sr == 48000 and a.channels == 1
    assert a.duration_s == pytest.approx(1.0, abs=0.01)
    assert a.loudness_lufs == pytest.approx(-23.0, abs=0.5)
    assert a.added_at.endswith("+00:00")
    f = lib.root / a.file
    assert f.is_file() and sf.info(str(f)).samplerate == 48000
    x = lib.load(a.id, 48000)
    assert x.shape[0] == pytest.approx(48000, abs=2)
    assert not list(lib.root.glob("*.part*")) and not list(lib.root.glob("lw-fs-*"))
    fresh = AssetLibrary(lib.root)
    assert fresh.query(["relay"], include_pending=False).ids == ["proc:click_relay"]
    assert set(fresh.query(["relay"]).ids) >= {"fs:900001", "proc:click_relay"}


def test_fetch_skips_assets_already_in_library(tmp_path: Path) -> None:
    http = FakeFreesoundHttp()
    http.queue(SEARCH_URL, http.ok_json("search_ok.json"))
    http.queue(PREVIEWS, http.preview(1.0))
    lib = AssetLibrary(tmp_path / "audio")
    c, _ = _client(http, tmp_path)
    first = fetch_into_library(lib, "relay", [], 10, client=c, convert=_soundfile_convert)
    again = fetch_into_library(lib, "relay", [], 10, client=c, convert=_soundfile_convert)
    assert len(first) == 2 and again == []
    assert len(lib.manifest_path.read_text().splitlines()) == 2


def test_normalize_flac_hits_target_and_respects_peak(tmp_path: Path) -> None:
    p = tmp_path / "x.flac"
    x = np.random.default_rng(0).standard_normal(48000) * 0.01
    sf.write(p, x, 48000, format="FLAC", subtype="PCM_24")
    lufs = normalize_flac(p, -23.0)
    assert lufs == pytest.approx(-23.0, abs=0.3)
    loud = tmp_path / "loud.flac"
    y = np.zeros(48000)
    y[::4800] = 1.0  # sparse full-scale spikes: raising to −23 LUFS would clip
    sf.write(loud, y, 48000, format="FLAC", subtype="PCM_24")
    normalize_flac(loud, -23.0)
    data, _ = sf.read(loud)
    assert float(np.max(np.abs(data))) <= 0.985
    short = tmp_path / "short.flac"
    sf.write(short, x[:4000], 48000, format="FLAC")
    with pytest.raises(ContractError):
        normalize_flac(short)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_convert_to_flac_with_real_ffmpeg(tmp_path: Path) -> None:
    src = tmp_path / "in.wav"
    src.write_bytes(synth_wav(0.7, sr=22050))
    dst = tmp_path / "out.flac"
    convert_to_flac(src, dst)
    info = sf.info(str(dst))
    assert info.samplerate == 48000 and info.channels == 1
    assert info.frames == pytest.approx(0.7 * 48000, abs=50)
    assert not list(tmp_path.glob("*.part*"))
    with pytest.raises(UpstreamError):
        convert_to_flac(tmp_path / "missing.wav", tmp_path / "nope.flac")


@pytest.mark.external
@pytest.mark.skipif(
    os.environ.get("LW_EXTERNAL") != "1" or not os.environ.get("FREESOUND_API_KEY"),
    reason="needs LW_EXTERNAL=1 and FREESOUND_API_KEY",
)
def test_real_freesound_search_is_cc0_only(tmp_path: Path) -> None:
    c = FreesoundClient.from_env(cache_dir=tmp_path)
    res = c.search("rain", ["rain"], limit=3)
    assert res and all(r.is_cc0 for r in res)
