"""AssetLibrary / AssetPool / manifest contract (ARCHITECTURE §8.3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from loopwright.audio.assets import (
    AssetInfo,
    AssetLibrary,
    AssetPool,
    AssetPoolEmpty,
    procedural_infos,
)
from loopwright.audio.procedural import PROCEDURAL_IDS


def _info(asset_id: str, tags: list[str], **kw: object) -> AssetInfo:
    base: dict[str, object] = {
        "id": asset_id,
        "file": f"{asset_id.replace(':', '_')}.flac",
        "tags": tuple(tags),
        "duration_s": 1.0,
        "sr": 48000,
        "channels": 1,
        "license": "CC0",
        "source": "freesound",
        "source_url": "https://freesound.org/s/1/",
        "author": "someone",
        "freesound_id": 1,
        "loudness_lufs": -23.0,
        "status": "pending",
    }
    base.update(kw)
    return AssetInfo(**base)  # type: ignore[arg-type]


def _write_tone(path: Path, sr: int, seconds: float = 0.5, channels: int = 2) -> None:
    t = np.arange(int(sr * seconds)) / sr
    x = 0.2 * np.sin(2 * np.pi * 220 * t)
    data = np.stack([x] * channels, axis=1) if channels > 1 else x
    sf.write(path, data.astype(np.float32), sr, format="FLAC")


@pytest.fixture
def lib(tmp_path: Path) -> AssetLibrary:
    return AssetLibrary(tmp_path / "audio")


# ------------------------------------------------------------------------------- built-ins
def test_empty_root_exposes_procedural_assets(lib: AssetLibrary) -> None:
    assert set(lib.ids) == set(PROCEDURAL_IDS)
    for info in lib.infos:
        assert info.is_procedural and info.license == "CC0" and info.status == "approved"
        assert info.author == "loopwright" and info.source == "procedural"
    assert not lib.manifest_path.exists()


def test_default_root_is_assets_audio(lw_root: Path) -> None:
    lib = AssetLibrary()
    assert lib.root == lw_root / "assets" / "audio"


def test_procedural_rows_match_registry() -> None:
    rows = procedural_infos()
    assert [r.id for r in rows] == list(PROCEDURAL_IDS)
    assert all(r.duration_s > 0 and r.sr == 48000 and r.channels == 1 for r in rows)


# ---------------------------------------------------------------------------------- query
def test_query_any_of_ranked_by_overlap_then_id(lib: AssetLibrary) -> None:
    pool = lib.query(["water", "drip"])
    # drip has both tags → first; the rest match "water" only, ordered by id
    assert pool.ids[0] == "proc:drip"
    rest = pool.ids[1:]
    assert rest == sorted(rest)
    assert set(rest) == {"proc:bubble", "proc:rain_wash", "proc:water_lap"}
    assert pool.tags == ("water", "drip")


def test_query_is_case_insensitive_and_dedups_tags(lib: AssetLibrary) -> None:
    assert lib.query(["Click", "click", " CLICK "]).ids == lib.query(["click"]).ids


def test_query_duration_filters_and_k(lib: AssetLibrary) -> None:
    long = lib.query(["water"], min_duration_s=10)
    assert set(long.ids) == {"proc:rain_wash", "proc:water_lap"}
    short = lib.query(["water"], max_duration_s=1.0)
    assert set(short.ids) == {"proc:drip", "proc:bubble"}
    assert len(lib.query(["water"], k=2)) == 2
    assert len(lib.query(["water"], k=0)) == 1  # k clamps to at least one asset


def test_query_empty_raises_with_nearest_tag_suggestions(lib: AssetLibrary) -> None:
    with pytest.raises(AssetPoolEmpty) as ei:
        lib.query(["clicks"])
    err = ei.value
    assert err.tags == ["clicks"]
    assert "click" in err.suggestions
    assert "click" in str(err)


def test_query_requires_a_tag(lib: AssetLibrary) -> None:
    with pytest.raises(ValueError):
        lib.query([])


def test_query_license_and_pending_filters(lib: AssetLibrary, tmp_path: Path) -> None:
    lib.add(_info("fs:1", ["click", "relay"], status="pending"))
    lib.add(_info("fs:2", ["click", "relay"], license="CC-BY", freesound_id=2))
    ids = lib.query(["relay"]).ids
    assert "fs:1" in ids and "fs:2" not in ids  # non-CC0 excluded by default
    assert "fs:1" not in lib.query(["relay"], include_pending=False).ids
    assert "fs:2" in lib.query(["relay"], license=None).ids


# ------------------------------------------------------------------------------- manifest
def test_add_appends_jsonl_and_reloads(lib: AssetLibrary) -> None:
    a = lib.add(_info("fs:10", ["rain", "roof"], freesound_id=10))
    b = lib.add(_info("fs:11", ["rain", "gutter"], freesound_id=11))
    assert a.added_at and b.added_at  # stamped when missing
    lines = lib.manifest_path.read_text().splitlines()
    assert len(lines) == 2
    row = json.loads(lines[0])
    assert row["id"] == "fs:10" and row["tags"] == ["rain", "roof"] and row["status"] == "pending"
    assert set(row) >= {
        "id", "file", "tags", "duration_s", "sr", "channels", "license", "source",
        "source_url", "author", "freesound_id", "loudness_lufs", "added_at", "status",
    }  # fmt: skip
    fresh = AssetLibrary(lib.root)
    assert fresh.get("fs:10") == a and fresh.get("fs:11") == b
    assert fresh.has_freesound_id(11) and not fresh.has_freesound_id(12)


def test_add_rejects_duplicates_and_procedural(lib: AssetLibrary) -> None:
    lib.add(_info("fs:1", ["x"]))
    with pytest.raises(ValueError):
        lib.add(_info("fs:1", ["x"]))
    with pytest.raises(ValueError):
        lib.add(_info("proc:click_soft", ["x"], source="procedural"))


def test_approve_rewrites_manifest(lib: AssetLibrary) -> None:
    lib.add(_info("fs:1", ["x"]))
    lib.add(_info("fs:2", ["y"], freesound_id=2))
    assert lib.approve("fs:1").status == "approved"
    fresh = AssetLibrary(lib.root)
    assert fresh.get("fs:1").status == "approved"  # type: ignore[union-attr]
    assert fresh.get("fs:2").status == "pending"  # type: ignore[union-attr]
    assert len(fresh.manifest_path.read_text().splitlines()) == 2
    assert lib.approve("proc:drip").status == "approved"
    with pytest.raises(KeyError):
        lib.approve("fs:404")


def test_malformed_manifest_row_is_an_error(tmp_path: Path) -> None:
    root = tmp_path / "audio"
    root.mkdir()
    (root / "manifest.jsonl").write_text('{"id": "fs:1"}\n')
    with pytest.raises(ValueError, match=r"manifest\.jsonl:1"):
        AssetLibrary(root)


def test_row_roundtrip() -> None:
    info = _info("fs:5", ["a", "B"], freesound_id=5, added_at="2026-09-17T00:00:00+00:00")
    again = AssetInfo.from_row(json.loads(json.dumps(info.to_row())))
    assert again == AssetInfo(**{**info.__dict__, "tags": ("a", "b")})


# --------------------------------------------------------------------------------- search
def test_search_matches_id_words_and_tags(lib: AssetLibrary) -> None:
    hits = [i.id for i in lib.search("relay click")]
    assert hits[0] == "proc:click_relay"
    assert "proc:click_soft" in hits
    assert next(i.id for i in lib.search("hum")) == "proc:hum_60hz"
    assert lib.search("") == lib.infos
    assert lib.search("zzzz") == []


# ----------------------------------------------------------------------------------- load
def test_load_procedural_and_cache(lib: AssetLibrary) -> None:
    x = lib.load("proc:drip", 48000)
    assert x.dtype == np.float32 and x.ndim == 1
    assert lib.load("proc:drip", 48000) is x
    with pytest.raises(KeyError):
        lib.load("fs:nope", 48000)


def test_load_file_converts_to_mono_and_resamples(lib: AssetLibrary) -> None:
    lib.root.mkdir(parents=True)
    _write_tone(lib.root / "fs_1.flac", sr=44100, seconds=0.5, channels=2)
    lib.add(_info("fs:1", ["tone"], file="fs_1.flac", sr=44100, channels=2, duration_s=0.5))
    x = lib.load("fs:1", 48000)
    assert x.ndim == 1 and x.dtype == np.float32
    assert x.shape[0] == pytest.approx(24000, abs=2)
    assert float(np.sqrt(np.mean(x**2))) == pytest.approx(0.2 / np.sqrt(2), rel=0.05)
    same = lib.load("fs:1", 44100)
    assert same.shape[0] == 22050


# ----------------------------------------------------------------------------------- pool
def test_pool_tracks_used_assets(lib: AssetLibrary) -> None:
    pool = lib.query(["click"])
    assert pool.used_assets() == []
    pool.load("proc:click_soft", 48000)
    pool.load("proc:click_soft", 48000)
    pool.load("proc:click_relay", 48000)
    assert [i.id for i in pool.used_assets()] == ["proc:click_soft", "proc:click_relay"]
    assert pool.describe() == {"tags": ["click"], "assets": pool.ids}
    with pytest.raises(KeyError):
        pool.load("proc:drip", 48000)  # not a member of this pool


def test_pool_constructor_validates() -> None:
    with pytest.raises(ValueError):
        AssetPool([], loader=lambda i, sr: np.zeros(1, np.float32))
    dup = _info("fs:1", ["a"])
    with pytest.raises(ValueError):
        AssetPool([dup, dup], loader=lambda i, sr: np.zeros(1, np.float32))
