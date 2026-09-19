"""GranularTexture / EventTrack / RhythmTrack: block-size invariance, determinism, tails across
blocks, min-gap and no-repeat properties (I3, I6), and the ``Bed`` re-export."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from loopwright.audio.assets import AssetInfo, AssetLibrary, AssetPool
from loopwright.audio.base import Mix, Source, Track
from loopwright.audio.ctx import AudioCtx
from loopwright.audio.tracks import (
    EventTrack,
    GranularTexture,
    RhythmTrack,
    _UsageWindow,
    _VoiceMixer,
    pitch_shift,
    pitch_shift_length,
)

SR = 48_000


# ----------------------------------------------------------------------------- test doubles
class NoiseSource(Source):
    """Deterministic white noise source (does not depend on agent A's sources.py)."""

    def setup(self, ac: AudioCtx, name: str) -> None:
        self.rng = ac.rng(name)

    def render(self, n: int) -> np.ndarray:
        return (self.rng.standard_normal(n) * 0.1).astype(np.float32)


def synth_pool(sr: int, specs: dict[str, float], seed: int = 0) -> AssetPool:
    """In-memory pool of noise assets {id: duration_s} with a loader that ignores the library."""
    rng = np.random.default_rng(seed)
    arrays = {
        i: (rng.standard_normal(int(d * sr)) * 0.05).astype(np.float32) for i, d in specs.items()
    }
    infos = [
        AssetInfo(
            i, "", ("synthetic",), d, sr, 1, "CC0", "test", "", "", None, -23.0, "", "approved"
        )
        for i, d in specs.items()
    ]

    def load(asset_id: str, want_sr: int) -> np.ndarray:
        assert want_sr == sr
        return arrays[asset_id]

    return AssetPool(infos, load, ("synthetic",))


@pytest.fixture(scope="module")
def lib(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    return AssetLibrary(tmp_path_factory.mktemp("assets") / "audio")


def ctx(lib: AssetLibrary, seconds: float = 60.0, seed: int = 7, sr: int = SR) -> AudioCtx:
    return AudioCtx(sr, seconds, seed, "focus", lib)


def render_blocks(track: Track, ac: AudioCtx, block_s: float, seconds: float) -> np.ndarray:
    track.setup(ac)
    total = int(seconds * ac.sr)
    out, t = [], 0
    while t < total:
        n = min(int(block_s * ac.sr), total - t)
        blk = track.render(n)
        assert blk.shape == (n, 2) and blk.dtype == np.float32
        out.append(blk)
        t += n
    return np.concatenate(out)


def granular(lib: AssetLibrary, **kw: object) -> GranularTexture:
    pool = lib.query(["hum", "wind", "water"], min_duration_s=10)
    return GranularTexture("tex", pool, grain_s=(1.5, 4.0), pitch_semitones=(-1, 0), **kw)  # type: ignore[arg-type]


def events(lib: AssetLibrary, **kw: object) -> EventTrack:
    pool = lib.query(["click", "drip", "bubble"], max_duration_s=2)
    params: dict[str, object] = {
        "rate_per_min": 30,
        "min_gap_s": 0.5,
        "gain_db": (-12, -6),
        "pan": (-0.6, 0.6),
        "pitch_semitones": (-1, 1),
    }
    params.update(kw)
    return EventTrack("ev", pool, **params)  # type: ignore[arg-type]


def rhythm_pool(lib: AssetLibrary, **kw: object) -> RhythmTrack:
    return RhythmTrack("rh", lib.query(["click"]), [0.0, 0.35], (1.2, 1.8), **kw)  # type: ignore[arg-type]


def rhythm_source(lib: AssetLibrary) -> RhythmTrack:
    return RhythmTrack("rhs", NoiseSource(), [0.0, 0.2, 0.4], (1.0, 1.5), width=1.0)


FACTORIES = {
    "granular": granular,
    "events": events,
    "events_reverb": lambda lib: events(lib, reverb=0.3),
    "rhythm_pool": rhythm_pool,
    "rhythm_source": rhythm_source,
}


# ------------------------------------------------------------------------ block invariance
@pytest.mark.parametrize("kind", sorted(FACTORIES))
def test_block_size_invariance(lib: AssetLibrary, kind: str) -> None:
    make = FACTORIES[kind]
    ref = render_blocks(make(lib), ctx(lib), 10.0, 20.0)
    for block_s in (7.0, 1.3, 0.37):
        other = render_blocks(make(lib), ctx(lib), block_s, 20.0)
        assert np.array_equal(ref, other), f"{kind}: block_s={block_s} differs"
    assert float(np.abs(ref).max()) > 0.0


@pytest.mark.parametrize("kind", sorted(FACTORIES))
def test_deterministic_and_seed_sensitive(lib: AssetLibrary, kind: str) -> None:
    make = FACTORIES[kind]
    a = render_blocks(make(lib), ctx(lib, seed=1), 10.0, 30.0)
    b = render_blocks(make(lib), ctx(lib, seed=1), 10.0, 30.0)
    c = render_blocks(make(lib), ctx(lib, seed=2), 10.0, 30.0)
    assert hashlib.blake2b(a.tobytes()).digest() == hashlib.blake2b(b.tobytes()).digest()
    assert not np.array_equal(a, c)


def test_track_setup_resets_state(lib: AssetLibrary) -> None:
    tr = events(lib)
    a = render_blocks(tr, ctx(lib), 5.0, 15.0)
    b = render_blocks(tr, ctx(lib), 5.0, 15.0)  # same object, re-setup
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------- voice mixer
def test_voice_mixer_carries_tails_across_blocks() -> None:
    m = _VoiceMixer(2)
    buf = np.ones((10, 2), np.float32)
    m.add(7, buf)
    m.add(12, buf * 2)
    b0 = m.render(0, 10)
    assert b0[:7].sum() == 0 and np.all(b0[7:] == 1)
    assert m.active == 2
    b1 = m.render(10, 10)
    assert np.all(b1[:2] == 1) and np.all(b1[2:7] == 3) and np.all(b1[7:] == 2)
    b2 = m.render(20, 10)
    assert np.all(b2[:2] == 2) and b2[2:].sum() == 0
    assert m.active == 0
    assert m.render(30, 5).shape == (5, 2)


def test_voice_mixer_mono_and_empty_buffers() -> None:
    m = _VoiceMixer(1)
    m.add(0, np.zeros(0, np.float32))
    assert m.active == 0
    m.add(3, np.full(4, 0.5, np.float32))
    out = m.render(0, 8)
    assert out.shape == (8,) and np.all(out[3:7] == 0.5)


def test_usage_window_collides_within_window_and_prunes() -> None:
    w = _UsageWindow(100)
    w.record(("a", 0), 50)
    assert w.collides(("a", 0), 149) and not w.collides(("a", 0), 150)
    assert not w.collides(("a", 1), 60)
    for i in range(5000):
        w.record(("b", i), 100_000 + i)
    assert w.last_use(("a", 0)) is None  # pruned as older than the window


# ------------------------------------------------------------------------------ pitch
def test_pitch_shift_lengths_and_identity() -> None:
    x = np.sin(np.linspace(0, 40, 4800)).astype(np.float32)
    assert pitch_shift(x, 0.0) is x
    up = pitch_shift(x, 12.0)
    assert up.shape[0] == pitch_shift_length(4800, 12.0) == 2400
    down = pitch_shift(x, -12.0)
    assert down.shape[0] == 9599
    assert np.allclose(down[::2], x[:4800], atol=1e-6)  # exact at integer positions
    assert up.dtype == np.float32


# ------------------------------------------------------------------------------ events
def _onsets(placed: list[tuple[int, str]]) -> list[int]:
    return [t for t, _ in placed]


def test_event_track_respects_min_gap_and_rate(lib: AssetLibrary) -> None:
    tr = events(lib, rate_per_min=12, min_gap_s=2.0)
    render_blocks(tr, ctx(lib), 10.0, 600.0)
    t = np.array(_onsets(tr.placed))
    assert np.all(np.diff(t) >= 2.0 * SR)
    per_min = len(t) / 10.0
    assert 12 * 0.6 <= per_min <= 12 * 1.4  # Poisson over 10 min, generous band
    d = tr.describe()
    assert d["rate_per_min"] == 12 and d["min_gap_s"] == 2.0 and d["kind"] == "EventTrack"
    assert d["pool"] == tr.pool.describe()


def test_event_track_serves_pool_assets_and_records_usage(lib: AssetLibrary) -> None:
    tr = events(lib)
    render_blocks(tr, ctx(lib), 10.0, 60.0)
    used = {i.id for i in tr.pool.used_assets()}
    assert used and used <= set(tr.pool.ids)
    assert {a for _, a in tr.placed} == used


def test_event_no_repeat_window_prefers_unplayed_assets(lib: AssetLibrary) -> None:
    tr = events(lib, rate_per_min=30, min_gap_s=1.0, no_repeat_window_s=300)
    render_blocks(tr, ctx(lib), 10.0, 60.0)
    ids = [a for _, a in tr.placed]
    n = len(tr.pool)
    # the first len(pool) events are all different assets (window still empty)
    assert len(set(ids[:n])) == n


def test_event_with_tiny_pool_still_varies(lib: AssetLibrary) -> None:
    pool = AssetPool([lib.query(["relay"]).info("proc:click_relay")], lib.load)
    tr = EventTrack("one", pool, rate_per_min=30, min_gap_s=1.0, pitch_semitones=(-1, 1))
    out = render_blocks(tr, ctx(lib), 10.0, 30.0)
    assert len(tr.placed) >= 5
    # consecutive one-shots are not sample-identical: pitch/gain vary per event
    (t0, _), (t1, _) = tr.placed[0], tr.placed[1]
    seg0 = out[t0 : t0 + 4000, 0]
    seg1 = out[t1 : t1 + 4000, 0]
    assert not np.allclose(seg0, seg1, atol=1e-6)


def test_event_tail_spans_block_boundary(lib: AssetLibrary) -> None:
    class AtEnd(EventTrack):
        def _draw_gap(self) -> int:
            return int(9.9 * SR) if not self.placed else int(60 * SR)

    pool = lib.query(["creak"])
    tr = AtEnd("tail", pool, rate_per_min=1, min_gap_s=1)
    tr.setup(ctx(lib))
    b0 = tr.render(10 * SR)
    b1 = tr.render(10 * SR)
    assert tr.placed[0][0] == int(9.9 * SR)
    assert np.abs(b0[int(9.9 * SR) :]).max() > 0
    assert np.abs(b1[: int(1.0 * SR)]).max() > 0  # creak is 1.4 s: tail lands in block 2


def test_event_reverb_uses_agent_a_reverb(lib: AssetLibrary) -> None:
    dry = render_blocks(events(lib, reverb=0.0), ctx(lib), 10.0, 20.0)
    wet = render_blocks(events(lib, reverb=0.5), ctx(lib), 10.0, 20.0)
    assert not np.array_equal(dry, wet)
    assert np.all(np.isfinite(wet))


def test_event_track_validates() -> None:
    pool = synth_pool(SR, {"a": 0.1})
    with pytest.raises(ValueError):
        EventTrack("x", pool, rate_per_min=0, min_gap_s=1)
    with pytest.raises(ValueError):
        EventTrack("x", pool, rate_per_min=1, min_gap_s=-1)


@settings(max_examples=25, deadline=None)
@given(
    rate=st.floats(0.5, 60.0),
    gap=st.floats(0.0, 20.0),
    seed=st.integers(0, 10_000),
    n_assets=st.integers(1, 6),
)
def test_property_events_min_gap_and_no_repeat(
    rate: float, gap: float, seed: int, n_assets: int
) -> None:
    sr = 8000
    pool = synth_pool(sr, {f"a{i}": 0.05 for i in range(n_assets)}, seed=seed)
    window = 30.0
    tr = EventTrack("p", pool, rate_per_min=rate, min_gap_s=gap, no_repeat_window_s=window)
    lib = AssetLibrary(Path("/nonexistent-root-for-property-test"))
    render_blocks(tr, AudioCtx(sr, 240.0, seed, "focus", lib), 7.0, 240.0)
    t = np.array(_onsets(tr.placed))
    if len(t) > 1:
        assert np.all(np.diff(t) >= round(gap * sr))
    # no asset repeats inside the window while a fresh one was available
    last: dict[str, int] = {}
    for at, a in tr.placed:
        fresh_available = any(at - last.get(i, -(10**9)) >= window * sr for i in pool.ids)
        if fresh_available:
            assert at - last.get(a, -(10**9)) >= window * sr
        last[a] = at


# ----------------------------------------------------------------------------- granular
def test_granular_no_repeat_with_large_asset_never_replays_a_bucket() -> None:
    sr = 8000
    pool = synth_pool(sr, {"long": 900.0})
    tr = GranularTexture("g", pool, grain_s=(1.0, 2.0), overlap=0.5, no_repeat_window_s=120)
    lib = AssetLibrary(Path("/nonexistent-root-for-property-test"))
    tr.setup(AudioCtx(sr, 300.0, 3, "focus", lib))
    for _ in range(30):
        tr.render(10 * sr)
    assert tr.usage.records > 600  # two chains, ~0.75 s per grain step
    assert tr.collisions > 0  # the redraw mechanism was exercised (birthday effect)...
    assert tr.repeat_violations == 0  # ...and never had to give up: I6 holds


def test_granular_small_pool_falls_back_but_keeps_rendering(lib: AssetLibrary) -> None:
    pool = lib.query(["hum"], min_duration_s=10)  # a single 12 s texture vs a 300 s window
    tr = GranularTexture("g", pool, grain_s=(1.0, 2.0))
    out = render_blocks(tr, ctx(lib), 10.0, 120.0)
    assert np.all(np.isfinite(out)) and np.abs(out).max() > 0
    assert tr.repeat_violations > 0  # documented fallback: pitch/gain still vary per grain


def test_granular_output_is_continuous_and_level_stable(lib: AssetLibrary) -> None:
    tr = granular(lib, gain_db=0.0, width=0.8)
    out = render_blocks(tr, ctx(lib), 10.0, 60.0)
    env = np.sqrt((out[: 60 * SR, 0] ** 2).reshape(60, SR).mean(axis=1))
    assert env.min() > 0.2 * env.max()  # no dropouts between grains
    assert env[1:].max() < 3.0 * np.median(env)  # no crossfade bumps
    assert np.abs(out).max() < 1.0


def test_granular_width_decorrelates_channels(lib: AssetLibrary) -> None:
    mono = render_blocks(granular(lib, width=0.0), ctx(lib), 10.0, 20.0)
    assert np.array_equal(mono[:, 0], mono[:, 1])
    wide = render_blocks(granular(lib, width=1.0), ctx(lib), 10.0, 20.0)
    corr = float(np.corrcoef(wide[:, 0], wide[:, 1])[0, 1])
    assert corr < 0.5
    # mono sum is the mid chain only: L+R = 2·cos(π/4)·A = √2·A, independent of width
    assert np.allclose(wide[:, 0] + wide[:, 1], mono[:, 0] * np.sqrt(2), atol=2e-6)


def test_granular_handles_short_assets(lib: AssetLibrary) -> None:
    pool = lib.query(["click"], max_duration_s=0.2)  # 60–180 ms one-shots as grains
    tr = GranularTexture("short", pool, grain_s=(2.0, 4.0))
    out = render_blocks(tr, ctx(lib), 10.0, 5.0)
    assert np.all(np.isfinite(out)) and np.abs(out).max() > 0


def test_granular_describe_and_validation(lib: AssetLibrary) -> None:
    tr = granular(lib)
    d = tr.describe()
    assert d["kind"] == "GranularTexture" and d["grain_s"] == [1.5, 4.0]
    assert d["pool"]["assets"] == tr.pool.ids  # type: ignore[index]
    with pytest.raises(ValueError):
        GranularTexture("bad", tr.pool, grain_s=(3.0, 1.0))
    assert GranularTexture("clamp", tr.pool, overlap=0.9).overlap == 0.5


# ------------------------------------------------------------------------------ rhythm
def test_rhythm_hits_follow_pattern_with_jitter_and_period_range(lib: AssetLibrary) -> None:
    tr = rhythm_pool(lib, jitter_ms=10.0)
    render_blocks(tr, ctx(lib), 10.0, 60.0)
    hits = np.array(tr.placed)
    starts = hits[0::2]
    seconds = hits[1::2]
    periods = np.diff(starts) / SR
    assert np.all(periods >= 1.2 - 0.03) and np.all(periods <= 1.8 + 0.03)
    offs = (seconds - starts) / SR
    assert np.all(np.abs(offs - 0.35) <= 0.02 + 1e-3)  # both hits jittered by U(0, 2·jitter)
    assert len(set(np.diff(starts).tolist())) > 1  # period really redrawn


def test_rhythm_accent_and_width(lib: AssetLibrary) -> None:
    tr = rhythm_pool(lib, jitter_ms=0.0, accent_db=6.0, width=1.0)
    out = render_blocks(tr, ctx(lib), 10.0, 10.0)
    hits = tr.placed
    first, second = hits[0], hits[1]
    e0 = np.sqrt((out[first : first + 2000] ** 2).sum(axis=0))
    e1 = np.sqrt((out[second : second + 2000] ** 2).sum(axis=0))
    assert e0[0] > e1[0] * 1.5  # accented hit is louder
    assert e0[0] > e0[1] * 2 and e1[1] > e1[0] * 2  # hit 0 at pan −width/2, hit 1 at +width/2
    assert tr.describe()["hits_per_min"] == pytest.approx(60 * 2 / 1.5)


def test_rhythm_source_bursts(lib: AssetLibrary) -> None:
    tr = rhythm_source(lib)
    out = render_blocks(tr, ctx(lib), 10.0, 10.0)
    assert len(tr.placed) >= 3 * 6
    assert np.abs(out).max() > 0 and tr.describe()["source"] == "NoiseSource"
    first = tr.placed[0]
    assert np.abs(out[first + int(0.1 * SR) : first + int(0.19 * SR)]).max() < 1e-3  # 80 ms burst


def test_rhythm_validates(lib: AssetLibrary) -> None:
    pool = lib.query(["click"])
    with pytest.raises(ValueError):
        RhythmTrack("x", pool, [], (1, 2))
    with pytest.raises(ValueError):
        RhythmTrack("x", pool, [0.0], (2, 1))
    with pytest.raises(TypeError):
        RhythmTrack("x", "not a pool", [0.0], (1, 2))  # type: ignore[arg-type]


# -------------------------------------------------------------------------------- Bed
def test_bed_is_reexported() -> None:
    from loopwright.audio import Bed as Bed1
    from loopwright.audio.bed import Bed as Bed0
    from loopwright.audio.tracks import Bed as Bed2

    assert Bed0 is Bed1 is Bed2


# ----------------------------------------------------------------------------- perf
@pytest.mark.perf
def test_asset_tracks_render_fast(lib: AssetLibrary) -> None:
    ac = ctx(lib, seconds=120.0)
    mix = Mix(-17.0, [granular(lib), events(lib, reverb=0.3), rhythm_pool(lib)])
    mix.setup(ac)
    seconds = 120.0
    t0 = time.perf_counter()
    total = int(seconds * SR)
    t = 0
    while t < total:
        n = min(10 * SR, total - t)
        mix.render(n)
        t += n
    wall = time.perf_counter() - t0
    factor = seconds / wall
    print(f"\nasset tracks: {seconds:.0f} s audio in {wall:.2f} s -> {factor:.0f}x realtime")
    assert factor > 40 / 1.5  # budget 40x with the testing-policy 1.5 margin


def test_granular_single_short_asset_pool_survives_first_draw_collision(lib: AssetLibrary) -> None:
    """Regression: with a one-asset pool the second grain chain collides with the first chain's
    reserved bucket on its very first draw; the counters must exist before that draw (this
    crashed the golden scene's hull hum)."""
    ac = ctx(lib, seconds=20.0)
    pool = ac.assets.query(["hum", "machine", "low"], min_duration_s=8)
    track = GranularTexture("hum", pool, grain_s=(4, 9), gain_db=-12, pitch_semitones=(-1, 0))
    track.setup(ac)
    out = track.render(ac.sr * 20)
    assert out.shape == (ac.sr * 20, 2) and np.isfinite(out).all()
    assert float(np.abs(out).max()) > 0.0
    assert track.collisions >= 1  # the tiny pool necessarily collides; it must not raise
