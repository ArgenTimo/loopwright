"""Periodic primitives (ARCHITECTURE §7.5) — every helper is loop-closed by construction (I2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from tests.helpers import make_spec

from loopwright.engine import periodic as P
from loopwright.engine.ctx import FrameCtx, SceneCtx
from loopwright.engine.scene_loader import make_scene_ctx
from loopwright.errors import LoopClosureError

WAVES = [P.osc, P.tri, P.saw]
N = 480  # fast-tier loop length (8 fps × 60 s)


@pytest.fixture(scope="module")
def sc(tmp_path_factory: pytest.TempPathFactory) -> SceneCtx:
    return make_scene_ctx(make_spec(), tmp_path_factory.mktemp("sprites"))


def _offsets() -> st.SearchStrategy[float]:
    # keep offsets a hair away from integers: saw has its inherent discontinuity there and
    # ``(k + offset) mod 1`` may legitimately land on either side of it in float arithmetic
    return st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False).filter(
        lambda o: abs(o - round(o)) > 1e-6
    )


# ---------------------------------------------------------------------------- osc / tri / saw
@pytest.mark.parametrize("wave", WAVES, ids=lambda f: f.__name__)
@settings(max_examples=60, deadline=None)
@given(k=st.integers(min_value=0, max_value=20), offset=_offsets())
def test_wave_closed_scalar(wave, k: int, offset: float) -> None:
    assert np.allclose(wave(0.0, k, offset), wave(1.0, k, offset), atol=1e-6)


@pytest.mark.parametrize("wave", WAVES, ids=lambda f: f.__name__)
@settings(max_examples=30, deadline=None)
@given(k=st.integers(min_value=0, max_value=20), offset=_offsets())
def test_wave_closed_array(wave, k: int, offset: float) -> None:
    a = wave(np.zeros(7), k, offset)
    b = wave(np.ones(7), k, offset)
    assert a.shape == (7,) and a.dtype == np.float32
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("wave", WAVES, ids=lambda f: f.__name__)
def test_wave_closed_over_phase_grid_shift(wave) -> None:
    """Shifting the phase grid by exactly one loop must not change any value."""
    grid = np.linspace(0.0, 1.0, N, endpoint=False)
    a, b = wave(grid, 3, 0.2), wave(grid + 1.0, 3, 0.2)
    if wave is P.saw:
        # the sawtooth's wrap point is the same point mod 1: compare on the circle
        d = np.abs(a - b)
        assert np.all(np.minimum(d, 1.0 - d) < 1e-5)
    else:
        assert np.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("wave", WAVES, ids=lambda f: f.__name__)
@pytest.mark.parametrize("bad_k", [2.5, "3", 1.0000001, True, np.array([1.0, 2.5])])
def test_wave_non_integer_cycles_raise(wave, bad_k) -> None:
    with pytest.raises(LoopClosureError):
        wave(0.3, bad_k)


@pytest.mark.parametrize("wave", WAVES, ids=lambda f: f.__name__)
def test_wave_integral_float_and_numpy_int_accepted(wave) -> None:
    assert wave(0.3, 3.0) == wave(0.3, 3)
    assert wave(0.3, np.int64(3)) == wave(0.3, 3)


def test_wave_ranges_and_shapes() -> None:
    grid = np.linspace(0.0, 1.0, 1000, endpoint=False)
    o, t, s = P.osc(grid, 4), P.tri(grid, 4), P.saw(grid, 4)
    assert o.min() >= -1.0 and o.max() <= 1.0
    assert t.min() >= -1.0 and t.max() <= 1.0
    assert t.min() == pytest.approx(-1.0) and t.max() == pytest.approx(1.0, abs=1e-2)
    assert s.min() >= 0.0 and s.max() < 1.0
    assert P.saw(0.25, 2) == pytest.approx(0.5)
    assert isinstance(P.osc(0.1, 2), float)


def test_tri_starts_at_minus_one_as_documented() -> None:
    """``P.tri`` docstring: "starts at -1 at φ=0 when offset=0".

    Known to FAIL: the implementation ``4·|frac − 0.5| − 1`` is +1 at φ=0 and −1 at φ=0.5, the
    opposite of its docstring. Either the formula or the docstring must change (scene authors
    read the docstring via SCENE_AUTHORING / ``lw effects doc``).
    """
    assert P.tri(0.0, 1) == pytest.approx(-1.0)
    assert P.tri(0.5, 1) == pytest.approx(1.0)


def test_osc_accepts_int_array_of_cycles() -> None:
    ks = np.array([1, 2, 3, 7])
    v0 = P.osc(0.0, ks)
    v1 = P.osc(1.0, ks)
    assert v0.shape == (4,) and np.allclose(v0, v1, atol=1e-6)
    assert np.allclose(P.osc(0.25, ks), [np.sin(2 * np.pi * 0.25 * k) for k in ks], atol=1e-6)
    # integral float arrays are fine, fractional ones are not
    assert np.allclose(P.osc(0.25, ks.astype(float)), P.osc(0.25, ks))


# ----------------------------------------------------------------------------------- scroll
@settings(max_examples=100, deadline=None)
@given(
    phase=st.floats(min_value=0.0, max_value=1.0),
    period=st.integers(min_value=1, max_value=2000),
    cycles=st.integers(min_value=0, max_value=20),
)
def test_scroll_range_and_type(phase: float, period: int, cycles: int) -> None:
    v = P.scroll(phase, period, cycles)
    assert isinstance(v, int)
    assert 0 <= v < period


@pytest.mark.parametrize("period", [1, 7, 100, 320, 1440])
@pytest.mark.parametrize("cycles", [0, 1, 3, 20])
def test_scroll_closed_at_zero(period: int, cycles: int) -> None:
    assert P.scroll(0.0, period, cycles) == 0
    assert P.scroll(1.0, period, cycles) == 0


def test_scroll_monotone_for_one_cycle() -> None:
    vals = [P.scroll(f / N, 100, 1) for f in range(N)]
    assert vals == sorted(vals)
    assert vals[0] == 0 and vals[-1] == 99


@pytest.mark.parametrize(("period", "cycles"), [(100, 1), (100, 3), (320, 2), (37, 5), (480, 4)])
def test_scroll_wraps_exactly_cycles_times_per_loop(period: int, cycles: int) -> None:
    vals = [P.scroll(f / N, period, cycles) for f in range(N)]
    # a wrap is a drop; the loop seam (N-1 → 0) counts too
    drops = sum(1 for i in range(1, N) if vals[i] < vals[i - 1])
    drops += 1 if vals[0] < vals[-1] else 0
    assert drops == cycles


def test_scroll_invalid_args() -> None:
    with pytest.raises(LoopClosureError):
        P.scroll(0.2, 100, 1.5)
    with pytest.raises(ValueError, match="period_px"):
        P.scroll(0.2, 0, 1)


# ------------------------------------------------------------------------------------- step
@pytest.mark.parametrize(
    ("value", "quantum", "expected"),
    [
        (0.9, 1, 0),
        (1.0, 1, 1),
        (-0.5, 1, -1),
        (-0.0001, 1, -1),
        (-3.2, 2, -4),
        (7.9, 4, 4),
        (8.0, 4, 8),
        (13, 5, 10),
    ],
)
def test_step_floors_to_quantum(value: float, quantum: int, expected: int) -> None:
    out = P.step(value, quantum)
    assert out == expected and isinstance(out, int)


def test_step_arrays() -> None:
    out = P.step(np.array([0.9, 2.1, -1.1, 6.0]), 2)
    assert out.dtype == np.int64
    assert out.tolist() == [0, 2, -2, 6]


def test_step_bad_quantum() -> None:
    with pytest.raises(ValueError, match="quantum"):
        P.step(1.0, 0)


# -------------------------------------------------------------------------- smooth_loop_noise
@pytest.mark.parametrize("key", ["wind", "sway:seed=1234", "x"])
def test_smooth_loop_noise_periodic(key: str) -> None:
    assert P.smooth_loop_noise(0.0, key) == pytest.approx(P.smooth_loop_noise(1.0, key), abs=1e-6)
    grid = np.linspace(0.0, 1.0, 512, endpoint=False)
    assert np.allclose(
        P.smooth_loop_noise(grid, key), P.smooth_loop_noise(grid + 1.0, key), atol=1e-5
    )


def test_smooth_loop_noise_bounded() -> None:
    grid = np.linspace(0.0, 1.0, 8192, endpoint=False)
    for key in ("a", "b", "fog", "long key with spaces"):
        v = P.smooth_loop_noise(grid, key)
        assert v.dtype == np.float32 and v.shape == grid.shape
        # normalized to [-1, 1]; 1e-4 covers float32 accumulation over the harmonic sum
        assert float(np.abs(v).max()) <= 1.0 + 1e-4
        # and it actually uses the range (normalization is not a no-op)
        assert float(np.abs(v).max()) > 0.9


def test_smooth_loop_noise_deterministic_and_key_dependent() -> None:
    grid = np.linspace(0.0, 1.0, 256, endpoint=False)
    a1 = P.smooth_loop_noise(grid, "k1")
    a2 = P.smooth_loop_noise(grid, "k1")
    b = P.smooth_loop_noise(grid, "k2")
    assert np.array_equal(a1, a2)
    assert not np.allclose(a1, b, atol=1e-3)
    assert isinstance(P.smooth_loop_noise(0.3, "k1"), float)


def test_smooth_loop_noise_harmonics_param() -> None:
    with pytest.raises(ValueError, match="harmonics"):
        P.smooth_loop_noise(0.1, "k", harmonics=0)
    # a single harmonic is a pure sine: exactly one sign change pair per loop
    grid = np.linspace(0.0, 1.0, 1024, endpoint=False)
    v = P.smooth_loop_noise(grid, "k", harmonics=1)
    crossings = int(np.count_nonzero(np.diff(np.sign(v)) != 0))
    assert crossings in (1, 2)


# --------------------------------------------------------------------------- loop_noise_field
def test_loop_noise_field_volume(sc: SceneCtx) -> None:
    nf = P.loop_noise_field(sc, "fog", grid=(16, 24), t_slices=8)
    assert nf.volume.shape == (8, 16, 24) and nf.volume.dtype == np.float32
    assert float(nf.volume.min()) >= 0.0 and float(nf.volume.max()) <= 1.0
    assert nf.grid == (16, 24) and nf.t_slices == 8


def test_loop_noise_field_sample_closed_and_shaped(sc: SceneCtx) -> None:
    nf = P.loop_noise_field(sc, "fog", grid=(16, 24), t_slices=8)
    s0 = nf.sample(sc.frame(0))
    probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
    s1 = nf.sample(probe)
    assert s0.shape == (sc.h, sc.w) and s0.dtype == np.float32
    assert np.array_equal(s0, s1)
    assert float(s0.min()) >= 0.0 and float(s0.max()) <= 1.0
    # different frames differ (the field is not degenerate)
    assert not np.array_equal(s0, nf.sample(sc.frame(sc.n // 3)))


def test_loop_noise_field_offset_wraps(sc: SceneCtx) -> None:
    nf = P.loop_noise_field(sc, "fog", grid=(16, 24), t_slices=8)
    fc = sc.frame(5)
    base = nf.sample(fc, scale=1.0)
    # at scale=1 the grid spans one frame width, so an offset of W pixels is a full wrap
    # (equal up to float32 rounding of the bilinear sample coordinates)
    assert np.allclose(base, nf.sample(fc, scale=1.0, offset_px=(sc.w, 0)), atol=1e-5)
    assert np.allclose(base, nf.sample(fc, scale=1.0, offset_px=(0, sc.w)), atol=1e-5)
    assert not np.array_equal(base, nf.sample(fc, scale=1.0, offset_px=(sc.w // 3, 0)))


def test_loop_noise_field_deterministic_and_key_dependent(sc: SceneCtx) -> None:
    a = P.loop_noise_field(sc, "fog", grid=(8, 8), t_slices=4)
    b = P.loop_noise_field(sc, "fog", grid=(8, 8), t_slices=4)
    c = P.loop_noise_field(sc, "smoke", grid=(8, 8), t_slices=4)
    assert np.array_equal(a.volume, b.volume)
    assert not np.array_equal(a.volume, c.volume)


def test_loop_noise_field_rejects_tiny_grid(sc: SceneCtx) -> None:
    with pytest.raises(ValueError, match="≥ 4"):
        P.loop_noise_field(sc, "fog", grid=(3, 8), t_slices=4)


# --------------------------------------------------------------------------------- schedule
def _windows(sch: P.Schedule) -> list[tuple[int, int]]:
    return [sch.window_frames(i) for i in range(len(sch.starts))]


def _circular_gap(a_start: int, a_len: int, b_start: int, n: int) -> int:
    """Frames between the end of window a and the start of window b, going forward mod n."""
    return (b_start - (a_start + a_len)) % n


@settings(max_examples=60, deadline=None)
@given(
    count=st.integers(min_value=1, max_value=8),
    duration=st.integers(min_value=1, max_value=60),
    gap=st.integers(min_value=0, max_value=40),
    key=st.sampled_from(["a", "b", "c"]),
)
def test_schedule_windows_never_overlap_and_respect_gap(
    sc: SceneCtx, count: int, duration: int, gap: int, key: str
) -> None:
    assume(count * (duration + gap) <= sc.n)
    sch = P.schedule(sc, key, count, duration, gap)
    assert len(sch.starts) == count and sch.duration_frames == duration
    assert all(0.0 <= s < 1.0 for s in sch.starts)
    wins = sorted(_windows(sch))
    for (s_a, d_a), (s_b, _) in zip(wins, wins[1:] + wins[:1], strict=True):
        assert _circular_gap(s_a, d_a, s_b, sc.n) >= gap if count > 1 else True
    # every frame is covered by at most one window
    covered = np.zeros(sc.n, dtype=np.int32)
    for s, d in wins:
        covered[(np.arange(s, s + d)) % sc.n] += 1
    assert covered.max() <= 1


def test_schedule_raises_when_it_cannot_fit(sc: SceneCtx) -> None:
    with pytest.raises(ValueError, match="cannot fit"):
        P.schedule(sc, "k", count=10, duration_frames=40, min_gap_frames=10)
    with pytest.raises(ValueError, match="duration_frames"):
        P.schedule(sc, "k", count=1, duration_frames=0, min_gap_frames=0)


def test_schedule_count_zero_is_empty(sc: SceneCtx) -> None:
    sch = P.schedule(sc, "k", 0, 10, 5)
    assert sch.starts == ()
    assert sch.active(sc.frame(0)) == []


def test_schedule_deterministic_and_key_dependent(sc: SceneCtx) -> None:
    a = P.schedule(sc, "k", 4, 10, 5)
    b = P.schedule(sc, "k", 4, 10, 5)
    c = P.schedule(sc, "other", 4, 10, 5)
    assert a.starts == b.starts
    assert a.starts != c.starts


def test_schedule_active_probe_equals_frame0(sc: SceneCtx) -> None:
    for key in ("a", "b", "c", "d"):
        sch = P.schedule(sc, key, 6, 30, 5)
        probe = FrameCtx._closure_probe(sc.n, sc.fps, sc.w, sc.h)
        assert sch.active(probe) == sch.active(sc.frame(0))


def test_schedule_active_local_t_in_unit_interval(sc: SceneCtx) -> None:
    sch = P.schedule(sc, "k", 5, 20, 10)
    for f in range(sc.n):
        for _, lt in sch.active(sc.frame(f)):
            assert 0.0 <= lt < 1.0


def test_schedule_active_exact_duration_frames(sc: SceneCtx) -> None:
    """Each event is active for exactly ``duration_frames`` frames (counting mod N).

    Known to FAIL: ``Schedule.active`` compares ``((phase - start) % 1) / duration < 1`` in
    float arithmetic; at the frame right after the window ``phase - start`` can come out a hair
    below ``duration`` so the window is 21 frames long instead of 20 for some starts.
    """
    for key in ("a", "b", "c"):
        sch = P.schedule(sc, key, 5, 20, 10)
        counts = [0] * 5
        for f in range(sc.n):
            for i, _ in sch.active(sc.frame(f)):
                counts[i] += 1
        assert counts == [20] * 5, f"key={key!r} active frames per event: {counts}"


def test_schedule_active_adjacent_windows_never_overlap(sc: SceneCtx) -> None:
    """With zero slack and zero gap windows tile the loop; no frame may have two active events.

    Known to FAIL for the same float off-by-one as ``test_schedule_active_exact_duration_frames``.
    """
    sch = P.schedule(sc, "tile", count=24, duration_frames=20, min_gap_frames=0)  # 24×20 = 480
    worst = max(len(sch.active(sc.frame(f))) for f in range(sc.n))
    assert worst == 1


# --------------------------------------------------------------------------------- divisors
@pytest.mark.parametrize("n", [1, 2, 7, 13, 97, 480, 1440, 2880])
def test_divisors(n: int) -> None:
    assert P.divisors(n) == [d for d in range(1, n + 1) if n % d == 0]


def test_divisors_known_values() -> None:
    assert P.divisors(7) == [1, 7]
    assert len(P.divisors(1440)) == 36
    assert P.divisors(480)[:6] == [1, 2, 3, 4, 5, 6] and P.divisors(480)[-1] == 480


def test_stable_key_is_not_python_hash() -> None:
    assert P.stable_key("a", 1) == P.stable_key("a", 1)
    assert P.stable_key("a", 1) != P.stable_key("a", 2)


def test_sprites_dir_fixture_unused(sc: SceneCtx, tmp_path: Path) -> None:
    # sanity: the module-scoped ctx is the fast-tier configuration the tests above assume
    assert sc.n == N and (sc.w, sc.h) == (320, 180)
