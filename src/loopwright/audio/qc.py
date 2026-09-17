"""Audio QC metrics A1–A10 (ARCHITECTURE §8.5) as streaming block statistics.

Everything is computed from blocks fed **strictly in order** to :class:`QcAnalyzer`, so a
10-minute sample or an 8-hour FLAC costs the same memory: the analyzer keeps only per-100 ms
bucket statistics (a few floats per bucket), filter states and a handful of 2 s spectral windows.
The block split does not influence the result (tests feed the same signal in different block
sizes and compare).

Metric → data:

| id | metric | data |
|---|---|---|
| A1 | integrated loudness | BS.1770-4 gated loudness from K-weighted 100 ms buckets (400 ms blocks, hop 100 ms, −70 LUFS absolute + −10 LU relative gate) |
| A2 | true peak | 4× polyphase FIR oversampling with carried filter state, plus raw sample peak |
| A3 | silence gaps | sliding 3 s RMS window on the 100 ms envelope, silent below −60 dBFS |
| A4 | harshness | Hann-windowed 2 s spectra every 30 s; energy share ≥ 8 kHz, averaged over windows |
| A5 | loudness jumps | short-term loudness (3 s, hop 1 s) from the K-weighted buckets; max rise over 1 s and 2 s |
| A6 | repetition | normalized autocorrelation of the 100 ms RMS envelope, lags 10 s … min(20 min, half the sample) |
| A7 | stereo correlation | Pearson correlation of L and R over the whole sample |
| A8 | DC offset | max abs channel mean |
| A9 | event density | envelope onsets (> +6 dB over the trailing 1 s median, ≥ 0.5 s apart) per minute vs declared ``rate_per_min`` |
| A10 | asset license | every used asset is CC0 and (at final render) approved |

``did_not_run`` (passed, warning, ``value="did_not_run"``) is reported when a metric has no data
(sample too short, no declared event tracks, no assets).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from numpy.typing import NDArray
from scipy import ndimage, signal
from scipy.fft import irfft, next_fast_len, rfft

from loopwright.audio.base import Stereo
from loopwright.schema.reports import CheckItem

F64 = NDArray[np.float64]
Purpose = Literal["sleep", "focus", "relax"]

CHECK_NAMES: dict[str, str] = {
    "A1": "loudness",
    "A2": "true peak",
    "A3": "silence gaps",
    "A4": "harshness",
    "A5": "loudness jumps",
    "A6": "repetition",
    "A7": "stereo correlation",
    "A8": "dc offset",
    "A9": "event density",
    "A10": "asset license",
}
QC_IDS: list[str] = list(CHECK_NAMES)

#: Analysis constants (§8.5 and the audio-engine skill).
HOP_S = 0.1  # envelope / gating bucket
LOUDNESS_TOL_LU = 1.0
TRUE_PEAK_MAX_DBTP = -1.0
SILENCE_DBFS = -60.0
SILENCE_WINDOW_S = 3.0
HARSH_WINDOW_S = 2.0
HARSH_HOP_S = 30.0
HARSH_HZ = 8000.0
HARSH_MAX_SHARE: dict[str, float] = {"sleep": 0.06, "focus": 0.10, "relax": 0.10}
ST_WINDOW_S = 3.0
ST_HOP_S = 1.0
JUMP_SPAN_S = 2.0
JUMP_MAX_LU: dict[str, float] = {"sleep": 4.0, "focus": 6.0, "relax": 6.0}
JUMP_GATE_LUFS = -70.0  # rises from (near) digital silence are A3's business, not A5's
REPEAT_MIN_LAG_S = 10.0
REPEAT_MAX_LAG_S = 1200.0
REPEAT_MAX = 0.6
STEREO_MIN_CORR = 0.1
DC_MAX = 1e-4
ONSET_DB = 6.0
ONSET_MEDIAN_S = 1.0
ONSET_MIN_GAP_S = 0.5
DENSITY_TOL = 0.30
DENSITY_MIN_SECONDS = 120.0
ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0
LOUDNESS_FLOOR = -100.0  # reported instead of -inf for digital silence
DID_NOT_RUN = "did_not_run"


# ------------------------------------------------------------------------------ small helpers
def k_weighting(sr: int) -> list[tuple[F64, F64]]:
    """BS.1770 K-weighting as two IIR stages (pre-filter shelf, RLB high-pass) for ``sr``."""
    shelf = pyln.IIRfilter(4.0, 1.0 / math.sqrt(2.0), 1500.0, sr, "high_shelf")
    rlb = pyln.IIRfilter(0.0, 0.5, 38.0, sr, "high_pass")
    return [
        (np.asarray(shelf.b, dtype=np.float64), np.asarray(shelf.a, dtype=np.float64)),
        (np.asarray(rlb.b, dtype=np.float64), np.asarray(rlb.a, dtype=np.float64)),
    ]


def _lufs(z: F64) -> F64:
    """Loudness of summed K-weighted mean-square power(s); silence → ``LOUDNESS_FLOOR``."""
    with np.errstate(divide="ignore"):
        out = -0.691 + 10.0 * np.log10(np.asarray(z, dtype=np.float64))
    return np.maximum(out, LOUDNESS_FLOOR)


def _lufs1(z: float) -> float:
    return float(_lufs(np.asarray([z]))[0])


def _db(x: float, floor: float = LOUDNESS_FLOOR) -> float:
    return float(20.0 * math.log10(x)) if x > 0 else floor


def integrated_loudness(k_ms: F64, hop_s: float = HOP_S) -> float:
    """BS.1770-4 gated integrated loudness from per-bucket K-weighted mean-square (m, ch)."""
    per_block = round(0.4 / hop_s)
    if k_ms.shape[0] < per_block:
        return LOUDNESS_FLOOR
    c = np.cumsum(np.concatenate([np.zeros((1, k_ms.shape[1])), k_ms], axis=0), axis=0)
    z = (c[per_block:] - c[:-per_block]) / per_block  # (blocks, ch): 400 ms windows, hop 100 ms
    lk = _lufs(z.sum(axis=1))
    keep = lk > ABS_GATE_LUFS
    if not keep.any():
        return LOUDNESS_FLOOR
    rel = _lufs1(float(z[keep].mean(axis=0).sum())) + REL_GATE_LU
    keep &= lk > rel
    if not keep.any():
        return LOUDNESS_FLOOR
    return _lufs1(float(z[keep].mean(axis=0).sum()))


def short_term_loudness(k_ms: F64, hop_s: float = HOP_S) -> F64:
    """Ungated short-term loudness (3 s windows, hop 1 s) from K-weighted buckets."""
    win = round(ST_WINDOW_S / hop_s)
    hop = round(ST_HOP_S / hop_s)
    if k_ms.shape[0] < win:
        return np.zeros(0)
    c = np.cumsum(np.concatenate([np.zeros((1, k_ms.shape[1])), k_ms], axis=0), axis=0)
    starts = np.arange(0, k_ms.shape[0] - win + 1, hop)
    z = (c[starts + win] - c[starts]) / win
    return _lufs(z.sum(axis=1))


def max_loudness_rise(st: F64, span_s: float = JUMP_SPAN_S) -> tuple[float, float] | None:
    """Largest rise of short-term loudness within ``span_s``; ``(rise_lu, at_s)`` or None."""
    if st.shape[0] < 2:
        return None
    best, at = 0.0, 0.0
    for k in range(1, int(span_s / ST_HOP_S) + 1):
        if k >= st.shape[0]:
            break
        rise = st[k:] - st[:-k]
        rise = np.where(st[:-k] > JUMP_GATE_LUFS, rise, -np.inf)
        i = int(np.argmax(rise))
        if rise[i] > best:
            best, at = float(rise[i]), float((i + k) * ST_HOP_S)
    return best, at


def longest_silence(env_ms: F64, hop_s: float = HOP_S) -> tuple[float, int] | None:
    """Longest run of silent 3 s windows on the envelope → ``(seconds, n_silent_windows)``."""
    win = round(SILENCE_WINDOW_S / hop_s)
    if env_ms.shape[0] < win:
        return None
    c = np.concatenate([[0.0], np.cumsum(env_ms)])
    rms = np.sqrt(np.maximum((c[win:] - c[:-win]) / win, 0.0))
    silent = rms < 10.0 ** (SILENCE_DBFS / 20.0)
    if not silent.any():
        return 0.0, 0
    # longest run of consecutive silent windows (hop = one bucket)
    padded = np.concatenate([[0], silent.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    run = int((edges[1::2] - edges[::2]).max())
    return SILENCE_WINDOW_S + (run - 1) * hop_s, int(silent.sum())


def envelope_autocorr_peak(
    env: F64,
    hop_s: float = HOP_S,
    min_lag_s: float = REPEAT_MIN_LAG_S,
    max_lag_s: float = REPEAT_MAX_LAG_S,
) -> tuple[float, float] | None:
    """Peak normalized autocorrelation of the envelope over ``[min_lag, max_lag]`` → (r, lag_s)."""
    n = env.shape[0]
    lo = round(min_lag_s / hop_s)
    hi = min(round(max_lag_s / hop_s), n // 2)
    if hi <= lo:
        return None
    x = env - env.mean()
    var = float(np.dot(x, x))
    if var <= 0.0:
        return None
    nfft = int(next_fast_len(2 * n))
    spec = rfft(x, nfft)
    c = np.asarray(irfft(np.abs(spec) ** 2, nfft), dtype=np.float64)[: hi + 1]
    lags = np.arange(lo, hi + 1)
    r = (c[lo : hi + 1] / (n - lags)) / (var / n)
    peak = float(r.max())
    # report the shortest lag within 2 % of the peak (a 30 s period also peaks at 60 s, 90 s …)
    k = int(np.flatnonzero(r >= peak - 0.02 * abs(peak))[0])
    return peak, float(lags[k] * hop_s)


def detect_onsets(env: F64, hop_s: float = HOP_S) -> list[int]:
    """Bucket indices where the envelope exceeds its trailing 1 s median by > 6 dB, ≥ 0.5 s apart."""
    n = env.shape[0]
    m = max(round(ONSET_MEDIAN_S / hop_s), 1)
    if n <= m:
        return []
    db = 20.0 * np.log10(np.maximum(env, 1e-6))
    padded = np.concatenate([np.full(m, db[0]), db])
    trailing = np.median(np.lib.stride_tricks.sliding_window_view(padded, m)[:n], axis=1)
    cand = np.flatnonzero(db - trailing > ONSET_DB)
    gap = round(ONSET_MIN_GAP_S / hop_s)
    onsets: list[int] = []
    last = -gap
    for t in cand.tolist():
        if t - last >= gap:
            onsets.append(int(t))
            last = int(t)
    return onsets


def declared_rate_per_min(declared_events: Sequence[Mapping[str, Any]]) -> float:
    """Sum of ``rate_per_min`` over declared event tracks (``Track.describe()`` dicts)."""
    total = 0.0
    for d in declared_events:
        rate = d.get("rate_per_min")
        if isinstance(rate, int | float) and not isinstance(rate, bool):
            total += float(rate)
    return total


# ------------------------------------------------------------------------- streaming pieces
class _TruePeak:
    """4× oversampled peak via a polyphase FIR (81-tap Kaiser low-pass, as ``resample_poly``).

    Each phase is a causal FIR of ``L`` taps evaluated with ``ndimage.convolve1d`` on the block
    prefixed by the previous ``L - 1`` samples, so every output sample is the same sum over the
    same inputs whatever the block split (block-split invariant, ~2× faster than ``lfilter``).
    """

    def __init__(self, channels: int, up: int = 4) -> None:
        half = 10 * up
        h = signal.firwin(2 * half + 1, 1.0 / up, window=("kaiser", 5.0)) * up
        taps = [h[p::up] for p in range(up)]
        self.L = max(t.shape[0] for t in taps)
        self.phases: list[F64] = [
            np.pad(t, (0, self.L - t.shape[0])).astype(np.float64) for t in taps
        ]
        self.carry: F64 = np.zeros((self.L - 1, channels))
        self.peak = 0.0

    def feed(self, x: F64) -> None:
        if x.shape[0] == 0:
            return
        self.peak = max(self.peak, float(np.abs(x).max()))
        xp = np.concatenate([self.carry, x], axis=0)
        for hp in self.phases:
            y = ndimage.convolve1d(
                xp, hp, axis=0, mode="constant", cval=0.0, origin=-(self.L // 2)
            )[self.L - 1 :]
            self.peak = max(self.peak, float(np.abs(y).max()))
        self.carry = xp[-(self.L - 1) :].copy()


class _Buckets:
    """Per-``hop`` mean-square of the raw and K-weighted signal, aligned to absolute samples."""

    def __init__(self, sr: int, hop: int, channels: int) -> None:
        self.hop = hop
        self.filters = k_weighting(sr)
        self.zi: list[F64] = [np.zeros((a.shape[0] - 1, channels)) for _, a in self.filters]
        self.carry: F64 = np.zeros((0, channels))
        self.raw: list[F64] = []
        self.kw: list[F64] = []

    def feed(self, x: F64) -> None:
        if self.carry.shape[0]:
            x = np.concatenate([self.carry, x], axis=0)
        m = x.shape[0] // self.hop
        cut = m * self.hop
        self.carry = x[cut:].copy()
        if m == 0:
            return
        head = x[:cut]
        kw = head
        for i, (b, a) in enumerate(self.filters):
            kw, self.zi[i] = signal.lfilter(b, a, kw, axis=0, zi=self.zi[i])
        ch = head.shape[1]
        self.raw.append(np.square(head.reshape(m, self.hop, ch)).mean(axis=1))
        self.kw.append(np.square(kw.reshape(m, self.hop, ch)).mean(axis=1))

    def finish(self) -> tuple[F64, F64]:
        ch = self.carry.shape[1]
        raw = np.concatenate(self.raw, axis=0) if self.raw else np.zeros((0, ch))
        kw = np.concatenate(self.kw, axis=0) if self.kw else np.zeros((0, ch))
        return raw, kw


class _Windows:
    """Mono sample windows of ``win`` samples starting every ``hop`` samples (absolute)."""

    def __init__(self, win: int, hop: int) -> None:
        self.win, self.hop = win, hop
        self.next_k = 0
        self.partial: dict[int, tuple[F64, int]] = {}
        self.done: list[F64] = []

    def feed(self, pos: int, mono: F64) -> None:
        end = pos + mono.shape[0]
        while self.next_k * self.hop < end:
            self.partial[self.next_k] = (np.zeros(self.win), 0)
            self.next_k += 1
        for k in sorted(self.partial):
            buf, _ = self.partial[k]
            s = k * self.hop
            lo, hi = max(s, pos), min(s + self.win, end)
            if lo < hi:
                buf[lo - s : hi - s] = mono[lo - pos : hi - pos]
                self.partial[k] = (buf, hi - s)
                if hi - s == self.win:
                    self.done.append(buf)
                    del self.partial[k]


def hf_energy_share(mono: F64, sr: int, hz: float = HARSH_HZ) -> float | None:
    """Share of spectral energy at/above ``hz`` in a Hann-windowed frame; None if silent."""
    n = mono.shape[0]
    w = signal.windows.hann(n, sym=False)
    p = np.abs(rfft(mono * w)) ** 2
    total = float(p.sum())
    if total <= 0.0:
        return None
    k = math.ceil(hz * n / sr)
    return float(p[k:].sum() / total) if k < p.shape[0] else 0.0


# ---------------------------------------------------------------------------------- analyzer
@dataclass
class QcStats:
    """Raw measurements from one pass over the signal (everything A1–A9 needs)."""

    sr: int
    samples: int
    channels: int
    integrated_lufs: float
    true_peak_dbtp: float
    dc_offset: float
    stereo_corr: float | None
    longest_silence_s: float | None
    silent_windows: int
    hf_share_mean: float | None
    hf_share_max: float | None
    hf_windows: int
    max_rise_lu: float | None
    max_rise_at_s: float | None
    st_windows: int
    autocorr_peak: float | None
    autocorr_lag_s: float | None
    onsets: list[int] = field(default_factory=list)
    hop_s: float = HOP_S

    @property
    def seconds(self) -> float:
        return self.samples / self.sr

    @property
    def onsets_per_min(self) -> float:
        return len(self.onsets) / self.seconds * 60.0 if self.samples else 0.0


class QcAnalyzer:
    """Feed float32 blocks ``(n, 2)`` in order, then :meth:`finish`."""

    def __init__(self, sr: int, channels: int = 2) -> None:
        if sr <= 0 or channels not in (1, 2):
            raise ValueError(f"unsupported sr={sr} channels={channels}")
        self.sr = int(sr)
        self.channels = channels
        self.pos = 0
        self.hop = round(HOP_S * sr)
        self._buckets = _Buckets(self.sr, self.hop, channels)
        self._tp = _TruePeak(channels)
        self._win = _Windows(round(HARSH_WINDOW_S * sr), round(HARSH_HOP_S * sr))
        self._sum = np.zeros(channels)
        self._sum_sq = np.zeros(channels)
        self._sum_lr = 0.0

    def feed(self, block: NDArray[np.floating[Any]]) -> None:
        x = np.asarray(block, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channel(s), got {x.shape[1]}")
        if x.shape[0] == 0:
            return
        self._sum += x.sum(axis=0)
        self._sum_sq += np.square(x).sum(axis=0)
        if self.channels == 2:
            self._sum_lr += float(np.dot(x[:, 0], x[:, 1]))
        self._buckets.feed(x)
        self._tp.feed(x)
        self._win.feed(self.pos, x.mean(axis=1))
        self.pos += x.shape[0]

    def finish(self) -> QcStats:
        n = self.pos
        raw_ms, k_ms = self._buckets.finish()
        env = np.sqrt(np.maximum(raw_ms.mean(axis=1), 0.0)) if raw_ms.shape[0] else np.zeros(0)
        mean = self._sum / n if n else np.zeros(self.channels)
        corr: float | None = None
        if self.channels == 2 and n:
            cov = self._sum_lr - n * mean[0] * mean[1]
            var = (self._sum_sq - n * mean**2).prod()
            corr = float(cov / math.sqrt(var)) if var > 0 else None
        shares = [s for s in (hf_energy_share(w, self.sr) for w in self._win.done) if s is not None]
        st = short_term_loudness(k_ms)
        rise = max_loudness_rise(st)
        sil = longest_silence(raw_ms.mean(axis=1)) if raw_ms.shape[0] else None
        ac = envelope_autocorr_peak(env) if env.shape[0] else None
        return QcStats(
            sr=self.sr,
            samples=n,
            channels=self.channels,
            integrated_lufs=integrated_loudness(k_ms) if k_ms.shape[0] else LOUDNESS_FLOOR,
            true_peak_dbtp=_db(self._tp.peak),
            dc_offset=float(np.abs(mean).max()),
            stereo_corr=corr,
            longest_silence_s=None if sil is None else sil[0],
            silent_windows=0 if sil is None else sil[1],
            hf_share_mean=float(np.mean(shares)) if shares else None,
            hf_share_max=float(np.max(shares)) if shares else None,
            hf_windows=len(shares),
            max_rise_lu=None if rise is None else rise[0],
            max_rise_at_s=None if rise is None else rise[1],
            st_windows=int(st.shape[0]),
            autocorr_peak=None if ac is None else ac[0],
            autocorr_lag_s=None if ac is None else ac[1],
            onsets=detect_onsets(env) if env.shape[0] else [],
        )


# ------------------------------------------------------------------------------- input paths
def iter_blocks(
    path_or_array: Path | str | NDArray[np.floating[Any]],
    sr: int,
    *,
    block_s: float = 10.0,
    sample_seconds: float | None = None,
) -> tuple[int, Iterator[Stereo]]:
    """``(sr, blocks)`` for an in-memory array or a sound file (streamed with soundfile).

    Mono input is duplicated to two channels. For files the file's sample rate wins over ``sr``.
    ``sample_seconds`` truncates to the first N seconds.
    """
    if isinstance(path_or_array, np.ndarray):
        arr = path_or_array
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        limit = (
            arr.shape[0]
            if sample_seconds is None
            else min(arr.shape[0], round(sample_seconds * sr))
        )
        n_block = max(round(block_s * sr), 1)

        def _mem() -> Iterator[Stereo]:
            for s in range(0, limit, n_block):
                yield np.asarray(arr[s : min(s + n_block, limit)], dtype=np.float32)

        return int(sr), _mem()

    path = Path(path_or_array)
    with sf.SoundFile(str(path)) as probe:
        file_sr = int(probe.samplerate)
        total = int(probe.frames)
    limit = total if sample_seconds is None else min(total, round(sample_seconds * file_sr))
    n_block = max(round(block_s * file_sr), 1)

    def _file() -> Iterator[Stereo]:
        with sf.SoundFile(str(path)) as fh:
            done = 0
            while done < limit:
                want = min(n_block, limit - done)
                x = fh.read(frames=want, dtype="float32", always_2d=True)
                if x.shape[0] == 0:
                    break
                if x.shape[1] == 1:
                    x = np.repeat(x, 2, axis=1)
                elif x.shape[1] > 2:
                    x = x[:, :2]
                done += x.shape[0]
                yield np.ascontiguousarray(x, dtype=np.float32)

    return file_sr, _file()


def analyze(
    path_or_array: Path | str | NDArray[np.floating[Any]],
    sr: int,
    *,
    block_s: float = 10.0,
    sample_seconds: float | None = None,
) -> QcStats:
    """One streaming pass over a file or array → :class:`QcStats`."""
    real_sr, blocks = iter_blocks(path_or_array, sr, block_s=block_s, sample_seconds=sample_seconds)
    an = QcAnalyzer(real_sr, 2)
    for b in blocks:
        an.feed(b)
    return an.finish()


# ------------------------------------------------------------------------------------- items
def _item(
    cid: str,
    passed: bool,
    *,
    value: float | int | str | None,
    threshold: float | int | str | None,
    details: dict[str, Any] | None = None,
    fix_hint: str | None = None,
    warning: bool = False,
) -> CheckItem:
    return CheckItem(
        id=cid,
        name=CHECK_NAMES[cid],
        passed=passed,
        warning=warning,
        value=value,
        threshold=threshold,
        details=details or {},
        fix_hint=None if passed and not warning else fix_hint,
    )


def _did_not_run(cid: str, reason: str, threshold: float | int | str | None = None) -> CheckItem:
    return _item(
        cid,
        True,
        value=DID_NOT_RUN,
        threshold=threshold,
        details={"reason": reason},
        fix_hint=None,
        warning=True,
    )


def _asset_field(asset: Any, name: str, default: Any = None) -> Any:
    if isinstance(asset, Mapping):
        return asset.get(name, default)
    return getattr(asset, name, default)


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(float(x), nd)


def qc_items(
    stats: QcStats,
    *,
    declared_events: Sequence[Mapping[str, Any]],
    used_assets: Sequence[Any],
    purpose: str,
    target_lufs: float,
    final: bool = False,
) -> list[CheckItem]:
    """Turn :class:`QcStats` into the ten A-check items (thresholds by ``purpose``)."""
    if purpose not in HARSH_MAX_SHARE:
        raise ValueError(f"unknown purpose {purpose!r}")
    items: list[CheckItem] = []
    secs = stats.seconds

    # A1 loudness
    lufs = stats.integrated_lufs
    delta = lufs - target_lufs
    items.append(
        _item(
            "A1",
            abs(delta) <= LOUDNESS_TOL_LU,
            value=_r(lufs, 2),
            threshold=f"{target_lufs:g}±{LOUDNESS_TOL_LU:g} LU",
            details={"target_lufs": target_lufs, "delta_lu": _r(delta, 2), "seconds": _r(secs, 1)},
            fix_hint=f"integrated loudness is {delta:+.1f} LU from target; the master gain "
            "calibration or a heavily limited mix is off — lower peaky tracks or the master gain",
        )
    )

    # A2 true peak
    tp = stats.true_peak_dbtp
    items.append(
        _item(
            "A2",
            tp <= TRUE_PEAK_MAX_DBTP,
            value=_r(tp, 2),
            threshold=TRUE_PEAK_MAX_DBTP,
            fix_hint=f"true peak {tp:.2f} dBTP exceeds {TRUE_PEAK_MAX_DBTP} dBTP; check the "
            "limiter ceiling (Mix.true_peak_dbtp) or reduce transient event gains",
        )
    )

    # A3 silence gaps
    if stats.longest_silence_s is None:
        items.append(
            _did_not_run("A3", f"sample shorter than {SILENCE_WINDOW_S:g} s", SILENCE_WINDOW_S)
        )
    else:
        items.append(
            _item(
                "A3",
                stats.longest_silence_s < SILENCE_WINDOW_S,
                value=_r(stats.longest_silence_s, 1),
                threshold=SILENCE_WINDOW_S,
                details={"silent_windows": stats.silent_windows, "rms_dbfs": SILENCE_DBFS},
                fix_hint=f"{stats.longest_silence_s:.1f} s below {SILENCE_DBFS:g} dBFS; a bed must "
                "run continuously — check bed gain, LFO depth and granular overlap",
            )
        )

    # A4 harshness
    harsh_max = HARSH_MAX_SHARE[purpose]
    if stats.hf_share_mean is None:
        items.append(
            _did_not_run("A4", f"no complete {HARSH_WINDOW_S:g} s window (or silence)", harsh_max)
        )
    else:
        items.append(
            _item(
                "A4",
                stats.hf_share_mean <= harsh_max,
                value=_r(stats.hf_share_mean, 4),
                threshold=harsh_max,
                details={
                    "max_share": _r(stats.hf_share_max, 4),
                    "windows": stats.hf_windows,
                    "hz": HARSH_HZ,
                },
                fix_hint=f"{100 * stats.hf_share_mean:.1f}% of energy above {HARSH_HZ / 1000:g} kHz "
                f"(limit {100 * harsh_max:g}% for {purpose}); add LowPass/Shelf roll-off to bright "
                "beds and textures",
            )
        )

    # A5 loudness jumps
    jump_max = JUMP_MAX_LU[purpose]
    if stats.max_rise_lu is None:
        items.append(_did_not_run("A5", "fewer than two short-term loudness windows", jump_max))
    else:
        items.append(
            _item(
                "A5",
                stats.max_rise_lu <= jump_max,
                value=_r(stats.max_rise_lu, 2),
                threshold=jump_max,
                details={"at_s": _r(stats.max_rise_at_s, 1), "windows": stats.st_windows},
                fix_hint=f"short-term loudness rose {stats.max_rise_lu:.1f} LU within {JUMP_SPAN_S:g} s "
                f"at {stats.max_rise_at_s or 0:.0f} s (limit {jump_max:g} LU for {purpose}); reduce "
                "event gain ranges, LFO depth or rhythm accents",
            )
        )

    # A6 repetition
    if stats.autocorr_peak is None:
        items.append(
            _did_not_run("A6", f"sample shorter than {2 * REPEAT_MIN_LAG_S:g} s", REPEAT_MAX)
        )
    else:
        items.append(
            _item(
                "A6",
                stats.autocorr_peak <= REPEAT_MAX,
                value=_r(stats.autocorr_peak, 3),
                threshold=REPEAT_MAX,
                details={
                    "lag_s": _r(stats.autocorr_lag_s, 1),
                    "min_lag_s": REPEAT_MIN_LAG_S,
                    "max_lag_s": REPEAT_MAX_LAG_S,
                },
                fix_hint=f"envelope repeats every ~{stats.autocorr_lag_s or 0:.0f} s (autocorrelation "
                f"{stats.autocorr_peak:.2f}); randomize LFO periods, grain offsets and rhythm periods "
                "so nothing is periodic (I6)",
            )
        )

    # A7 stereo correlation
    if stats.stereo_corr is None:
        items.append(_did_not_run("A7", "channel variance is zero", STEREO_MIN_CORR))
    else:
        items.append(
            _item(
                "A7",
                stats.stereo_corr >= STEREO_MIN_CORR,
                value=_r(stats.stereo_corr, 3),
                threshold=STEREO_MIN_CORR,
                fix_hint=f"L/R correlation {stats.stereo_corr:.2f} < {STEREO_MIN_CORR:g}: not mono "
                "compatible; reduce width or avoid phase-inverted channels",
            )
        )

    # A8 DC offset
    items.append(
        _item(
            "A8",
            stats.dc_offset < DC_MAX,
            value=float(f"{stats.dc_offset:.3g}"),
            threshold=DC_MAX,
            fix_hint=f"DC offset {stats.dc_offset:.2e}; keep the master low cut (HighPass ≥ 20 Hz) "
            "and avoid asymmetric one-shots",
        )
    )

    # A9 event density (advisory: onsets on the mixed envelope cannot resolve events quieter
    # than the bed, which SCENE_AUTHORING §7.2 mandates, so this never gates a job)
    declared = declared_rate_per_min(declared_events)
    if declared <= 0.0:
        items.append(_did_not_run("A9", "no event track declares rate_per_min"))
    elif secs < DENSITY_MIN_SECONDS:
        items.append(
            _did_not_run(
                "A9",
                f"sample shorter than {DENSITY_MIN_SECONDS:g} s",
                f"{declared:g}±{100 * DENSITY_TOL:g}%",
            )
        )
    else:
        measured = stats.onsets_per_min
        expected = declared * secs / 60.0
        tol_events = max(DENSITY_TOL * expected, 2.0 * math.sqrt(expected))
        ok = abs(len(stats.onsets) - expected) <= tol_events
        items.append(
            _item(
                "A9",
                True,
                warning=not ok,
                value=_r(measured, 2),
                threshold=f"{declared:g}±{100 * DENSITY_TOL:g}%",
                details={
                    "declared_per_min": declared,
                    "onsets": len(stats.onsets),
                    "expected_onsets": _r(expected, 1),
                    "tolerance_onsets": _r(tol_events, 1),
                    "seconds": _r(secs, 1),
                    "onset_times_s": [_r(t * stats.hop_s, 1) for t in stats.onsets[:50]],
                },
                fix_hint=f"measured {measured:.2f} onsets/min vs declared {declared:g}/min; if "
                "events are meant to be audible raise their gain, otherwise check rate_per_min / "
                "min_gap_s (advisory)",
            )
        )

    # A10 asset license
    if not used_assets:
        items.append(_did_not_run("A10", "no assets used (fully synthetic mix)", "CC0"))
    else:
        bad: list[dict[str, Any]] = []
        pending: list[str] = []
        for a in used_assets:
            aid = str(_asset_field(a, "id", "?"))
            lic = str(_asset_field(a, "license", "") or "")
            status = str(_asset_field(a, "status", "approved") or "approved")
            if lic.upper() != "CC0":
                bad.append({"id": aid, "license": lic})
            if status != "approved":
                pending.append(aid)
        failed = bool(bad) or (final and bool(pending))
        items.append(
            _item(
                "A10",
                not failed,
                warning=bool(pending) and not failed,
                value=len(bad) + (len(pending) if final else 0),
                threshold=0,
                details={
                    "used": len(used_assets),
                    "non_cc0": bad,
                    "pending": pending,
                    "final": final,
                },
                fix_hint=(
                    f"{len(bad)} asset(s) are not CC0: {[b['id'] for b in bad][:5]}; use "
                    "lib.query(..., license='CC0') pools only"
                    if bad
                    else f"{len(pending)} asset(s) pending human approval: {pending[:5]}"
                ),
            )
        )
    return items


def audio_qc_metrics(
    path_or_array: Path | str | NDArray[np.floating[Any]],
    sr: int,
    *,
    declared_events: Sequence[Mapping[str, Any]],
    used_assets: Sequence[Any],
    purpose: str,
    target_lufs: float,
    sample_seconds: float | None = None,
    final: bool = False,
    block_s: float = 10.0,
) -> list[CheckItem]:
    """A1–A10 on a FLAC/WAV file (streamed) or an in-memory ``(n, 2)`` float array.

    ``declared_events`` are ``Track.describe()`` dicts (those with ``rate_per_min`` count);
    ``used_assets`` are ``AssetInfo``-like objects or dicts with ``id``/``license``/``status``.
    ``final=True`` makes pending assets a failure instead of a warning (§8.5 "at final render").
    """
    stats = analyze(path_or_array, sr, block_s=block_s, sample_seconds=sample_seconds)
    return qc_items(
        stats,
        declared_events=declared_events,
        used_assets=used_assets,
        purpose=purpose,
        target_lufs=target_lufs,
        final=final,
    )


__all__ = [
    "CHECK_NAMES",
    "DID_NOT_RUN",
    "QC_IDS",
    "QcAnalyzer",
    "QcStats",
    "analyze",
    "audio_qc_metrics",
    "declared_rate_per_min",
    "detect_onsets",
    "envelope_autocorr_peak",
    "hf_energy_share",
    "integrated_loudness",
    "iter_blocks",
    "k_weighting",
    "longest_silence",
    "max_loudness_rise",
    "qc_items",
    "short_term_loudness",
]
