---
name: audio-engine
description: Practices for Loopwright's streaming audio engine — deterministic block generators, stateful filters across block boundaries, event scheduling that spans blocks, granular textures without audible repetition, loudness mastering, QC metrics, and what can and cannot be verified without a human listening. Use when touching src/loopwright/audio/ or audio checks. Builder-only.
---

## Streaming model
- 48 kHz, stereo, float32 at the boundary; filters may run float64 internally and cast back.
- Every track is a generator object with `render(n_frames) -> np.ndarray (n, 2)` consumed
  **strictly in order**. Determinism = same seed + same block size sequence. Tests must prove
  that changing `block_s` (e.g. 10 s vs 7 s) produces identical samples — that catches state bugs.
- Never hold the full duration in memory. Write blocks to `soundfile.SoundFile(..., 'w')` as FLAC.

## State across block boundaries
- IIR filters: `scipy.signal.sosfilt(sos, x, zi=self.zi)` and keep the returned `zi`.
- LFOs: keep phase and current period; draw the next period from rng only at cycle end.
- Events: a one-shot scheduled near the end of a block writes its head into this block and keeps
  a tail buffer for the next. Schedule by absolute sample index, not "seconds into the block".
- Reverb/delay lines: persistent ring buffers.
- Crossfades (grains): equal-power (`sin/cos`), crossfade state carried across blocks.

## Non-repetition (invariant I6)
- Granular: random start offsets, grain lengths from a range, per-grain gain/pitch jitter.
  Track `(asset_id, start_sample_bucket)` usage over a rolling 300 s window and redraw on
  collision.
- Events: enforce `min_gap_s` and a per-asset no-repeat window; with small pools, vary pitch
  (resample by ±1 semitone) and gain.
- Beds from synthetic noise are non-repeating by construction; beds from recordings must be
  granular, never plain loops.

## Assets
- Convert once at fetch time to 48 kHz FLAC (ffmpeg or soxr), normalize to −23 LUFS, store
  manifest metadata; runtime never resamples in hot paths except for pitch jitter.
- Load assets memory-mapped or cached per process; assets are small relative to output.

## Mastering
- Gain calibration from a 15-minute render (pyloudnorm), then full render, then verify the full
  file with ffmpeg `ebur128=peak=true` (streaming, no memory blowup).
- Chain per block: lowcut → high shelf → gentle bus compression → true-peak limiter with
  look-ahead (limiter state carried across blocks).

## QC implementation notes
- 100 ms RMS envelope computed streaming; autocorrelation on the envelope (tiny array), not on
  samples.
- Harshness: STFT on sampled windows (e.g. 2 s every 30 s), not the whole file.
- "Silence" threshold −60 dBFS over 3 s windows.
- Report `did_not_run` distinctly from `passed` when a metric could not be computed.

## Testing
- Hash of first 60 s for determinism; block-size invariance test; min-gap/no-repeat property
  tests with hypothesis; loudness within ±1 LU on a 15-min render (`slow`); RSS ceiling test for
  1 h render (`slow`).
- **Not verifiable automatically:** whether it sounds good, fatigues after an hour, or contains
  something annoying. Always list "audio listening" as not verified; the human gate covers it.
